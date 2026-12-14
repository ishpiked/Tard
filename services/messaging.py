import asyncio
import logging
import re
import secrets
import time
from html import escape
from html.parser import HTMLParser

from telegram import ReplyParameters
from telegram.error import BadRequest, TelegramError

from services.formatting import clean_user_text, format_answer

logger = logging.getLogger(__name__)

MAX_RICH_MESSAGE_LENGTH = 32768
_RICH_TAGS = {
    "a", "aside", "b", "blockquote", "br", "caption", "cite", "code",
    "del", "details", "footer", "h1", "h2", "h3", "h4", "h5", "h6",
    "hr", "ins", "li", "mark", "ol", "p", "pre", "s", "strong",
    "sub", "summary", "sup", "table", "td", "th", "tr", "tg-math",
    "tg-math-block", "tg-spoiler", "tg-thinking", "tg-time", "u", "ul",
}
_VOID_TAGS = {"br", "hr"}
_BLOCK_TAGS = {
    "aside", "blockquote", "caption", "details", "footer", "h1", "h2",
    "h3", "h4", "h5", "h6", "hr", "li", "ol", "p", "pre", "table",
    "tr", "ul",
}
_BLOCK_TAG_PATTERN = re.compile(
    r"<(?P<end>/)?(?P<tag>[A-Za-z][A-Za-z0-9:-]*)"
    r"(?:\s+[^<>]*?)?(?P<self_close>/)?>"
)


class _RichHTMLValidator(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []

    def _validate_attributes(self, tag, attributes):
        attrs = dict(attributes)
        if len(attrs) != len(attributes):
            raise ValueError("Duplicate rich HTML attributes.")

        if tag == "a":
            if set(attrs) == {"href"}:
                href = attrs["href"] or ""
                if not (
                    href.startswith(("https://", "http://", "mailto:", "tel:"))
                    or re.fullmatch(r"tg://user\?id=\d+", href)
                    or re.fullmatch(r"#[A-Za-z0-9_-]+", href)
                ):
                    raise ValueError("Unsupported rich HTML link.")
            elif set(attrs) == {"name"}:
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", attrs["name"] or ""):
                    raise ValueError("Invalid rich HTML anchor.")
            else:
                raise ValueError("Unsupported rich HTML link attributes.")
        elif tag == "code" and set(attrs) == {"class"}:
            if not re.fullmatch(
                r"language-[A-Za-z0-9_+-]{1,32}",
                attrs["class"] or "",
            ):
                raise ValueError("Invalid rich HTML code language.")
        elif tag == "tg-time" and set(attrs) == {"unix"}:
            if not re.fullmatch(r"\d{1,15}", attrs["unix"] or ""):
                raise ValueError("Invalid rich HTML timestamp.")
        elif tag == "blockquote" and set(attrs) == {"expandable"}:
            if attrs["expandable"] is not None:
                raise ValueError("Invalid expandable quotation.")
        elif tag == "details" and set(attrs) == {"open"}:
            if attrs["open"] is not None:
                raise ValueError("Invalid rich HTML details block.")
        elif not attrs:
            return
        else:
            raise ValueError("Unsupported rich HTML attributes.")

    def _start(self, tag, attrs, self_closing=False):
        if tag not in _RICH_TAGS:
            raise ValueError(f"Unsupported rich HTML tag: {tag}")
        self._validate_attributes(tag, attrs)
        if self_closing:
            if tag not in _VOID_TAGS:
                raise ValueError("Unexpected self-closing rich HTML tag.")
        elif tag not in _VOID_TAGS:
            self.stack.append(tag)
            if len(self.stack) > 16:
                raise ValueError("Rich HTML nesting limit exceeded.")

    def handle_starttag(self, tag, attrs):
        self._start(tag, attrs)

    def handle_startendtag(self, tag, attrs):
        self._start(tag, attrs, self_closing=True)

    def handle_endtag(self, tag):
        if tag in _VOID_TAGS or not self.stack or self.stack.pop() != tag:
            raise ValueError("Mismatched rich HTML tags.")

    def handle_comment(self, data):
        raise ValueError("Rich HTML comments are not supported.")

    def handle_decl(self, decl):
        raise ValueError("Rich HTML declarations are not supported.")

    def validate(self, text):
        self.feed(text)
        self.close()
        if self.stack:
            raise ValueError("Unclosed rich HTML tag.")


class _PlainTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.spoiler_depth = 0
        self._link_hrefs = []
        self.code_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"code", "pre"}:
            self.code_depth += 1
        if tag == "tg-spoiler":
            self.spoiler_depth += 1
            return
        if tag == "a":
            href = next(
                (
                    value
                    for name, value in attrs
                    if name.lower() == "href"
                ),
                None,
            )
            self._link_hrefs.append(href)
        if self.spoiler_depth:
            return
        if tag in {"td", "th"}:
            if self.parts and not self.parts[-1].endswith("\n"):
                self.parts.append(" | ")
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if self.spoiler_depth:
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "tg-spoiler":
            self.spoiler_depth = max(0, self.spoiler_depth - 1)
            return
        if tag == "a":
            href = self._link_hrefs.pop() if self._link_hrefs else None
            if href:
                self.parts.append(f" ({href})")
        if tag in {"code", "pre"}:
            self.code_depth = max(0, self.code_depth - 1)
        if self.spoiler_depth:
            return
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.spoiler_depth:
            self.parts.append(
                data
                if self.code_depth
                else clean_user_text(data)
            )


def plain_text(text):
    extractor = _PlainTextExtractor()
    extractor.feed(text)
    extractor.close()
    return re.sub(r"\n{3,}", "\n\n", "".join(extractor.parts)).strip()


def is_valid_rich_html(text):
    if not text or len(text) > MAX_RICH_MESSAGE_LENGTH:
        return False
    validator = _RichHTMLValidator()
    try:
        validator.validate(text)
    except ValueError:
        return False
    return True


async def reply_plain_answer(message, text, reply_to_original=True):
    text = plain_text(text)
    if not text:
        text = "I could not format a readable response. Please try again."
    is_first_chunk = True
    while text:
        if len(text) <= 4000:
            chunk, text = text, ""
        else:
            split_at = text.rfind("\n", 0, 4000)
            if split_at < 2000:
                split_at = text.rfind(" ", 0, 4000)
            if split_at < 2000:
                split_at = 4000
            chunk, text = text[:split_at].rstrip(), text[split_at:].lstrip()
        if is_first_chunk and reply_to_original:
            await message.reply_text(
                chunk,
                reply_parameters=ReplyParameters(
                    message_id=message.message_id,
                ),
            )
        else:
            await message.reply_text(chunk, do_quote=False)
        is_first_chunk = False


def _top_level_blocks(text):
    blocks = []
    stack = []
    block_start = None
    position = 0
    for match in _BLOCK_TAG_PATTERN.finditer(text):
        tag = match.group("tag").lower()
        if block_start is None and not stack and tag in _BLOCK_TAGS:
            if text[position:match.start()].strip():
                blocks.append(text[position:match.start()])
            block_start = match.start()

        if match.group("end"):
            if tag in stack:
                matching_index = len(stack) - 1 - stack[::-1].index(tag)
                del stack[matching_index:]
            elif tag in _BLOCK_TAGS:
                if block_start is None and text[position:match.start()].strip():
                    blocks.append(text[position:match.start()])
                    position = match.end()
                stack.clear()
        elif tag not in _VOID_TAGS and not match.group("self_close"):
            stack.append(tag)

        if block_start is not None and not stack:
            blocks.append(text[block_start:match.end()])
            block_start = None
            position = match.end()

    remainder = text[position:]
    if remainder.strip():
        blocks.append(remainder)
    return blocks


def _split_rich_answer(text):
    if len(text) <= MAX_RICH_MESSAGE_LENGTH:
        return [text]

    chunks = []
    current = ""
    for block in _top_level_blocks(text):
        if len(block) > MAX_RICH_MESSAGE_LENGTH:
            return None
        if current and len(current) + len(block) > MAX_RICH_MESSAGE_LENGTH:
            chunks.append(current)
            current = ""
        current += block
    if current:
        chunks.append(current)
    return chunks or None


def recover_rich_blocks(text):
    blocks = _top_level_blocks(text)
    if not blocks:
        blocks = [text]

    recovered = []
    for block in blocks:
        if is_valid_rich_html(block):
            recovered.append(block)
            continue
        readable = plain_text(block)
        if readable:
            recovered.append(f"<p>{escape(readable)}</p>")
        logger.warning(
            "Rich block degraded (reason=local_validation)."
        )
    return "".join(recovered)


def _preview_rich_message(text, sources=None):
    html = format_answer(text, streaming=True, sources=sources)
    if not is_valid_rich_html(html):
        html = recover_rich_blocks(html)
    if not is_valid_rich_html(html):
        return None
    if len(html) > MAX_RICH_MESSAGE_LENGTH:
        return None
    return {"html": html} if html else None


class RichMessageDraft:
    THINKING_DELAY_SECONDS = 1.0
    UPDATE_INTERVAL_SECONDS = 0.35
    STATUS_DELAY_SECONDS = 0.35

    def __init__(self, message, bot, started_at):
        self.message = message
        self.bot = bot
        self.started_at = started_at
        self.draft_id = secrets.randbelow(2**31 - 1) + 1
        self.first_research_preview_sent_ms = None
        self.first_preview_sent_ms = None
        self._text = ""
        self._sources = None
        self._last_preview = None
        self._status = ""
        self._status_sent = ""
        self._phase_started_at = time.perf_counter()
        self._revision = 0
        self._thinking_sent = False
        self._has_answer_preview = False
        self._changed = asyncio.Event()
        self._finished = False
        self._disabled = False

    async def add_text(self, text):
        if not self._text and not text.strip():
            return
        self._text += text
        self._status = ""
        self._revision += 1
        self._changed.set()

    async def set_sources(self, sources):
        self._sources = sources
        self._revision += 1
        self._changed.set()

    async def reset(self):
        self._text = ""
        self._last_preview = None
        self._status = ""
        self._status_sent = ""
        self._phase_started_at = time.perf_counter()
        self._revision += 1
        self._thinking_sent = False
        self._has_answer_preview = False
        self.first_preview_sent_ms = None
        self._changed.set()

    async def set_status(self, status):
        status = clean_user_text(status).strip()
        if not status or status == self._status:
            return
        self._status = status
        self._status_sent = ""
        self._phase_started_at = time.perf_counter()
        self._revision += 1
        self._changed.set()

    async def finish(self):
        self._finished = True
        self._changed.set()

    async def run(self):
        try:
            await self._run()
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self._disabled = True
            logger.warning(
                "Telegram rich draft stopped "
                "(stage=preview_worker, reason=%s).",
                type(error).__name__,
            )

    def _boundary_text(self):
        if self._finished:
            return self._text
        matches = list(
            re.finditer(r"\s+|[,;:.!?](?=\s|$)", self._text)
        )
        return self._text[:matches[-1].end()] if matches else ""

    async def _send(self, rich_message, revision, answer_preview=False):
        parameters = {
            "chat_id": self.message.chat_id,
            "draft_id": self.draft_id,
            "rich_message": rich_message,
        }
        if self.message.message_thread_id is not None:
            parameters["message_thread_id"] = self.message.message_thread_id
        try:
            await self.bot.do_api_request(
                "sendRichMessageDraft",
                parameters,
            )
        except (TelegramError, asyncio.TimeoutError) as error:
            stage = "answer_preview" if answer_preview else "thinking"
            logger.warning(
                "Telegram rich draft stopped (stage=%s, reason=%s).",
                stage,
                type(error).__name__,
            )
            self._disabled = True
            return

        if revision != self._revision:
            return
        self._last_preview = rich_message
        if rich_message["html"].startswith("<tg-thinking>"):
            if rich_message["html"] == "<tg-thinking>Thinking...</tg-thinking>":
                self._thinking_sent = True
            elif self.first_research_preview_sent_ms is None:
                self.first_research_preview_sent_ms = (
                    time.perf_counter() - self.started_at
                ) * 1000
                logger.info(
                    "Telegram first research preview sent "
                    "(duration_ms=%.1f).",
                    self.first_research_preview_sent_ms,
                )
            return
        self._has_answer_preview = True
        if self.first_preview_sent_ms is None:
            self.first_preview_sent_ms = (
                time.perf_counter() - self.started_at
            ) * 1000
            logger.info(
                "Telegram first answer preview sent (duration_ms=%.1f).",
                self.first_preview_sent_ms,
            )

    async def _run(self):
        while not self._disabled:
            if not self._text and not self._finished:
                if self._status:
                    if self._status == self._status_sent:
                        self._changed.clear()
                        await self._changed.wait()
                        continue
                    self._changed.clear()
                    timeout = max(
                        0,
                        self._phase_started_at
                        + self.STATUS_DELAY_SECONDS
                        - time.perf_counter(),
                    )
                    try:
                        await asyncio.wait_for(
                            self._changed.wait(),
                            timeout,
                        )
                    except asyncio.TimeoutError:
                        if self._status != self._status_sent:
                            status_text = self._status
                            revision = self._revision
                            await self._send(
                                {
                                    "html": (
                                        "<tg-thinking>"
                                        f"{escape(status_text)}"
                                        "</tg-thinking>"
                                    ),
                                },
                                revision,
                            )
                            if revision == self._revision:
                                self._status_sent = status_text
                        continue
                    continue
                if not self._thinking_sent:
                    timeout = max(
                        0,
                        self._phase_started_at
                        + self.THINKING_DELAY_SECONDS
                        - time.perf_counter(),
                    )
                    try:
                        await asyncio.wait_for(self._changed.wait(), timeout)
                    except asyncio.TimeoutError:
                        if not self._thinking_sent and not self._text:
                            await self._send(
                                {"html": "<tg-thinking>Thinking...</tg-thinking>"},
                                self._revision,
                            )
                        continue
                else:
                    await self._changed.wait()
            else:
                await self._changed.wait()

            if self._has_answer_preview and not self._finished:
                await asyncio.sleep(self.UPDATE_INTERVAL_SECONDS)
            self._changed.clear()
            source = self._boundary_text()
            if (
                not source
                and self._text.strip()
                and (self._status_sent or self._thinking_sent)
            ):
                source = self._text
            if not source:
                if self._finished:
                    return
                continue

            rich_message = _preview_rich_message(
                source,
                sources=self._sources,
            )
            if rich_message is not None and rich_message != self._last_preview:
                await self._send(
                    rich_message,
                    self._revision,
                    answer_preview=True,
                )
            if self._finished:
                return

def format_search_progress(event):
    if event.state == "searching":
        return "Searching"
    if event.state == "reviewing":
        text = f"Reviewing {event.result_count} result"
        if event.result_count != 1:
            text += "s"
        domains = [
            domain
            for domain in (
                _safe_progress_domain(value)
                for value in event.domains
            )
            if domain
        ][:3]
        if domains:
            text += "\n" + ", ".join(domains)
        return text
    if event.state == "retrying":
        return "Trying a broader query"
    if event.state == "opening":
        domain = _safe_progress_domain(
            getattr(event, "domain", getattr(event, "hostname", ""))
        )
        return (
            "Opening"
            + (f": {domain}" if domain else "")
        )
    if event.state == "read":
        domain = _safe_progress_domain(
            getattr(event, "domain", getattr(event, "hostname", ""))
        )
        return (
            "Read"
            + (f": {domain}" if domain else "")
        )
    if event.state == "unavailable":
        domain = _safe_progress_domain(
            getattr(event, "domain", getattr(event, "hostname", ""))
        )
        return (
            "Unavailable"
            + (f": {domain}" if domain else "")
        )
    return ""


def _safe_progress_domain(value):
    if not isinstance(value, str):
        return ""
    try:
        domain = value.encode("idna").decode("ascii").lower().rstrip(".")
    except UnicodeError:
        return ""
    if not re.fullmatch(r"[a-z0-9.-]{1,253}", domain):
        return ""
    return domain


async def reply_answer(
    message,
    text,
    bot,
    reply_to_original=True,
):
    if not is_valid_rich_html(text):
        logger.warning(
            "Rich fallback (reason=local_validation); sending plain text."
        )
        await reply_plain_answer(message, text, reply_to_original)
        return

    parameters = {
        "chat_id": message.chat_id,
        "rich_message": {"html": text},
    }
    if reply_to_original:
        parameters["reply_parameters"] = {
            "message_id": message.message_id,
        }
    if message.message_thread_id is not None:
        parameters["message_thread_id"] = message.message_thread_id
    if message.business_connection_id is not None:
        parameters["business_connection_id"] = message.business_connection_id

    try:
        await bot.do_api_request("sendRichMessage", parameters)
    except BadRequest:
        logger.warning(
            "Rich fallback (reason=telegram_rejected); sending plain text."
        )
        await reply_plain_answer(message, text, reply_to_original)


async def send_answer(message, answer, bot, sources=None):
    answer = format_answer(answer, sources=sources)
    if not is_valid_rich_html(answer):
        answer = recover_rich_blocks(answer)
    chunks = _split_rich_answer(answer)
    if chunks is None:
        logger.warning(
            "Rich fallback (reason=single_block_limit); sending plain text."
        )
        await reply_plain_answer(message, answer)
        return answer
    if len(chunks) > 1:
        logger.info("Rich answer split into %s Telegram messages.", len(chunks))
    for index, chunk in enumerate(chunks):
        await reply_answer(
            message,
            chunk,
            bot,
            reply_to_original=index == 0,
        )
    return answer
