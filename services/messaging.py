import asyncio
import logging
import re
import secrets
import time
from html import escape
from html.parser import HTMLParser

from telegram import MessageEntity, ReplyParameters, User
from telegram.error import BadRequest, RetryAfter, TelegramError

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
        if tag in _BLOCK_TAGS or tag in {"br", "summary"}:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if self.spoiler_depth:
            return
        if tag in _BLOCK_TAGS or tag in {"br", "summary"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "tg-spoiler":
            self.spoiler_depth = max(0, self.spoiler_depth - 1)
            return
        if tag == "a":
            href = self._link_hrefs.pop() if self._link_hrefs else None
            if href and not self.spoiler_depth:
                self.parts.append(f" ({href})")
        if tag in {"code", "pre"}:
            self.code_depth = max(0, self.code_depth - 1)
        if self.spoiler_depth:
            return
        if tag in _BLOCK_TAGS or tag in {"br", "summary"}:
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


async def reply_plain_answer(
    message,
    text,
    reply_to_original=True,
    *,
    native_mentions=None,
):
    if native_mentions:
        text, mention_spans = _plain_text_and_mentions(text, native_mentions)
    else:
        text = plain_text(text)
        mention_spans = []
    if not text:
        text = "I could not format a readable response. Please try again."
    chunks = []
    remaining = text
    cursor = 0
    while remaining:
        if len(remaining) <= 4000:
            chunk = remaining
            remaining = ""
        else:
            split_at = remaining.rfind("\n", 0, 4000)
            if split_at < 2000:
                split_at = remaining.rfind(" ", 0, 4000)
            if split_at < 2000:
                split_at = 4000
            original = remaining
            chunk = original[:split_at].rstrip()
            remaining = original[split_at:].lstrip()
        chunk_start = cursor
        chunk_end = chunk_start + len(chunk)
        chunks.append((chunk, chunk_start, chunk_end))
        cursor += len(original) - len(remaining) if remaining else len(chunk)

    for index, (chunk, chunk_start, chunk_end) in enumerate(chunks):
        entities = _mention_entities(
            text,
            mention_spans,
            chunk_start,
            chunk_end,
        )
        if index == 0 and reply_to_original:
            await message.reply_text(
                chunk,
                reply_parameters=ReplyParameters(
                    message_id=message.message_id,
                ),
                **({"entities": entities} if entities else {}),
            )
        else:
            await message.reply_text(
                chunk,
                do_quote=False,
                **({"entities": entities} if entities else {}),
            )


def _native_mention_anchor(user_id, name):
    return (
        f'<a href="tg://user?id={int(user_id)}">'
        f'{escape(str(name), quote=True)}</a>'
    )


def _plain_text_and_mentions(text, native_mentions):
    marked = text
    markers = []
    for index, (_token, details) in enumerate((native_mentions or {}).items()):
        user_id, name = details
        if not user_id:
            continue
        anchor = _native_mention_anchor(user_id, name)
        if anchor not in marked:
            continue
        start = f"\ue000TARDMENTION{index}BEGIN\ue001"
        end = f"\ue000TARDMENTION{index}END\ue001"
        marked = marked.replace(anchor, start + escape(str(name), quote=True) + end, 1)
        markers.append((start, end, int(user_id), str(name)))

    marked = plain_text(marked)
    output = []
    spans = []
    cursor = 0
    output_length = 0
    for start, end, user_id, name in markers:
        marker_start = marked.find(start, cursor)
        marker_end = marked.find(end, marker_start + len(start)) if marker_start >= 0 else -1
        if marker_start < 0 or marker_end < 0:
            continue
        prefix = marked[cursor:marker_start]
        output.append(prefix)
        output_length += len(prefix)
        label = marked[marker_start + len(start):marker_end]
        label_start = output_length
        output.append(label)
        output_length += len(label)
        spans.append((label_start, output_length, user_id, name))
        cursor = marker_end + len(end)
    output.append(marked[cursor:])
    return "".join(output), spans


def _mention_entities(text, spans, chunk_start, chunk_end):
    entities = []
    for start, end, user_id, name in spans:
        if not chunk_start <= start < end <= chunk_end:
            continue
        first_name, _, last_name = name.partition(" ")
        if not first_name:
            first_name = "Member"
        offset = len(text[chunk_start:start].encode("utf-16-le")) // 2
        length = len(text[start:end].encode("utf-16-le")) // 2
        entities.append(MessageEntity(
            type="text_mention",
            offset=offset,
            length=length,
            user=User(
                id=user_id,
                first_name=first_name[:64],
                last_name=last_name[:64] or None,
                is_bot=False,
            ),
        ))
    return entities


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


def _preview_rich_message(text):
    html = format_answer(text, streaming=True)
    if not is_valid_rich_html(html):
        html = recover_rich_blocks(html)
    if not is_valid_rich_html(html):
        return None
    if len(html) > MAX_RICH_MESSAGE_LENGTH:
        return None
    return {"html": html} if html else None


def preview_boundary(text):
    matches = re.finditer(r"\s+|[,;:.!?。！？](?=\s|$)", text)
    end = max((match.end() for match in matches), default=0)
    return text[:end] if len(text) - end < 32 else text


def retry_seconds(error):
    delay = error.retry_after
    return delay.total_seconds() if hasattr(delay, "total_seconds") else float(delay)


class RichMessageDraft:
    THINKING_DELAY_SECONDS = 0.05
    UPDATE_INTERVAL_SECONDS = 0.35
    STATUS_DELAY_SECONDS = 0.35

    def __init__(self, message, bot, started_at):
        self.message = message
        self.bot = bot
        self.started_at = started_at
        self.draft_id = secrets.randbelow(2**31 - 1) + 1
        self.first_preview_sent_ms = None
        self._text = ""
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
        self._status_sent = ""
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
        self._thinking_sent = False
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
        return preview_boundary(self._text)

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
        except RetryAfter as error:
            await asyncio.sleep(retry_seconds(error))
            self._changed.set()
            return
        except (TelegramError, asyncio.TimeoutError) as error:
            stage = "answer_preview" if answer_preview else "thinking"
            logger.warning(
                "Telegram rich draft stopped (stage=%s, reason=%s).",
                stage,
                type(error).__name__,
            )
            self._disabled = True
            return

        if revision != self._revision or (not answer_preview and self._text):
            return
        self._last_preview = rich_message
        if rich_message["html"] == "<tg-thinking>Thinking...</tg-thinking>":
            self._thinking_sent = True
            return
        if not answer_preview:
            self._status_sent = self._status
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
                self._changed.clear()
                if self._status_sent or self._thinking_sent:
                    await self._changed.wait()
                    continue
                delay = self.STATUS_DELAY_SECONDS if self._status else self.THINKING_DELAY_SECONDS
                remaining = self._phase_started_at + delay - time.perf_counter()
                if remaining > 0:
                    try:
                        await asyncio.wait_for(self._changed.wait(), remaining)
                        continue
                    except asyncio.TimeoutError:
                        if self._changed.is_set():
                            continue
                status = escape(self._status or "Thinking...")
                await self._send(
                    {"html": f"<tg-thinking>{status}</tg-thinking>"},
                    self._revision,
                )
                continue

            if not self._finished:
                await self._changed.wait()
                if self._has_answer_preview:
                    delay = self.UPDATE_INTERVAL_SECONDS
                    if len(self._text) > 2000:
                        delay *= 2
                    await asyncio.sleep(delay)
            self._changed.clear()
            if not self._text and self._finished:
                return
            source = self._boundary_text()
            if not source:
                if self._finished:
                    return
                continue

            rich_message = _preview_rich_message(source)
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
        label = event.query_label
        return "Searching the web" + (
            f"\n{label}" if label else ""
        )
    if event.state == "reviewing":
        text = f"Reviewing {event.result_count} result"
        if event.result_count != 1:
            text += "s"
        if event.domains:
            text += "\n" + ", ".join(event.domains)
        return text
    if event.state == "retrying":
        return "Trying a broader query"
    return ""


async def reply_answer(
    message,
    text,
    bot,
    reply_to_original=True,
    native_mentions=None,
):
    if not is_valid_rich_html(text):
        logger.warning(
            "Rich fallback (reason=local_validation); sending plain text."
        )
        await reply_plain_answer(
            message,
            text,
            reply_to_original,
            native_mentions=native_mentions,
        )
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
        await reply_plain_answer(
            message,
            text,
            reply_to_original,
            native_mentions=native_mentions,
        )


async def send_answer(
    message,
    answer,
    bot,
    *,
    reply_to_original=True,
    native_mentions=None,
):
    answer = format_answer(answer)
    for token, details in (native_mentions or {}).items():
        user_id, name = details
        if not user_id:
            answer = answer.replace(token, "")
            continue
        anchor = _native_mention_anchor(user_id, name)
        answer = answer.replace(token, anchor, 1)
        answer = answer.replace(token, "")
    if not is_valid_rich_html(answer):
        answer = recover_rich_blocks(answer)
    chunks = _split_rich_answer(answer)
    if chunks is None:
        logger.warning(
            "Rich fallback (reason=single_block_limit); sending plain text."
        )
        await reply_plain_answer(
            message,
            answer,
            reply_to_original,
            native_mentions=native_mentions,
        )
        return
    if len(chunks) > 1:
        logger.info("Rich answer split into %s Telegram messages.", len(chunks))
    for index, chunk in enumerate(chunks):
        await reply_answer(
            message,
            chunk,
            bot,
            reply_to_original=reply_to_original and index == 0,
            native_mentions=native_mentions,
        )
