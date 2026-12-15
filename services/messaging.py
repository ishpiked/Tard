import asyncio
import logging
import re
import secrets
import time
from html import escape
from html.parser import HTMLParser

from telegram import ReplyParameters
from telegram.error import BadRequest, TelegramError

from services.formatting import (
    clean_user_text,
    plain_text,
    render_answer,
)

logger = logging.getLogger(__name__)

MAX_RICH_MESSAGE_LENGTH = 32768
MAX_RICH_BLOCKS = 500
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


def is_valid_rich_html(text):
    if not text or len(text.encode("utf-8")) > MAX_RICH_MESSAGE_LENGTH:
        return False
    validator = _RichHTMLValidator()
    try:
        validator.validate(text)
    except ValueError:
        return False
    return True


def _split_text(text, limit):
    remaining = text
    while remaining:
        if len(remaining) <= limit:
            yield remaining
            return
        newline = remaining.rfind("\n", 0, limit)
        space = remaining.rfind(" ", 0, limit)
        split_at = newline + 1 if newline >= limit // 2 else 0
        if not split_at and space >= limit // 2:
            split_at = space + 1
        if not split_at:
            split_at = limit
        yield remaining[:split_at]
        remaining = remaining[split_at:]


async def reply_plain_answer(
    message,
    text,
    reply_to_original=True,
    already_plain=False,
):
    text = text if already_plain else plain_text(text)
    if not text:
        text = "I could not format a readable response. Please try again."
    is_first_chunk = True
    for chunk in _split_text(text, 4000):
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


def _rich_block_cost(block):
    cost = 1
    if block.kind in {"ordered_list", "bullets"}:
        cost += block.rich.count("<li>")
    elif block.kind == "table":
        cost += block.rich.count("<tr>")
    elif block.kind == "key_value_rows":
        cost = max(1, block.rich.count("<p>"))
    return cost


def rich_block_count(blocks):
    return sum(_rich_block_cost(block) for block in blocks)


def _split_rendered_blocks(blocks):
    expanded = []
    for block in blocks:
        block_cost = _rich_block_cost(block)
        if block_cost > MAX_RICH_BLOCKS:
            block = type(block)(
                "paragraph",
                f"<p>{escape(block.plain)}</p>",
                block.plain,
            )
            block_cost = 1
        if len(block.rich.encode("utf-8")) <= MAX_RICH_MESSAGE_LENGTH:
            expanded.append(block)
            continue
        code = block.kind == "code"
        opening = "<pre><code>" if code else "<p>"
        closing = "</code></pre>" if code else "</p>"
        for part in _split_text(block.plain, 5000):
            expanded.append(
                type(block)(
                    block.kind,
                    f"{opening}{escape(part)}{closing}",
                    part,
                )
            )

    chunks = []
    current = []
    current_length = 0
    current_cost = 0
    for block in expanded:
        block_cost = _rich_block_cost(block)
        rich_length = len(block.rich.encode("utf-8"))
        if current and (
            current_length + rich_length > MAX_RICH_MESSAGE_LENGTH
            or current_cost + block_cost > MAX_RICH_BLOCKS
        ):
            chunks.append(current)
            current = []
            current_length = 0
            current_cost = 0
        current.append(block)
        current_length += rich_length
        current_cost += block_cost
    if current:
        chunks.append(current)
    return chunks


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


def _preview_rich_message(text, intent=None):
    rendered = render_answer(
        text,
        intent=intent,
        streaming=True,
    )
    if rich_block_count(rendered.blocks) > MAX_RICH_BLOCKS:
        return None
    html = rendered.rich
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

    def __init__(self, message, bot, started_at, intent=None):
        self.message = message
        self.bot = bot
        self.started_at = started_at
        self.intent = intent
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
        if rich_message["html"] == "<tg-thinking>Thinking...</tg-thinking>":
            self._thinking_sent = True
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
                            status = escape(self._status)
                            await self._send(
                                {
                                    "html": (
                                        "<tg-thinking>"
                                        f"{status}"
                                        "</tg-thinking>"
                                    ),
                                },
                                self._revision,
                            )
                            self._status_sent = self._status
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
            if not source:
                if self._finished:
                    return
                continue

            rich_message = _preview_rich_message(
                source,
                intent=self.intent,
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
    fallback_text=None,
):
    fallback_text = fallback_text or plain_text(text)
    if not is_valid_rich_html(text):
        logger.warning(
            "Rich fallback (reason=local_validation); sending plain text."
        )
        await reply_plain_answer(
            message,
            fallback_text,
            reply_to_original,
            already_plain=True,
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
            fallback_text,
            reply_to_original,
            already_plain=True,
        )


async def send_answer(message, answer, bot, sources=None, intent=None):
    rendered = render_answer(answer, sources=sources, intent=intent)
    blocks = []
    for block in rendered.blocks:
        if is_valid_rich_html(block.rich):
            blocks.append(block)
            continue
        logger.warning(
            "Rich block degraded (reason=local_validation)."
        )
        blocks.append(
            type(block)(
                "paragraph",
                f"<p>{escape(block.plain)}</p>" if block.plain else "",
                block.plain,
            )
        )
    chunks = _split_rendered_blocks(blocks)
    if not chunks:
        await reply_plain_answer(
            message,
            "I could not format a readable response. Please try again.",
            already_plain=True,
        )
        return
    if len(chunks) > 1:
        logger.info("Rich answer split into %s Telegram messages.", len(chunks))
    for index, chunk_blocks in enumerate(chunks):
        await reply_answer(
            message,
            "".join(block.rich for block in chunk_blocks),
            bot,
            reply_to_original=index == 0,
            fallback_text="\n\n".join(
                block.plain for block in chunk_blocks if block.plain
            ),
        )
