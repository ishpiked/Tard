import logging
import re
from html import escape
from html.parser import HTMLParser

from telegram import ReplyParameters
from telegram.error import BadRequest

from services.formatting import format_answer

logger = logging.getLogger(__name__)

MAX_RICH_MESSAGE_LENGTH = 32768
_RICH_TAGS = {
    "a", "aside", "b", "blockquote", "br", "caption", "cite", "code",
    "del", "details", "footer", "h1", "h2", "h3", "h4", "h5", "h6",
    "hr", "ins", "li", "mark", "ol", "p", "pre", "s", "strong",
    "sub", "summary", "sup", "table", "td", "th", "tr", "tg-math",
    "tg-math-block", "tg-spoiler", "tg-time", "u", "ul",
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

    def handle_starttag(self, tag, attrs):
        if tag in {"td", "th"}:
            if self.parts and not self.parts[-1].endswith("\n"):
                self.parts.append(" | ")
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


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
            if stack:
                stack.pop()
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


async def reply_answer(message, text, bot, reply_to_original=True):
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


async def send_answer(message, answer, bot):
    answer = format_answer(answer)
    if not is_valid_rich_html(answer):
        answer = recover_rich_blocks(answer)
    chunks = _split_rich_answer(answer)
    if chunks is None:
        logger.warning(
            "Rich fallback (reason=single_block_limit); sending plain text."
        )
        await reply_plain_answer(message, answer)
        return
    if len(chunks) > 1:
        logger.info("Rich answer split into %s Telegram messages.", len(chunks))
    for index, chunk in enumerate(chunks):
        await reply_answer(
            message,
            chunk,
            bot,
            reply_to_original=index == 0,
        )
