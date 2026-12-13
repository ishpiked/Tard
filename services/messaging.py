import logging
import re
from html.parser import HTMLParser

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


async def reply_plain_answer(message, text):
    text = plain_text(text)
    if not text:
        text = "I could not format a readable response. Please try again."
    for offset in range(0, len(text), 4000):
        await message.reply_text(text[offset:offset + 4000])


async def reply_answer(message, text, bot):
    if not is_valid_rich_html(text):
        logger.warning("Model response was not valid safe rich HTML; sending plain text.")
        await reply_plain_answer(message, text)
        return

    parameters = {
        "chat_id": message.chat_id,
        "rich_message": {"html": text},
        "reply_parameters": {"message_id": message.message_id},
    }
    if message.message_thread_id is not None:
        parameters["message_thread_id"] = message.message_thread_id
    if message.business_connection_id is not None:
        parameters["business_connection_id"] = message.business_connection_id

    try:
        await bot.do_api_request("sendRichMessage", parameters)
    except BadRequest:
        logger.warning("Telegram rejected rich answer; using plain text.")
        await reply_plain_answer(message, text)


async def send_answer(message, answer, bot):
    answer = format_answer(answer)
    if len(answer) > MAX_RICH_MESSAGE_LENGTH:
        logger.warning("Model response exceeded Telegram's rich message limit.")
        await reply_plain_answer(message, answer)
        return
    await reply_answer(message, answer, bot)
