import asyncio
import logging
import re
import secrets
import time
from html import escape
from html import unescape
from html.parser import HTMLParser
from urllib.parse import urlsplit

from telegram import ReplyParameters
from telegram.error import BadRequest, TelegramError

from services.formatting import format_answer
from services.request import current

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

_RICH_FORMAT_REJECTION_PATTERN = re.compile(
    r"(?:can't parse|cannot parse|parse entities|parse mode|"
    r"unsupported start tag|tag.*not closed|tag.*not opened|"
    r"entity.*bounds|message.*too long|text.*too long|"
    r"message_too_long|message is too long)",
    re.IGNORECASE,
)
_MISSING_REPLY_TARGET_PATTERN = re.compile(
    r"(?:replied message not found|reply.*not found|"
    r"message (?:to be )?replied to not found|"
    r"message_id_invalid)",
    re.IGNORECASE,
)


def _sanitized_telegram_error(error):
    description = getattr(error, "message", "") or str(error)
    if _RICH_FORMAT_REJECTION_PATTERN.search(description):
        return "rich_format_or_size_rejection"
    if _MISSING_REPLY_TARGET_PATTERN.search(description):
        return "missing_reply_target"
    if isinstance(error, (asyncio.TimeoutError, TelegramError)):
        return "routing_or_delivery_timeout" if isinstance(
            error,
            asyncio.TimeoutError,
        ) else "routing_or_permission_error"
    return "routing_or_permission_error"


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
        self.markdown_spoiler = False
        self.code_depth = 0
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "tg-spoiler":
            self.spoiler_depth += 1
            return
        if self.spoiler_depth:
            return
        if tag == "a":
            self.links.append(
                ((dict(attrs).get("href") or ""), len(self.parts))
            )
        if tag in {"code", "pre"}:
            self.code_depth += 1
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
        if self.spoiler_depth:
            return
        if tag == "a" and self.links:
            url, start = self.links.pop()
            visible = "".join(self.parts[start:])
            if _valid_source_url(url) and url not in visible:
                self.parts.append(f" ({url})")
        if tag in {"code", "pre"}:
            self.code_depth = max(0, self.code_depth - 1)
        if tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.spoiler_depth:
            return
        if self.code_depth:
            if not self.markdown_spoiler:
                self.parts.append(data)
            return

        position = 0
        while position < len(data):
            if data.startswith("||", position):
                backslashes = 0
                previous = position - 1
                while previous >= 0 and data[previous] == "\\":
                    backslashes += 1
                    previous -= 1
                if backslashes % 2 == 0:
                    self.markdown_spoiler = not self.markdown_spoiler
                    position += 2
                    continue
            if not self.markdown_spoiler:
                self.parts.append(data[position])
            position += 1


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


def _plain_chunk(text, chunk_index=0):
    if len(text) <= 4000:
        return text, ""
    split_at = text.rfind("\n", 0, 4000)
    if split_at < 2000:
        split_at = text.rfind(" ", 0, 4000)
    if split_at < 2000:
        # Telegram counts Unicode characters, and Python indices are
        # character-safe, so emoji sequences are not cut bytewise.
        split_at = 4000
    chunk = text[:split_at].rstrip()
    remainder = text[split_at:].lstrip()
    return chunk, remainder


async def reply_plain_answer(
    message,
    text,
    reply_to_original=True,
    bot=None,
    chunk_index=0,
    request_id=None,
):
    text = plain_text(text)
    if not text:
        text = "I could not format a readable response. Please try again."
    is_first_chunk = True
    while text:
        chunk, text = _plain_chunk(text)
        parameters = {"chat_id": message.chat_id, "text": chunk}
        if is_first_chunk and reply_to_original:
            parameters["reply_parameters"] = {
                "message_id": message.message_id,
            }
        if message.message_thread_id is not None:
            parameters["message_thread_id"] = message.message_thread_id
        if (
            getattr(message, "business_connection_id", None)
            is not None
        ):
            parameters["business_connection_id"] = (
                message.business_connection_id
            )
        reply_set = "reply_parameters" in parameters
        topic_set = "message_thread_id" in parameters
        if is_first_chunk and reply_to_original:
            try:
                if bot is not None:
                    await bot.do_api_request("sendMessage", parameters)
                else:
                    await message.reply_text(
                        chunk,
                        parse_mode=None,
                        reply_parameters=ReplyParameters(
                            message_id=message.message_id,
                        ),
                    )
            except (BadRequest, asyncio.TimeoutError, TelegramError) as error:
                reason = _sanitized_telegram_error(error)
                logger.warning(
                    "Telegram plain send failed "
                    "(request_id=%s, stage=sendMessage, "
                    "chunk_index=%s, chunk_length=%s, "
                    "reply_set=%s, topic_set=%s, reason=%s).",
                    request_id or "untracked",
                    chunk_index,
                    len(chunk),
                    reply_set,
                    topic_set,
                    reason,
                )
                if (
                    isinstance(error, BadRequest)
                    and reason == "missing_reply_target"
                ):
                    parameters.pop("reply_parameters", None)
                    retry_reply_set = False
                    try:
                        if bot is not None:
                            await bot.do_api_request(
                                "sendMessage",
                                parameters,
                            )
                        else:
                            await message.reply_text(
                                chunk,
                                parse_mode=None,
                                do_quote=False,
                            )
                    except Exception as retry_error:
                        logger.warning(
                            "Telegram plain send failed "
                            "(request_id=%s, "
                            "stage=sendMessage_without_reply, "
                            "chunk_index=%s, chunk_length=%s, "
                            "reply_set=%s, topic_set=%s, reason=%s).",
                            request_id or "untracked",
                            chunk_index,
                            len(chunk),
                            retry_reply_set,
                            topic_set,
                            _sanitized_telegram_error(retry_error),
                        )
                        return False
                else:
                    return False
        else:
            try:
                if bot is not None:
                    await bot.do_api_request("sendMessage", parameters)
                else:
                    await message.reply_text(
                        chunk,
                        parse_mode=None,
                        do_quote=False,
                    )
            except (BadRequest, asyncio.TimeoutError, TelegramError) as error:
                logger.warning(
                    "Telegram plain send failed "
                    "(request_id=%s, stage=sendMessage, "
                    "chunk_index=%s, chunk_length=%s, "
                    "reply_set=%s, topic_set=%s, reason=%s).",
                    request_id or "untracked",
                    chunk_index,
                    len(chunk),
                    reply_set,
                    topic_set,
                    _sanitized_telegram_error(error),
                )
                return False
        acknowledge()
        is_first_chunk = False
        chunk_index += 1
    return True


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
            if current:
                chunks.append(current)
                current = ""
            readable = plain_text(block)
            while readable:
                part, readable = _plain_chunk(readable)
                chunks.append(f"<p>{escape(part)}</p>")
            continue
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


class _Citations(HTMLParser):
    """Discard model destinations, then create anchors from request metadata."""

    def __init__(self, sources):
        super().__init__()
        self.sources = sources
        self.parts = []
        self.code = 0
        self.cited = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            return
        if tag in ("pre", "code"):
            self.code += 1
        self.parts.append(self.get_starttag_text())

    def handle_startendtag(self, tag, attrs):
        if tag != "a":
            self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        if tag in ("pre", "code"):
            self.code = max(0, self.code - 1)
        if tag != "a":
            self.parts.append(f"</{tag}>")

    def handle_data(self, text):
        if self.code:
            self.parts.append(escape(text))
            return
        text = re.sub(r"(?i)\b(?:https?://|www\.)\S+", "", text)
        self.parts.append(re.sub(r"\[(S\d+)\]|\b(S\d+)\b", self.link, escape(text)))

    def link(self, match):
        key = match.group(1) or match.group(2)
        url = self.sources.get(key, "")
        if not _valid_source_url(url):
            return ""
        self.cited.add(key)
        return f'<a href="{escape(url, quote=True)}">[{key}]</a>'


def _valid_source_url(url):
    if not isinstance(url, str):
        return False
    try:
        parsed = urlsplit(url)
        return (
            parsed.scheme in {"http", "https"}
            and bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
            and parsed.port in (
                None,
                443 if parsed.scheme == "https" else 80,
            )
            and not any(ord(character) < 32 for character in url)
        )
    except ValueError:
        return False


def _quote_matches(source, quote):
    normalized_quote = " ".join(unescape(quote).split()).casefold()
    normalized_source = " ".join(unescape(source).split()).casefold()
    return bool(normalized_quote) and normalized_quote in normalized_source


def render_answer(text, streaming=False):
    request = current.get()
    pullquote_validator = None
    if request and request.source_quotes:
        pullquote_validator = lambda source_id, quote: (
            source_id in request.source_quotes
            and _quote_matches(request.source_quotes[source_id], quote)
        )
    html = format_answer(
        text,
        streaming=streaming,
        pullquote_validator=pullquote_validator,
    )
    if not is_valid_rich_html(html):
        html = recover_rich_blocks(html)
    if request and request.sources is not None:
        sources = {
            key: url for key, url in request.sources.items()
            if _valid_source_url(url)
        }
        parser = _Citations(sources)
        parser.feed(html)
        parser.close()
        html = "".join(parser.parts)
        if not streaming and parser.cited:
            footer_links = []
            for key in sorted(
                parser.cited,
                key=lambda item: int(item[1:]) if item[1:].isdigit() else 0,
            ):
                label = str(
                    request.source_labels.get(key, key)
                ).strip()[:80] or key
                url = sources[key]
                footer_links.append(
                    f'<a href="{escape(url, quote=True)}">'
                    f"{escape(label)}</a>"
                )
            if footer_links:
                separator = "" if html.rstrip().endswith("<hr/>") else "<hr/>"
                html = (
                    html.rstrip()
                    + separator
                    + "<footer>Sources: "
                    + " · ".join(footer_links)
                    + "</footer>"
                )
    return html


def acknowledge(html="", draft=False):
    request = current.get()
    if request is None:
        return
    if request.first_ms is None:
        request.first_ms = request.elapsed()
    if not draft:
        request.cited.update(re.findall(r'<a href="[^"]+">\[(S\d+)\]</a>', html)
                             if request.sources else ())


def _preview_rich_message(text):
    html = render_answer(text, streaming=True)
    if not is_valid_rich_html(html):
        return None
    if len(html) > MAX_RICH_MESSAGE_LENGTH:
        return None
    return {"html": html} if html else None


class RichMessageDraft:
    THINKING_DELAY_SECONDS = 1.0
    RESEARCH_DELAY_SECONDS = 0.45
    UPDATE_INTERVAL_SECONDS = 0.35

    def __init__(self, message, bot, started_at):
        self.message = message
        self.bot = bot
        self.started_at = started_at
        self.draft_id = secrets.randbelow(2**31 - 1) + 1
        self.first_preview_sent_ms = None
        self.first_panel_sent_ms = None
        self._text = ""
        self._last_preview = None
        self._phase_started_at = time.perf_counter()
        self._research_started_at = None
        self._research_label = ""
        self._research_link = False
        self._link_state = "reading"
        self._source_rows = []
        self._additional_source_labels = set()
        self._additional_source_count = 0
        self._research_active = False
        self._research_visible = False
        self._writing = False
        self._terminal_text = None
        self._terminal_sent = asyncio.Event()
        self._revision = 0
        self._processed_revision = -1
        self._thinking_sent = False
        self._has_answer_preview = False
        self._changed = asyncio.Event()
        self._finished = False
        self._disabled = False

    async def add_text(self, text):
        if not self._text and not text.strip():
            return
        self._text += text
        self._revision += 1
        self._changed.set()

    async def begin_research(self, label, is_link=False):
        self._research_label = self._clean_source_label(label)
        self._research_link = is_link
        self._link_state = "reading"
        self._source_rows = []
        self._additional_source_labels = set()
        self._additional_source_count = 0
        self._research_started_at = time.perf_counter()
        self._research_active = True
        self._research_visible = False
        self._writing = False
        self._revision += 1
        self._changed.set()

    async def update_research_source(self, source, state):
        if state == "query":
            self._research_label = self._clean_source_label(source)
            self._revision += 1
            self._changed.set()
            return
        states = {
            "reading": "Reading",
            "read": "Read",
            "unavailable": "Source unavailable",
        }
        status = states.get(state)
        if status is None:
            return
        label = self._clean_source_label(source)
        if self._research_link:
            self._link_state = status.lower()
        else:
            existing = next(
                (
                    row for row in self._source_rows
                    if row["label"].casefold() == label.casefold()
                ),
                None,
            )
            if existing is not None:
                existing["status"] = status
            elif len(self._source_rows) < 3:
                self._source_rows.append(
                    {"label": label, "status": status}
                )
            else:
                if status == "Read":
                    key = label.casefold()
                    if (
                        key not in self._additional_source_labels
                        and not any(
                            row["label"].casefold() == key
                            for row in self._source_rows
                        )
                    ):
                        self._additional_source_labels.add(key)
                        self._additional_source_count = len(
                            self._additional_source_labels
                        )
        self._revision += 1
        self._changed.set()

    async def end_research(self):
        self._research_active = False
        self._revision += 1
        self._changed.set()

    async def set_writing(self):
        if not self._writing:
            self._writing = True
            self._revision += 1
            self._changed.set()

    async def terminate(self, text):
        self._terminal_text = text
        self._research_visible = False
        self._revision += 1
        self._changed.set()
        if not self._disabled:
            try:
                await asyncio.wait_for(
                    self._terminal_sent.wait(),
                    timeout=0.25,
                )
            except asyncio.TimeoutError:
                terminal = {"html": f"<p>{escape(text)}</p>"}
                try:
                    await asyncio.wait_for(
                        self._send(
                            terminal,
                            self._revision,
                            stage="terminal_preview",
                        ),
                        timeout=0.5,
                    )
                except asyncio.TimeoutError:
                    self._disabled = True
                    logger.warning(
                        "Telegram rich draft stopped "
                        "(stage=terminal_preview, reason=TimeoutError)."
                    )
                except Exception as error:
                    self._disabled = True
                    logger.warning(
                        "Telegram rich draft stopped "
                        "(stage=terminal_preview, reason=%s).",
                        type(error).__name__,
                    )
                self._terminal_sent.set()

    async def reset(self):
        self._text = ""
        self._last_preview = None
        self._phase_started_at = time.perf_counter()
        self._revision += 1
        self._thinking_sent = False
        self._has_answer_preview = False
        self.first_preview_sent_ms = None
        self._changed.set()

    async def finish(self):
        self._finished = True
        self._revision += 1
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

    @staticmethod
    def _clean_source_label(label):
        cleaned = "".join(
            character
            for character in str(label)
            if character.isalnum() or character in " .&'’_-"
        ).strip(" .&'’_-")
        return cleaned[:48] or "Source"

    def _research_html(self):
        if not self._research_visible:
            return ""
        if self._research_link:
            if self._link_state == "reading":
                status = "Reading"
            elif self._link_state == "read":
                status = "Read"
            else:
                status = "Source unavailable"
            content = (
                f"<p><b>{status}</b> · "
                f"<code>{escape(self._research_label)}</code></p>"
            )
        else:
            content = (
                f"<p><b>Looking up</b> · "
                f"{escape(self._research_label)}</p>"
            )
            if self._source_rows:
                rows = "".join(
                    f"<li>{escape(row['label'])} · "
                    f"{escape(row['status'])}</li>"
                    for row in self._source_rows
                )
                if self._additional_source_count:
                    rows += (
                        f"<li>+ {self._additional_source_count} more</li>"
                    )
                content += f"<ul>{rows}</ul>"
        if self._writing:
            content += "<p><b>Writing</b></p>"
        return content

    def _current_preview(self):
        source = self._boundary_text()
        parts = []
        panel = self._research_html()
        if panel:
            parts.append(panel)
        if source:
            answer = _preview_rich_message(source)
            if answer is None:
                return None, bool(source.strip())
            parts.append(answer["html"])
        if not parts:
            return None, False
        html = "".join(parts)
        if not is_valid_rich_html(html):
            return None, bool(source.strip())
        return {"html": html}, bool(source.strip())

    async def _send(
        self,
        rich_message,
        revision,
        answer_preview=False,
        stage=None,
    ):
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
            logger.warning(
                "Telegram rich draft stopped (stage=%s, reason=%s).",
                stage or ("answer_preview" if answer_preview else "thinking"),
                type(error).__name__,
            )
            self._disabled = True
            self._terminal_sent.set()
            return False

        if answer_preview:
            acknowledge(draft=True)
        if revision != self._revision:
            return True
        self._last_preview = rich_message
        if rich_message["html"] == "<tg-thinking>Thinking...</tg-thinking>":
            self._thinking_sent = True
            return True
        if answer_preview:
            self._has_answer_preview = True
            if self.first_preview_sent_ms is None:
                self.first_preview_sent_ms = (
                    time.perf_counter() - self.started_at
                ) * 1000
                logger.info(
                    "Telegram first answer preview sent (duration_ms=%.1f).",
                    self.first_preview_sent_ms,
                )
        if self._research_visible and self.first_panel_sent_ms is None:
            self.first_panel_sent_ms = (
                time.perf_counter() - self.started_at
            ) * 1000
            logger.info(
                "Telegram first research panel sent (duration_ms=%.1f).",
                self.first_panel_sent_ms,
            )
        return True

    async def _render_current(self, stage="research_panel"):
        revision = self._revision
        self._processed_revision = revision
        rich_message, answer_preview = self._current_preview()
        if rich_message is not None and rich_message != self._last_preview:
            await self._send(
                rich_message,
                revision,
                answer_preview=answer_preview,
                stage=stage,
            )

    async def _run(self):
        while not self._disabled:
            if self._terminal_text is not None:
                terminal = {
                    "html": f"<p>{escape(self._terminal_text)}</p>",
                }
                await self._send(
                    terminal,
                    self._revision,
                    stage="terminal_preview",
                )
                self._terminal_sent.set()
                return

            if self._research_active and not self._research_visible:
                research_started = self._research_started_at or time.perf_counter()
                delay = (
                    research_started
                    + self.RESEARCH_DELAY_SECONDS
                    - time.perf_counter()
                )
                if delay <= 0:
                    self._research_visible = True
                    await self._render_current()
                    continue

            if self._revision != self._processed_revision:
                source = self._boundary_text()
                if source or self._research_visible:
                    if self._has_answer_preview or self._research_visible:
                        await asyncio.sleep(self.UPDATE_INTERVAL_SECONDS)
                    await self._render_current(
                        "answer_preview" if source else "research_panel"
                    )
                    continue
                self._processed_revision = self._revision

            if self._research_active and not self._research_visible:
                research_started = self._research_started_at or time.perf_counter()
                timeout = max(
                    0,
                    research_started
                    + self.RESEARCH_DELAY_SECONDS
                    - time.perf_counter(),
                )
                self._changed.clear()
                if self._revision != self._processed_revision:
                    continue
                timer = asyncio.get_running_loop().call_later(timeout, self._changed.set)
                try:
                    await self._changed.wait()
                finally:
                    timer.cancel()
                continue

            if (
                not self._text
                and not self._finished
                and not self._thinking_sent
                and not self._research_visible
            ):
                timeout = max(
                    0,
                    self._phase_started_at
                    + self.THINKING_DELAY_SECONDS
                    - time.perf_counter(),
                )
                if timeout <= 0:
                    await self._send(
                        {"html": "<tg-thinking>Thinking...</tg-thinking>"},
                        self._revision,
                    )
                    self._processed_revision = self._revision
                    continue
                self._changed.clear()
                if self._revision != self._processed_revision:
                    continue
                timer = asyncio.get_running_loop().call_later(timeout, self._changed.set)
                try:
                    await self._changed.wait()
                finally:
                    timer.cancel()
                continue

            if self._finished:
                if self._revision != self._processed_revision:
                    await self._render_current("answer_preview")
                return

            self._changed.clear()
            if self._revision != self._processed_revision:
                continue
            await self._changed.wait()


async def reply_answer(
    message,
    text,
    bot,
    reply_to_original=True,
    chunk_index=0,
    request_id=None,
):
    if not is_valid_rich_html(text):
        logger.warning(
            "Rich fallback (reason=local_validation); sending plain text."
        )
        return await reply_plain_answer(
            message,
            text,
            reply_to_original,
            bot,
            chunk_index,
            request_id,
        )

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
    except (BadRequest, asyncio.TimeoutError, TelegramError) as error:
        reason = _sanitized_telegram_error(error)
        reply_set = "reply_parameters" in parameters
        topic_set = "message_thread_id" in parameters
        logger.warning(
            "Telegram rich send failed (request_id=%s, "
            "stage=sendRichMessage, chunk_index=%s, chunk_length=%s, "
            "reply_set=%s, topic_set=%s, reason=%s).",
            request_id or "untracked",
            chunk_index,
            len(text),
            reply_set,
            topic_set,
            reason,
        )
        if isinstance(error, BadRequest) and reason == "missing_reply_target":
            parameters.pop("reply_parameters", None)
            try:
                await bot.do_api_request("sendRichMessage", parameters)
                acknowledge(text)
                return True
            except (BadRequest, asyncio.TimeoutError, TelegramError) as retry_error:
                retry_reason = _sanitized_telegram_error(retry_error)
                logger.warning(
                    "Telegram rich send failed (request_id=%s, "
                    "stage=sendRichMessage_without_reply, chunk_index=%s, "
                    "chunk_length=%s, reply_set=False, topic_set=%s, "
                    "reason=%s).",
                    request_id or "untracked",
                    chunk_index,
                    len(text),
                    "message_thread_id" in parameters,
                    retry_reason,
                )
                if (
                    isinstance(retry_error, BadRequest)
                    and retry_reason == "rich_format_or_size_rejection"
                ):
                    logger.warning(
                        "Rich fallback (reason=telegram_rejected); "
                        "sending plain text."
                    )
                    return await reply_plain_answer(
                        message,
                        text,
                        False,
                        bot,
                        chunk_index,
                        request_id,
                    )
                return False
        if (
            isinstance(error, BadRequest)
            and reason == "rich_format_or_size_rejection"
        ):
            logger.warning(
                "Rich fallback (reason=telegram_rejected); sending plain text."
            )
            return await reply_plain_answer(
                message,
                text,
                reply_to_original,
                bot,
                chunk_index,
                request_id,
            )
        return False
    acknowledge(text)
    return True


async def send_answer(message, answer, bot, request_id=None):
    answer = render_answer(answer)
    chunks = _split_rich_answer(answer)
    if chunks is None:
        logger.warning(
            "Rich fallback (reason=single_block_limit); sending plain text."
        )
        return await reply_plain_answer(
            message,
            answer,
            True,
            bot,
            0,
            request_id,
        )
    if len(chunks) > 1:
        logger.info("Rich answer split into %s Telegram messages.", len(chunks))
    for index, chunk in enumerate(chunks):
        delivered = await reply_answer(
            message,
            chunk,
            bot,
            reply_to_original=index == 0,
            chunk_index=index,
            request_id=request_id,
        )
        if not delivered:
            logger.warning(
                "Telegram answer routing stopped (request_id=%s, "
                "stage=sendRichMessage_or_sendMessage, "
                "chunk_index=%s, chunk_length=%s).",
                request_id or "untracked",
                index,
                len(chunk),
            )
            break
    return delivered
