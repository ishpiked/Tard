import asyncio
import ipaddress
import logging
import math
import re
import secrets
import time
from collections import OrderedDict
from html import escape, unescape
from html.parser import HTMLParser
from urllib.parse import urlsplit

from telegram import InputFile, InputMediaPhoto, MessageEntity, ReplyParameters, User
from telegram.constants import ChatAction, ChatType
from telegram.error import BadRequest, RetryAfter, TelegramError

from services.formatting import _balance_streaming_html, clean_user_text, format_answer
from services.search import strip_leaked_tool_calls, without_sources
from services.rich import (
    RICH_HTML_ATTRIBUTES,
    RICH_HTML_TAGS,
    RICH_LIMITS,
    is_rtl_text,
)

logger = logging.getLogger(__name__)

MAX_RICH_MESSAGE_LENGTH = RICH_LIMITS["text_characters"]
MAX_RICH_MARKUP_LENGTH = 131072
_RICH_TAGS = RICH_HTML_TAGS
_VOID_TAGS = {"br", "hr", "img", "input", "tg-map"}
_BLOCK_TAGS = {
    "aside", "blockquote", "details", "footer", "h1", "h2", "h3", "h4",
    "h5", "h6", "hr", "li", "ol", "p", "pre", "table", "tr", "ul",
    "figure", "figcaption", "tg-map", "tg-collage", "tg-slideshow",
    "tg-button-row", "tg-document", "img", "video", "audio", "tg-math-block",
}
_BLOCK_COUNT_TAGS = _BLOCK_TAGS
_BLOCK_TAG_PATTERN = re.compile(
    r"<(?P<end>/)?(?P<tag>[A-Za-z][A-Za-z0-9:-]*)"
    r"(?:\s+[^<>]*?)?(?P<self_close>/)?>"
)


class _RichHTMLValidator(HTMLParser):
    def __init__(self, *, allow_draft_tags=False, photo_ids=()):
        super().__init__(convert_charrefs=False)
        self.allow_draft_tags = allow_draft_tags
        self.photo_sources = {f"tg://photo?id={key}" for key in photo_ids}
        self.stack = []
        self.character_count = 0
        self.block_count = 0
        self.media_count = 0
        self.anchors = set()
        self.references = set()
        self.anchor_links = []
        self.tables = []
        self.inline_button_counts = {}
        self._button_row_counts = []
        self._details_summary_counts = []

    @staticmethod
    def _bool_attribute(value, name):
        if value is not None:
            raise ValueError(f"Invalid {name} attribute.")

    @staticmethod
    def _integer(value, name, low=-2147483648, high=2147483647):
        if value is None or not re.fullmatch(r"-?\d{1,10}", value):
            raise ValueError(f"Invalid {name} attribute.")
        parsed = int(value)
        if not low <= parsed <= high:
            raise ValueError(f"Invalid {name} attribute.")
        return parsed

    @staticmethod
    def _safe_http_url(value):
        try:
            parsed = urlsplit(value or "")
            host = parsed.hostname
            if parsed.scheme not in {"http", "https"} or not host:
                return False
            if parsed.username is not None or parsed.password is not None:
                return False
            if host.lower() == "localhost" or host.lower().endswith((".localhost", ".local")):
                return False
            try:
                address = ipaddress.ip_address(host)
            except ValueError:
                return True
            return address.is_global
        except (ValueError, UnicodeError):
            return False

    @classmethod
    def _safe_link(cls, value):
        if cls._safe_http_url(value):
            return True
        if re.fullmatch(r"tg://user\?id=[1-9]\d{0,19}", value or ""):
            return True
        if (value or "").startswith("mailto:"):
            return bool(re.fullmatch(r"mailto:[^\s@]+@[^\s@]+", value))
        if (value or "").startswith("tel:"):
            return bool(re.fullmatch(r"tel:\+?[0-9(). -]{3,32}", value))
        return bool(re.fullmatch(r"#[A-Za-z0-9_-]{1,64}", value or ""))

    def _validate_attributes(self, tag, attributes):
        attrs = dict(attributes)
        if len(attrs) != len(attributes):
            raise ValueError("Duplicate rich HTML attributes.")
        if set(attrs) - RICH_HTML_ATTRIBUTES.get(tag, set()):
            raise ValueError("Unsupported rich HTML attributes.")

        if tag == "a":
            if set(attrs) == {"href"}:
                href = attrs["href"] or ""
                if not self._safe_link(href):
                    raise ValueError("Unsupported rich HTML link.")
                if href.startswith("#"):
                    self.anchor_links.append(href[1:])
            elif set(attrs) == {"name"}:
                name = attrs["name"] or ""
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
                    raise ValueError("Invalid rich HTML anchor.")
                if name in self.anchors or name in self.references:
                    raise ValueError("Duplicate rich HTML anchor.")
                self.anchors.add(name)
            else:
                raise ValueError("Unsupported rich HTML link attributes.")
        elif tag == "code" and attrs:
            if self.stack[-1:] != ["pre"]:
                raise ValueError("A language can only be set inside preformatted code.")
            if not re.fullmatch(
                r"language-[A-Za-z0-9_+-]{1,32}",
                attrs["class"] or "",
            ):
                raise ValueError("Invalid rich HTML code language.")
        elif tag == "tg-emoji":
            if set(attrs) != {"emoji-id"} or not re.fullmatch(r"\d{1,24}", attrs["emoji-id"] or ""):
                raise ValueError("Invalid Telegram custom emoji.")
        elif tag == "tg-time":
            if "unix" not in attrs or not re.fullmatch(r"-?\d{1,15}", attrs["unix"] or ""):
                raise ValueError("Invalid rich HTML timestamp.")
            fmt = attrs.get("format", "") or ""
            if not re.fullmatch(r"(?:r|w?[dD]?[tT]?)", fmt):
                raise ValueError("Invalid Telegram date-time format.")
        elif tag == "blockquote" and "expandable" in attrs:
            self._bool_attribute(attrs["expandable"], "expandable")
        elif tag == "details" and "open" in attrs:
            self._bool_attribute(attrs["open"], "open")
        elif tag == "ol":
            if "start" in attrs:
                self._integer(attrs["start"], "ordered list start")
            if attrs.get("type") not in (None, "1", "a", "A", "i", "I"):
                raise ValueError("Invalid ordered list type.")
            if "reversed" in attrs:
                self._bool_attribute(attrs["reversed"], "reversed")
        elif tag == "li":
            if "value" in attrs:
                self._integer(attrs["value"], "list item value")
            if attrs.get("type") not in (None, "1", "a", "A", "i", "I"):
                raise ValueError("Invalid list item type.")
        elif tag == "input":
            if attrs.get("type") != "checkbox" or set(attrs) - {"type", "checked"}:
                raise ValueError("Only checklist input is supported.")
            if "checked" in attrs:
                self._bool_attribute(attrs["checked"], "checked")
        elif tag == "img" and (attrs.get("src") or "").startswith("tg://emoji?id="):
            match = re.fullmatch(r"tg://emoji\?id=(\d{1,24})", attrs.get("src") or "")
            if match is None or set(attrs) - {"src", "alt"}:
                raise ValueError("Invalid custom emoji image attributes.")
        elif tag in {"img", "video", "audio", "tg-document"}:
            if not (tag == "img" and attrs.get("src") in self.photo_sources) and not self._safe_http_url(attrs.get("src")):
                raise ValueError("Media must use a public HTTP or HTTPS URL.")
            if "tg-spoiler" in attrs:
                self._bool_attribute(attrs["tg-spoiler"], "tg-spoiler")
            if tag == "img" and "alt" in attrs and attrs["alt"] is None:
                raise ValueError("Image alternative text must be a string.")
            self.media_count += 1
            if self.media_count > RICH_LIMITS["media_attachments"]:
                raise ValueError("Rich media attachment limit exceeded.")
        elif tag == "tg-map":
            if not {"lat", "long"}.issubset(attrs):
                raise ValueError("A map requires latitude and longitude.")
            try:
                lat, lon = float(attrs["lat"]), float(attrs["long"])
                if not math.isfinite(lat) or not math.isfinite(lon):
                    raise ValueError
            except (TypeError, ValueError):
                raise ValueError("Invalid map coordinates.") from None
            if not -90 <= lat <= 90 or not -180 <= lon <= 180:
                raise ValueError("Map coordinates are outside valid ranges.")
            if "zoom" in attrs:
                self._integer(attrs["zoom"], "map zoom", *RICH_LIMITS["map_zoom"])
        elif tag == "table":
            for flag in ("bordered", "striped", "compact"):
                if flag in attrs:
                    self._bool_attribute(attrs[flag], flag)
        elif tag in {"td", "th"}:
            for span in ("colspan", "rowspan"):
                if span in attrs:
                    self._integer(attrs[span], span, 1, 1000)
            if attrs.get("align") not in (None, "left", "center", "right"):
                raise ValueError("Invalid table cell alignment.")
            if attrs.get("valign") not in (None, "top", "middle", "bottom"):
                raise ValueError("Invalid table cell vertical alignment.")
        elif tag == "tg-reference":
            name = attrs.get("name") or ""
            if set(attrs) != {"name"} or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
                raise ValueError("Invalid rich reference.")
            if name in self.anchors or name in self.references:
                raise ValueError("Duplicate rich reference.")
            self.references.add(name)
        elif tag == "tg-button-row":
            if attrs.get("align") not in (None, "left", "center", "right"):
                raise ValueError("Invalid button row alignment.")
        elif tag == "tg-button":
            self._validate_button(attrs)

    def _validate_button(self, attrs):
        action = attrs.get("type")
        style = attrs.get("style")
        if action is None or style not in (None, "danger", "success", "primary", "link"):
            raise ValueError("Invalid rich button type or style.")
        if style == "link" and action != "callback_data":
            raise ValueError("Link style is only supported for callback buttons.")
        action_fields = {
            "url": {"url"},
            "copy_text": {"text"},
            "disabled": set(),
            "callback_data": {"data"},
        }
        allowed_actions = {"url", "copy_text", "disabled", "callback_data"}
        if action not in allowed_actions:
            raise ValueError("This rich button action is unavailable in Tard.")
        required = action_fields[action]
        common = {"type", "style"}
        if set(attrs) - common != required:
            raise ValueError("Rich button action fields do not match its type.")
        if action == "url" and not self._safe_link(attrs.get("url")):
            raise ValueError("Rich button URL is not safe.")
        if action == "copy_text" and (
            not attrs.get("text") or len(attrs["text"]) > 256
        ):
            raise ValueError("Copy button text is missing or too long.")
        if action == "callback_data":
            data = attrs.get("data") or ""
            if not 1 <= len(data.encode("utf-8")) <= RICH_LIMITS["callback_data_bytes"][1]:
                raise ValueError("Callback data must be 1-64 bytes.")
            raise ValueError("No callback action is registered for this button.")

    def _start(self, tag, attrs, self_closing=False):
        if tag not in _RICH_TAGS:
            raise ValueError(f"Unsupported rich HTML tag: {tag}")
        if tag == "tg-thinking" and not self.allow_draft_tags:
            raise ValueError("Thinking placeholders are draft-only.")
        self._validate_attributes(tag, attrs)
        if tag in _BLOCK_COUNT_TAGS or (tag == "a" and "name" in dict(attrs)):
            self.block_count += 1
            if self.block_count > RICH_LIMITS["blocks"]:
                raise ValueError("Rich block limit exceeded.")
        if tag in {"table", "tr", "td", "th"}:
            self._validate_table_structure(tag, attrs)
        if tag == "summary":
            if self.stack[-1:] != ["details"]:
                raise ValueError("A details summary must be inside details.")
            self._details_summary_counts[-1] += 1
            if self._details_summary_counts[-1] > 1:
                raise ValueError("A details block can have one summary.")
        if tag == "cite" and not any(parent in self.stack for parent in ("blockquote", "aside", "figure", "figcaption")):
            raise ValueError("A citation must belong to a quotation or figure.")
        if tag == "input" and not self.stack[-1:] == ["li"]:
            raise ValueError("A checklist input must be inside a list item.")
        if tag == "li" and not any(parent in self.stack for parent in ("ul", "ol")):
            raise ValueError("List items must be inside a list.")
        if tag in {"ul", "ol"} and self.stack[-1:] == ["table"]:
            raise ValueError("Lists cannot be table children.")
        if tag == "caption" and self.stack[-1:] != ["table"]:
            raise ValueError("A table caption must be inside a table.")
        if tag == "figcaption" and not any(parent in self.stack for parent in ("figure", "tg-collage", "tg-slideshow")):
            raise ValueError("A figure caption must belong to a media figure.")
        if self.stack[-1:] == ["tg-button-row"] and tag != "tg-button":
            raise ValueError("A rich button row can contain only buttons.")
        if self.stack[-1:] in (["ul"], ["ol"]) and tag != "li":
            raise ValueError("A list can contain only list items.")
        if self.stack[-1:] == ["details"] and tag == "details":
            raise ValueError("Details blocks cannot be directly nested.")
        if tag in {"img", "video", "audio", "tg-document", "tg-map"} and any(
            parent in self.stack for parent in {"p", "h1", "h2", "h3", "h4", "h5", "h6", "td", "th", "summary"}
        ):
            raise ValueError("Media and maps must be separate rich blocks.")
        if tag in _BLOCK_TAGS and any(parent in self.stack for parent in {"td", "th"}):
            raise ValueError("Table cells can contain only inline content.")
        if "table" in self.stack:
            parent = self.stack[-1] if self.stack else ""
            if parent == "table" and tag not in {"caption", "tr"}:
                raise ValueError("A table can contain only a caption and rows.")
            if parent == "tr" and tag not in {"td", "th"}:
                raise ValueError("A table row can contain only cells.")
        if "tg-button" in self.stack and tag not in {"tg-emoji", "tg-time"}:
            raise ValueError("Rich button text supports only plain text, custom emoji and time.")
        if tag == "tg-button":
            row_index = next((i for i in range(len(self.stack) - 1, -1, -1) if self.stack[i] == "tg-button-row"), None)
            key = ("row", row_index) if row_index is not None else ("inline", tuple(self.stack))
            self.inline_button_counts[key] = self.inline_button_counts.get(key, 0) + 1
            if self.inline_button_counts[key] > RICH_LIMITS["buttons_per_row"]:
                raise ValueError("Rich button row limit exceeded.")
            if row_index is not None:
                self._button_row_counts[-1] += 1
        if self_closing:
            if tag not in _VOID_TAGS:
                raise ValueError("Unexpected self-closing rich HTML tag.")
        elif tag not in _VOID_TAGS:
            self.stack.append(tag)
            if tag == "table":
                self.tables.append({"row_index": -1, "occupied": set()})
            if tag == "details":
                self._details_summary_counts.append(0)
            if tag == "tg-button-row":
                self._button_row_counts.append(0)
            if len(self.stack) > RICH_LIMITS["nesting_depth"]:
                raise ValueError("Rich HTML nesting limit exceeded.")

    def _validate_table_structure(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "table":
            if "table" in self.stack:
                raise ValueError("Nested tables are not supported.")
            return
        if not self.tables:
            raise ValueError("Table elements must be inside a table.")
        if tag == "tr":
            if not self.stack or self.stack[-1] != "table":
                raise ValueError("Table rows must be direct children of a table.")
            self.tables[-1]["row_index"] += 1
            return
        if tag in {"td", "th"}:
            if not self.stack or self.stack[-1] != "tr":
                raise ValueError("Table cells must be inside a row.")
            colspan = int(attrs.get("colspan") or 1)
            rowspan = int(attrs.get("rowspan") or 1)
            table = self.tables[-1]
            row = table["row_index"]
            column = 0
            while column + colspan <= RICH_LIMITS["table_columns"] and any(
                (future_row, future_column) in table["occupied"]
                for future_row in range(row, row + rowspan)
                for future_column in range(column, column + colspan)
            ):
                column += 1
            if column + colspan > RICH_LIMITS["table_columns"]:
                raise ValueError("Table column limit exceeded.")
            for future_row in range(row, row + rowspan):
                for future_column in range(column, column + colspan):
                    coordinate = (future_row, future_column)
                    if coordinate in table["occupied"]:
                        raise ValueError("Overlapping merged table cells.")
                    table["occupied"].add(coordinate)

    def handle_starttag(self, tag, attrs):
        self._start(tag, attrs)

    def handle_startendtag(self, tag, attrs):
        self._start(tag, attrs, self_closing=True)

    def handle_endtag(self, tag):
        if tag in _VOID_TAGS or not self.stack or self.stack[-1] != tag:
            raise ValueError("Mismatched rich HTML tags.")
        self.stack.pop()
        if tag == "table":
            table = self.tables.pop()
            if table["occupied"] and max(row for row, _ in table["occupied"]) > table["row_index"]:
                raise ValueError("A merged cell extends beyond the table rows.")
        if tag == "details":
            if self._details_summary_counts.pop() != 1:
                raise ValueError("A details block requires one summary.")
        if tag == "tg-button-row" and self._button_row_counts.pop() == 0:
            raise ValueError("A rich button row must contain a button.")

    def handle_data(self, data):
        self.character_count += len(data)
        if self.character_count > MAX_RICH_MESSAGE_LENGTH:
            raise ValueError("Rich message text limit exceeded.")

    def handle_entityref(self, name):
        allowed = set((
            "lt", "gt", "amp", "quot", "apos", "nbsp", "hellip", "mdash",
            "ndash", "lsquo", "rsquo", "ldquo", "rdquo",
        ))
        if name not in allowed:
            raise ValueError("Unsupported named HTML entity.")
        self.character_count += 1

    def handle_charref(self, name):
        try:
            value = int(name[1:], 16) if name.lower().startswith("x") else int(name, 10)
            if value < 0 or value > 0x10FFFF or 0xD800 <= value <= 0xDFFF:
                raise ValueError
        except ValueError:
            raise ValueError("Invalid numeric HTML entity.") from None
        self.character_count += 1

    def handle_comment(self, data):
        raise ValueError("Rich HTML comments are not supported.")

    def handle_decl(self, decl):
        raise ValueError("Rich HTML declarations are not supported.")

    def handle_pi(self, data):
        raise ValueError("Rich HTML processing instructions are not supported.")

    def validate(self, text):
        if len(text) > MAX_RICH_MARKUP_LENGTH:
            raise ValueError("Rich message markup exceeds the local safety bound.")
        self.feed(text)
        self.close()
        # HTMLParser reports trailing entities separately from handle_data.
        if self.character_count > MAX_RICH_MESSAGE_LENGTH:
            raise ValueError("Rich message text limit exceeded.")
        if self.stack:
            raise ValueError("Unclosed rich HTML tag.")
        if self.tables or self._details_summary_counts:
            raise ValueError("Unclosed rich component.")
        targets = self.anchors | self.references
        if any(target not in targets for target in self.anchor_links):
            raise ValueError("Rich message contains an unresolved anchor link.")


class _GeneratedRichGate(HTMLParser):
    """Keep model supplied media and maps only when a resolver approved them."""

    _MEDIA = {"img", "video", "audio", "tg-document"}

    def __init__(self, media_urls, map_coordinates):
        super().__init__(convert_charrefs=False)
        self.media_urls = set(media_urls)
        self.map_coordinates = set(map_coordinates)
        self.output = []
        self.media_stack = []
        self._figures = []

    def _emit(self, chunk):
        if self._figures:
            self._figures[-1]["parts"].append(chunk)
        else:
            self.output.append(chunk)

    def _mark_figure_media(self):
        for frame in self._figures:
            frame["has_media"] = True

    def _keep_media(self, tag, attrs):
        values = dict(attrs)
        src = values.get("src") or ""
        if tag == "img" and src.startswith("tg://emoji?id="):
            return True
        return src in self.media_urls

    def handle_starttag(self, tag, attrs):
        raw = self.get_starttag_text()
        if tag == "figure":
            self._figures.append({"raw": raw, "has_media": False, "parts": []})
            return
        if tag == "figcaption" and self._figures:
            self._emit(("figcaption_open", raw))
            return
        if tag in self._MEDIA:
            keep = self._keep_media(tag, attrs)
            if tag != "img":
                self.media_stack.append((tag, keep))
            if keep:
                self._mark_figure_media()
                self._emit(raw)
            elif tag == "img":
                alternative = dict(attrs).get("alt")
                if alternative:
                    self._emit(escape(alternative))
            return
        if tag == "tg-map":
            values = dict(attrs)
            try:
                key = (round(float(values["lat"]), 7), round(float(values["long"]), 7))
            except (KeyError, TypeError, ValueError):
                return
            if key in self.map_coordinates:
                self._mark_figure_media()
                self._emit(raw if raw.rstrip().endswith("/>") else raw[:-1] + "/>")
            return
        if tag in {"tg-collage", "tg-slideshow"} and not self.media_urls:
            return
        self._emit(raw)

    def handle_startendtag(self, tag, attrs):
        raw = self.get_starttag_text()
        if tag in self._MEDIA:
            if self._keep_media(tag, attrs):
                self._mark_figure_media()
                self._emit(raw)
            elif tag == "img":
                alternative = dict(attrs).get("alt")
                if alternative:
                    self._emit(escape(alternative))
            return
        if tag == "tg-map":
            values = dict(attrs)
            try:
                key = (round(float(values["lat"]), 7), round(float(values["long"]), 7))
            except (KeyError, TypeError, ValueError):
                return
            if key in self.map_coordinates:
                self._mark_figure_media()
                self._emit(raw)
            return
        self._emit(raw)

    def handle_endtag(self, tag):
        if tag == "figure" and self._figures:
            frame = self._figures.pop()
            if frame["has_media"]:
                rendered = "".join(
                    item[1] if isinstance(item, tuple) else item
                    for item in frame["parts"]
                )
                self._emit(frame["raw"] + rendered + "</figure>")
            else:
                # Drop empty figure/figcaption chrome when all media inside was removed.
                readable = "".join(
                    item for item in frame["parts"]
                    if not isinstance(item, tuple)
                )
                if readable.strip():
                    self._emit(readable)
            return
        if tag == "figcaption" and self._figures:
            self._emit(("figcaption_close", "</figcaption>"))
            return
        if tag in self._MEDIA:
            for index in range(len(self.media_stack) - 1, -1, -1):
                media_tag, keep = self.media_stack[index]
                if media_tag == tag:
                    del self.media_stack[index:]
                    if keep:
                        self._emit(f"</{tag}>")
                    break
            return
        if tag == "tg-map":
            return
        if tag in {"tg-collage", "tg-slideshow"} and not self.media_urls:
            return
        self._emit(f"</{tag}>")

    def handle_data(self, data):
        self._emit(data)

    def handle_entityref(self, name):
        self._emit(f"&{name};")

    def handle_charref(self, name):
        self._emit(f"&#{name};")

    def handle_comment(self, data):
        self._emit(f"<!--{data}-->")

    def sanitize(self, text):
        self.feed(text)
        self.close()
        while self._figures:
            frame = self._figures.pop()
            readable = "".join(
                item for item in frame["parts"]
                if not isinstance(item, tuple)
            )
            if readable.strip():
                self._emit(readable)
        return "".join(self.output)


def sanitize_generated_rich_html(
    text,
    *,
    allowed_media_urls=(),
    allowed_map_coordinates=(),
):
    parser = _GeneratedRichGate(allowed_media_urls, allowed_map_coordinates)
    return parser.sanitize(text)

class _PlainTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._link_hrefs = []
        self.code_depth = 0
        self._lists = []

    def handle_starttag(self, tag, attrs):
        if tag in {"code", "pre"}:
            self.code_depth += 1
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
        if tag == "tg-button":
            action = dict(attrs)
            self._link_hrefs.append(
                action.get("url") if action.get("type") == "url" else None
            )
        if tag == "img":
            alternative = next(
                (value for name, value in attrs if name.lower() == "alt"), None
            )
            if alternative:
                self.parts.append(alternative)
        if tag in {"td", "th"}:
            if self.parts and not self.parts[-1].endswith("\n"):
                self.parts.append(" | ")
        if tag in {"ul", "ol"}:
            start = dict(attrs).get("start") or "1"
            self._lists.append(int(start) if tag == "ol" and re.fullmatch(r"\d{1,9}", start) else None)
        if tag == "li" and self._lists:
            if self.parts and not self.parts[-1].endswith("\n"):
                self.parts.append("\n")
            number = self._lists[-1]
            self.parts.append("  " * (len(self._lists) - 1) + ("• " if number is None else f"{number}. "))
            if number is not None:
                self._lists[-1] += 1
        elif tag in _BLOCK_TAGS or tag in {"br", "summary"}:
            self.parts.append("\n")

    def handle_startendtag(self, tag, attrs):
        if tag == "img":
            alternative = next(
                (value for name, value in attrs if name.lower() == "alt"), None
            )
            if alternative:
                self.parts.append(alternative)
        if tag in _BLOCK_TAGS or tag in {"br", "summary"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"ol", "ul"} and self._lists:
            self._lists.pop()
        if tag == "a":
            href = self._link_hrefs.pop() if self._link_hrefs else None
            if href and not href.startswith("#"):
                self.parts.append(f" ({href})")
        if tag == "tg-button":
            href = self._link_hrefs.pop() if self._link_hrefs else None
            if href and not href.startswith("#"):
                self.parts.append(f" ({href})")
        if tag in {"code", "pre"}:
            self.code_depth = max(0, self.code_depth - 1)
        if tag in _BLOCK_TAGS or tag in {"br", "summary"}:
            self.parts.append("\n")

    def handle_data(self, data):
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


def _rich_validator(text, *, allow_draft_tags=False):
    validator = _RichHTMLValidator(allow_draft_tags=allow_draft_tags)
    validator.validate(text)
    return validator


def rich_text_character_count(text):
    try:
        return _rich_validator(text, allow_draft_tags=True).character_count
    except (ValueError, AssertionError):
        return len(plain_text(text))


def rich_block_count(text):
    try:
        return _rich_validator(text, allow_draft_tags=True).block_count
    except (ValueError, AssertionError):
        return 1


def rich_message_payload(html, *, skip_entity_detection=False):
    """Build the transport object without counting its JSON or HTML syntax."""
    payload = {"html": html}
    if skip_entity_detection:
        payload["skip_entity_detection"] = True
    if (not html.isascii() or "&#" in html) and is_rtl_text(plain_text(html)):
        payload["is_rtl"] = True
    return payload


_CUSTOM_EMOJI_CACHE = OrderedDict()
_CUSTOM_EMOJI_TAG = re.compile(
    r'<tg-emoji\b(?P<attrs>[^>]*)>(?P<text>[\s\S]*?)</tg-emoji\s*>', re.I
)
_CUSTOM_EMOJI_ID = re.compile(r'\bemoji-id\s*=\s*(["\'])(\d{1,24})\1', re.I)
_CUSTOM_EMOJI_IMAGE = re.compile(
    r'<img\b(?=[^>]*\bsrc\s*=\s*(["\'])tg://emoji\?id=(\d{1,24})\1)[^>]*?/?>',
    re.I,
)


async def verify_custom_emoji(html, bot):
    """Verify custom emoji IDs once on demand; degrade unknown IDs to text."""
    matches = list(_CUSTOM_EMOJI_TAG.finditer(html))
    image_matches = list(_CUSTOM_EMOJI_IMAGE.finditer(html))
    ids = set()
    for match in matches:
        identifier = _CUSTOM_EMOJI_ID.search(match.group("attrs"))
        if identifier:
            ids.add(identifier.group(2))
    ids.update(match.group(2) for match in image_matches)
    if not ids:
        return html

    missing = [identifier for identifier in sorted(ids) if identifier not in _CUSTOM_EMOJI_CACHE]
    verified = {identifier for identifier in ids if _CUSTOM_EMOJI_CACHE.get(identifier)}
    if missing:
        try:
            response = await bot.do_api_request(
                "getCustomEmojiStickers",
                {"custom_emoji_ids": missing[:200]},
            )
            returned = set()
            for sticker in response or ():
                if hasattr(sticker, "to_dict"):
                    sticker = sticker.to_dict()
                if isinstance(sticker, dict):
                    value = sticker.get("custom_emoji_id")
                    if value is not None:
                        returned.add(str(value))
            for identifier in missing[:200]:
                _CUSTOM_EMOJI_CACHE[identifier] = identifier in returned
            verified.update(returned)
        except Exception as error:
            logger.warning(
                "Custom emoji verification unavailable (reason=%s).",
                type(error).__name__,
            )
        while len(_CUSTOM_EMOJI_CACHE) > 512:
            _CUSTOM_EMOJI_CACHE.popitem(last=False)

    def replace_tag(match):
        identifier = _CUSTOM_EMOJI_ID.search(match.group("attrs"))
        if identifier and identifier.group(2) in verified:
            return match.group(0)
        return escape(plain_text(match.group("text")))

    html = _CUSTOM_EMOJI_TAG.sub(replace_tag, html)

    def replace_image(match):
        identifier = match.group(2)
        if identifier in verified:
            return match.group(0)
        alternative = re.search(r'\balt\s*=\s*(["\'])(.*?)\1', match.group(0), re.I | re.S)
        return escape(alternative.group(2)) if alternative else ""

    return _CUSTOM_EMOJI_IMAGE.sub(replace_image, html)


def is_valid_rich_html(text, *, allow_draft_tags=False):
    if not text:
        return False
    try:
        _rich_validator(text, allow_draft_tags=allow_draft_tags)
    except Exception:
        return False
    return True


async def reply_plain_answer(
    message,
    text,
    reply_to_original=True,
    *,
    native_mentions=None,
):
    if native_mentions or "<a " in text:
        text, mention_spans = _plain_text_and_mentions(text, native_mentions)
    else:
        text = plain_text(text)
        mention_spans = []
    if not text:
        text = "That reply came through empty. Can you send the question again?"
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

    delivered = []
    for index, (chunk, chunk_start, chunk_end) in enumerate(chunks):
        entities = _mention_entities(
            text,
            mention_spans,
            chunk_start,
            chunk_end,
        )
        if index == 0 and reply_to_original:
            sent = await message.reply_text(
                chunk,
                reply_parameters=ReplyParameters(
                    message_id=message.message_id,
                ),
                **({"entities": entities} if entities else {}),
            )
        else:
            sent = await message.reply_text(
                chunk,
                do_quote=False,
                **({"entities": entities} if entities else {}),
            )
        if isinstance(getattr(sent, "message_id", None), int):
            delivered.append(sent.message_id)
    return delivered


def _native_mention_anchor(user_id, name):
    return (
        f'<a href="tg://user?id={int(user_id)}">'
        f'{escape(str(name), quote=True)}</a>'
    )


def _plain_text_and_mentions(text, native_mentions):
    marked = text
    markers = []
    nonce = secrets.token_hex(8)

    def citation(match):
        url = unescape(match[1])
        if not _RichHTMLValidator._safe_http_url(url) or len(url) > 2048:
            return match[0]
        start = f"\ue000{nonce}{len(markers)}BEGIN\ue001"
        end = f"\ue000{nonce}{len(markers)}END\ue001"
        markers.append((start, end, None, url))
        return start + match[2] + end

    # Keep numeric citations clickable even when Telegram rejects rich HTML.
    marked = re.sub(r'<a href="([^"]+)">(\d{1,3})</a>', citation, marked)
    for details in (native_mentions or {}).values():
        user_id, name = details
        if not user_id:
            continue
        anchor = _native_mention_anchor(user_id, name)
        if anchor not in marked:
            continue
        start = f"\ue000{nonce}{len(markers)}BEGIN\ue001"
        end = f"\ue000{nonce}{len(markers)}END\ue001"
        marked = marked.replace(anchor, start + escape(str(name), quote=True) + end, 1)
        markers.append((start, end, int(user_id), str(name)))

    marked = plain_text(marked)
    output = []
    spans = []
    cursor = 0
    output_length = 0
    for start, end, user_id, name in sorted(markers, key=lambda item: marked.find(item[0])):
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
        offset = len(text[chunk_start:start].encode("utf-16-le")) // 2
        length = len(text[start:end].encode("utf-16-le")) // 2
        if user_id is None:
            entities.append(MessageEntity(type="text_link", offset=offset, length=length, url=name))
            continue
        first_name, _, last_name = name.partition(" ")
        if not first_name:
            first_name = "Member"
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


def _strip_dangling_anchors(chunks):
    """If internal #anchor links span split chunks, keep their label text intact."""
    cleaned = []
    for chunk in chunks:
        try:
            validator = _RichHTMLValidator()
            validator.validate(chunk)
            cleaned.append(chunk)
            continue
        except (ValueError, AssertionError) as error:
            if "unresolved anchor link" not in str(error).lower():
                return None
        targets = set(re.findall(r'<(?:a|tg-reference)\s+name="([A-Za-z0-9_-]{1,64})">', chunk))
        patched = re.sub(
            r'<a\s+href="#([A-Za-z0-9_-]{1,64})">([\s\S]*?)</a>',
            lambda m: m.group(0) if m.group(1) in targets else m.group(2),
            chunk,
        )
        if not is_valid_rich_html(patched):
            return None
        cleaned.append(patched)
    return cleaned


def _split_rich_answer(text):
    if is_valid_rich_html(text):
        return [text]

    raw_blocks = _top_level_blocks(text)
    # Keep zero-length anchor markers attached to the block they label.
    grouped_blocks = []
    pending_anchor = ""
    for block in raw_blocks:
        if re.fullmatch(r'\s*<a\s+name="[A-Za-z0-9_-]{1,64}"></a>\s*', block):
            pending_anchor += block
            continue
        grouped_blocks.append(pending_anchor + block)
        pending_anchor = ""
    if pending_anchor:
        if grouped_blocks:
            grouped_blocks[-1] += pending_anchor
        else:
            grouped_blocks.append(pending_anchor)

    chunks = []
    current = ""
    current_chars = 0
    current_blocks = 0
    cross_chunk_anchors = False
    for block in grouped_blocks:
        try:
            validated = _rich_validator(block)
        except (ValueError, AssertionError) as error:
            if "unresolved anchor link" not in str(error).lower():
                return None
            cross_chunk_anchors = True
            # Measure without cross-chunk anchor resolution; validate chunks below.
            validated = _RichHTMLValidator()
            patched = re.sub(r'<a\s+href="#[A-Za-z0-9_-]{1,64}">([\s\S]*?)</a>', r"\1", block)
            try:
                validated.validate(patched)
            except (ValueError, AssertionError):
                return None
        block_chars = validated.character_count
        block_count = validated.block_count
        if current and (
            current_chars + block_chars > MAX_RICH_MESSAGE_LENGTH
            or current_blocks + block_count > RICH_LIMITS["blocks"]
            or len(current) + len(block) > MAX_RICH_MARKUP_LENGTH
        ):
            chunks.append(current)
            current = ""
            current_chars = 0
            current_blocks = 0
        current += block
        current_chars += block_chars
        current_blocks += block_count
    if current:
        chunks.append(current)
    if not chunks:
        return None
    if cross_chunk_anchors:
        return _strip_dangling_anchors(chunks)
    return chunks


def _split_large_block(block):
    """Keep long paragraphs, blockquotes and code rich without slicing a tag or entity."""
    if len(block) <= MAX_RICH_MESSAGE_LENGTH:
        return []
    match = re.fullmatch(
        r'(<p>|<blockquote(?: expandable)?>|<pre>(?:<code(?: class="language-[\w+-]+")?>)?)'
        r'([^<]+)'
        r'(</p>|</blockquote>|(?:</code>)?</pre>)',
        block,
    )
    if not match:
        return []
    opening, body, closing = match.groups()
    body = unescape(body)
    markup_room = MAX_RICH_MARKUP_LENGTH - len(opening) - len(closing)
    chunks = []
    offset = 0
    while offset < len(body):
        window = body[offset:offset + MAX_RICH_MESSAGE_LENGTH]
        end = len(window)
        # Only shrink for actual entity expansion. A conservative fixed width
        # can pack two halves of a paragraph back into one message as two blocks.
        if len(escape(window)) > markup_room:
            low = markup_room // 6
            while low < end:
                mid = (low + end + 1) // 2
                if len(escape(window[:mid])) > markup_room:
                    end = mid - 1
                else:
                    low = mid
        if offset + end < len(body):
            end = (window.rfind("\n", end // 2, end) + 1
                   or window.rfind(" ", end // 2, end) + 1 or end)
        chunk = opening + escape(window[:end]) + closing
        if not is_valid_rich_html(chunk):
            return []
        chunks.append(chunk)
        offset += end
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
        pieces = _split_large_block(block)
        if pieces:
            recovered.extend(pieces)
            continue
        repaired = _balance_streaming_html(block)
        # Only restore a block with an identifiable opening. A stray inline
        # fragment with a mismatched closing tag has no reliable structure.
        opening = _BLOCK_TAG_PATTERN.match(repaired.lstrip())
        if (repaired != block and opening and not opening["end"]
                and opening["tag"].lower() in _BLOCK_TAGS and is_valid_rich_html(repaired)):
            recovered.append(repaired)
            continue
        readable = plain_text(block)
        if readable:
            recovered.append(f"<p>{escape(readable)}</p>")
        logger.warning(
            "Rich block degraded (reason=local_validation)."
        )
    return "".join(recovered)


def _preview_rich_message(text):
    html = sanitize_generated_rich_html(format_answer(text, streaming=True))
    if not is_valid_rich_html(html):
        html = recover_rich_blocks(html)
        if not is_valid_rich_html(html):
            return None
    return rich_message_payload(html)


def preview_boundary(text):
    matches = re.finditer(r"\s+|[,;:.!?](?=\s|$)|[。！？]", text)
    end = max((match.end() for match in matches), default=0)
    return text[:end] if len(text) - end < 32 else text


def research_preview(text):
    """Release complete thoughts only. Never expose an unfinished link or source block."""
    footer = re.search(r"(?im)^[ \t]*(?::::footer|<footer>|(?:#{1,6} +)?(?:\*\*)?(?:sources?|references?|citations?):)", text)
    if footer:
        text = text[:footer.start()]
    unfinished = re.search(r"(?i)\[[^\]\n]*(?:\]\([^\n)]*)?$|<[^>\n]*$|https?://\S*$", text)
    if unfinished:
        text = text[:unfinished.start()]
    end = max((m.end() for m in re.finditer(r'\n|[.!?][”"’)]*(?=\s|$)|[。！？]', text)), default=0)
    if not end and len(text) >= 140:
        # Release a safe long clause boundary so researched drafts visibly stream.
        clause = max((m.end() for m in re.finditer(r"[;:](?=\s)", text)), default=0)
        if clause >= 60:
            end = clause
    if not end:
        return ""
    clean = without_sources(strip_leaked_tool_calls(text[:end]))
    return "" if re.search(r"(?i)https?://|\[\d{1,3}\]|<a\s|:::footer", clean) else clean


def retry_seconds(error):
    delay = error.retry_after
    return delay.total_seconds() if hasattr(delay, "total_seconds") else float(delay)


def register_rich_draft(application, chat_id, thread_id, draft, session):
    key = (chat_id, thread_id, draft.draft_id)
    application.bot_data.setdefault("rich_drafts", {})[key] = session
    return key


def unregister_rich_draft(application, key):
    if key is None:
        return
    sessions = application.bot_data.get("rich_drafts", {})
    sessions.pop(key, None)


async def stop_message_generation(update, context):
    """Handle Bot API 10.0+ stop updates retained by PTB 22.8 as api_kwargs."""
    payload = (getattr(update, "api_kwargs", None) or {}).get(
        "stopped_message_generation"
    )
    if not isinstance(payload, dict):
        return
    chat = payload.get("chat")
    if hasattr(chat, "to_dict"):
        chat = chat.to_dict()
    chat_id = chat.get("id") if isinstance(chat, dict) else None
    draft_id = payload.get("draft_id")
    if chat_id is None or draft_id is None:
        return
    key = (chat_id, payload.get("message_thread_id"), draft_id)
    session = context.application.bot_data.get("rich_drafts", {}).get(key)
    if session is None:
        return
    session["stopped"] = True
    task = session.get("generation_task")
    if task is not None and not task.done():
        task.cancel()


class RichMessageDraft:
    THINKING_DELAY_SECONDS = 0.05
    REFRESH_SECONDS = 20.0
    UPDATE_INTERVAL_SECONDS = 0.28
    STATUS_DELAY_SECONDS = 0.28

    def __init__(self, message, bot, started_at):
        self.message = message
        self.bot = bot
        self.started_at = started_at
        self.draft_id = secrets.randbelow(2**31 - 1) + 1
        self.first_preview_sent_ms = None
        self._text = ""
        self.research = False
        self._last_preview = None
        self._status = ""
        self._status_sent = ""
        self._phase_started_at = time.perf_counter()
        self._last_status_at = 0.0
        self._revision = 0
        self._thinking_sent = False
        self._last_answer_at = 0.0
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
        self.research = False
        self._last_preview = None
        self._status = ""
        self._status_sent = ""
        self._phase_started_at = time.perf_counter()
        self._revision += 1
        self._thinking_sent = False
        self._last_answer_at = 0.0
        self.first_preview_sent_ms = None
        self._changed.set()

    async def set_status(self, status):
        status = clean_user_text(status).strip()
        if not status or status == self._status or self._text or self._finished:
            return
        # Coalesce bursts into the latest status without postponing every update.
        if not self._status or self._status_sent:
            self._phase_started_at = time.perf_counter()
        self._status = status
        self._thinking_sent = False
        self._status_sent = ""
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

    async def _send(self, rich_message, revision, answer_preview=False):
        parameters = {
            "chat_id": self.message.chat_id,
            "draft_id": self.draft_id,
            "rich_message": rich_message,
            "can_stop": True,
            "keep_on_stop": answer_preview,
        }
        if getattr(self.message, "message_thread_id", None) is not None:
            parameters["message_thread_id"] = self.message.message_thread_id
        started = time.monotonic()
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

        if not answer_preview:
            self._last_status_at = time.perf_counter()
        if revision != self._revision or (not answer_preview and self._text):
            return
        self._last_preview = rich_message
        if rich_message["html"] == "<tg-thinking>Thinking...</tg-thinking>":
            self._thinking_sent = True
            return
        if not answer_preview:
            self._status_sent = self._status
            return
        self._last_answer_at = started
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
                    # A Telegram draft expires after 30 seconds. Refresh only
                    # an idle status, never replay old text over a new answer.
                    remaining = self._last_status_at + self.REFRESH_SECONDS - time.perf_counter()
                    if remaining > 0:
                        try:
                            await asyncio.wait_for(self._changed.wait(), remaining)
                            continue
                        except asyncio.TimeoutError:
                            if self._changed.is_set():
                                continue
                delay = self.STATUS_DELAY_SECONDS if self._status else self.THINKING_DELAY_SECONDS
                remaining = max(self._phase_started_at, self._last_status_at) + delay - time.perf_counter()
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
                if self._last_answer_at:
                    interval = self.UPDATE_INTERVAL_SECONDS * (2 if len(self._text) > 2000 else 1)
                    remaining = self._last_answer_at + interval - time.monotonic()
                    if remaining > 0:
                        await asyncio.sleep(remaining)
            self._changed.clear()
            if not self._text and self._finished:
                return
            revision = self._revision
            if self.research:
                source = research_preview(self._text)
            elif self._finished:
                source = self._text
            else:
                source = preview_boundary(self._text)
                if source != self._text:
                    # Flush a paused word even when there is no next token to wake the draft.
                    try:
                        await asyncio.wait_for(self._changed.wait(), 0.06)
                        source = preview_boundary(self._text)
                    except asyncio.TimeoutError:
                        source = self._text
                    if revision != self._revision:
                        continue
            if not source:
                if self._finished:
                    return
                continue

            rich_message = _preview_rich_message(source)
            if rich_message is not None:
                verified_html = await verify_custom_emoji(
                    rich_message["html"],
                    self.bot,
                )
                if verified_html != rich_message["html"]:
                    rich_message = rich_message_payload(verified_html)
            if revision != self._revision:
                continue
            if rich_message is not None and rich_message != self._last_preview:
                await self._send(
                    rich_message,
                    self._revision,
                    answer_preview=True,
                )
            if self._finished:
                return


class QueueIndicator:
    """Show only the waiting head of a user's queue, without a permanent message."""

    def __init__(self, update, context):
        self.update = update
        self.context = context
        self.draft = None
        self._key = None
        self._task = None

    def start(self):
        message = self.update.effective_message
        chat = self.update.effective_chat
        thread = getattr(message, "message_thread_id", None)
        if chat.type == ChatType.PRIVATE and not getattr(message, "business_connection_id", None):
            self.draft = RichMessageDraft(message, self.context.bot, time.perf_counter())
            # Stop targets this waiting job only. The queue advances to its
            # next job on cancellation, without using a generation slot.
            self._key = register_rich_draft(
                self.context.application, chat.id, thread, self.draft,
                {"stopped": False, "generation_task": asyncio.current_task()},
            )
        self._task = asyncio.create_task(self._show(chat.id, thread))

    async def _show(self, chat_id, thread):
        if self.draft:
            await self.draft.run()
        # Group chats and clients that reject drafts still support typing.
        while True:
            try:
                await asyncio.wait_for(self.context.bot.send_chat_action(
                    chat_id=chat_id, action=ChatAction.TYPING, message_thread_id=thread,
                ), 3)
            except RetryAfter as error:
                await asyncio.sleep(retry_seconds(error))
                continue
            except (TelegramError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(4)

    async def close(self):
        if self._task:
            unregister_rich_draft(self.context.application, self._key)
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None


def format_search_progress(event):
    if event.state == "captions":
        return "Reading video captions"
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
    if event.state == "researching":
        return "Searching across sources"
    if event.state == "discovery":
        sites = "site" if event.result_count == 1 else "sites"
        source_label = getattr(event, "source_label", "") or ""
        wave = getattr(event, "wave", 0) or 0
        if source_label or wave:
            prefix = f"Expanding {event.completed} of {event.total} angles" if wave == 2 else f"Searching {event.completed} of {event.total} sources"
            head = f"{prefix} · {source_label}" if source_label else prefix
            tail = f"Found leads on {event.result_count} {sites}"
            if event.domains:
                tail += " (" + ", ".join(event.domains) + ")"
            return f"{head}\n{tail}"
        return (f"Finished {event.completed} of {event.total} searches\n"
                f"Found leads on {event.result_count} {sites}")
    if event.state == "reading":
        pages = "page" if event.total == 1 else "pages"
        readable = "page" if event.result_count == 1 else "pages"
        return (f"Checked {event.completed} of {event.total} {pages}\n"
                f"{event.result_count} readable {readable} so far")
    if event.state == "expanding":
        label = event.query_label
        return "Exploring related queries" + (f"\n{label}" if label else "")
    if event.state == "following":
        text = f"Following {event.result_count} linked page"
        if event.result_count != 1:
            text += "s"
        if event.domains:
            text += "\n" + ", ".join(event.domains)
        return text
    if event.state == "crawling":
        text = f"Reading {event.result_count} page"
        if event.result_count != 1:
            text += "s"
        if event.domains:
            text += "\n" + ", ".join(event.domains)
        return text
    if event.state == "fallback":
        return "Checking additional sources"
    if event.state == "retrying":
        return "Trying a broader query"
    return ""


_SLOT_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "these", "those",
    "have", "has", "had", "was", "were", "are", "not", "but", "you", "your",
    "about", "into", "over", "after", "under", "more", "some", "any", "what",
    "when", "where", "which", "who", "how", "why", "can", "could", "would",
    "should", "will", "just", "like", "also", "very", "here", "there", "its",
    "their", "them", "they", "our", "out", "new", "one", "two", "all", "been",
    "being", "said", "says", "now", "only", "most", "both", "such", "other",
})


_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_HEADING_TAG_RE = re.compile(r"^<h[1-6]\b", re.I)
_NESTED_LIST_RE = re.compile(r"<(?:ul|ol)\b")
_LI_RE = re.compile(r"<li>.*?</li>", re.S)
_SLOT_FROM_PREFIX_RE = re.compile(r"^from\s+", re.I)
_SLOT_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_ALNUM_TAG_RE = re.compile(r"[a-z]\d|\d[a-z]")


def _strip_html_text(fragment):
    return unescape(_HTML_TAG_STRIP_RE.sub(" ", fragment))


def _slot_tokens(value):
    cleaned = _SLOT_FROM_PREFIX_RE.sub("", (value or "").strip())
    return [w for w in _SLOT_TOKEN_RE.findall(cleaned.casefold())
            if w not in _SLOT_STOPWORDS and not w.isdigit() and (len(w) >= 3 or _ALNUM_TAG_RE.search(w))]


def _slot_bigrams(tokens):
    return set(zip(tokens, tokens[1:])) if len(tokens) >= 2 else set()


def _slot_score(photo_tokens, photo_bigrams, slot_entry, idf):
    primary, heading, bigrams, _ = slot_entry
    shared_primary = photo_tokens & primary
    shared_heading = (photo_tokens & heading) - shared_primary
    score = sum(idf.get(tok, 1.0) for tok in shared_primary)
    score += sum(idf.get(tok, 1.0) * 0.5 for tok in shared_heading)
    score += len(photo_bigrams & bigrams) * 1.5
    return score


def _figure_caption_html(photo):
    caption = (photo.caption or "").strip()
    publisher = (photo.publisher or "").strip()
    if not caption and not publisher:
        return ""
    parts = []
    if caption:
        parts.append(escape(caption))
    if publisher:
        parts.append(f"<cite>{escape(publisher)}</cite>")
    return f"<figcaption>{' '.join(parts)}</figcaption>"


def _illustrate_reply(parameters, text, photos):
    """Place trusted uploads beside a matching story, outside lists and paragraphs."""
    blocks = _top_level_blocks(text) if text else [""]
    if not blocks:
        return

    slots = {}
    current_heading = []
    for i, block in enumerate(blocks):
        if _HEADING_TAG_RE.match(block):
            current_heading = _slot_tokens(_strip_html_text(block))
            continue
        if block.startswith("<ul>") and not _NESTED_LIST_RE.search(block, 4):
            for item in _LI_RE.finditer(block):
                toks = _slot_tokens(_strip_html_text(item.group()))
                slots[i, item.end()] = (set(toks), set(current_heading), _slot_bigrams(toks), False)
        elif block.startswith(("<p>", "<ul>", "<ol>", "<table>", "<blockquote>")):
            readable = _strip_html_text(block).strip()
            toks = _slot_tokens(readable)
            is_lead_in = (
                block.startswith("<p>")
                and readable.endswith(":")
                and len(readable) <= 140
                and i + 1 < len(blocks)
            )
            slots[i, len(block)] = (set(toks), set(current_heading), _slot_bigrams(toks), is_lead_in)
    if not slots:
        slots[len(blocks) - 1, len(blocks[-1])] = (set(), set(), set(), False)

    # Weight rare/distinctive tokens higher than words repeated across every slot.
    doc_freq = {}
    num_slots = len(slots)
    for primary, heading, _, _ in slots.values():
        for tok in primary | heading:
            doc_freq[tok] = doc_freq.get(tok, 0) + 1
    idf = {tok: 1.0 + math.log((num_slots + 1.0) / (freq + 1.0)) for tok, freq in doc_freq.items()}

    ordered_slots = list(slots)
    non_lead_slots = [s for s in ordered_slots if not slots[s][3]]
    fallback_slots = non_lead_slots or ordered_slots

    placements = {}
    media = []
    files = {}
    for index, photo in enumerate(photos[:4]):
        key = f"article{index}"
        caption_toks = _slot_tokens(photo.caption)
        title_toks = _slot_tokens(photo.title)
        photo_tokens = set(caption_toks) | set(title_toks)
        photo_bigrams = _slot_bigrams(caption_toks) | _slot_bigrams(title_toks)

        scores = {
            slot: _slot_score(photo_tokens, photo_bigrams, slots[slot], idf)
            for slot in ordered_slots
        }
        if max(scores.values(), default=0.0) > 0.0:
            target = max(
                ordered_slots,
                key=lambda slot: (
                    scores[slot],
                    not slots[slot][3],
                    slot not in placements,
                ),
            )
        else:
            # Avoid splitting a short colon lead-in from its list/table when there is no match.
            unused = [s for s in fallback_slots if s not in placements]
            target = unused[-1] if (unused and len(photos) == 1) else (unused[0] if unused else fallback_slots[-1])

        placements.setdefault(target, []).append(
            f'<figure><img src="tg://photo?id={key}"/>'
            f'{_figure_caption_html(photo)}</figure>')
        media.append({"id": key, "media": {"type": "photo", "media": f"attach://{key}"}})
        files[key] = InputFile(photo.data, filename=f"{key}.{photo.extension}")
    for (i, pos), figures in sorted(placements.items(), reverse=True):
        block = blocks[i]
        insert = "".join(figures)
        if block[pos:].strip() == "</ul>":
            blocks[i] += insert
        else:
            if pos < len(block):
                insert = "</ul>" + insert + "<ul>"
            blocks[i] = block[:pos] + insert + block[pos:]
    illustrated = "".join(blocks)
    try:
        _RichHTMLValidator(photo_ids=files).validate(illustrated)
    except (ValueError, AssertionError):
        return
    parameters["rich_message"] = {**rich_message_payload(illustrated), "media": media}
    parameters.update(files)


def _assign_photos_to_chunks(chunks, photos):
    """Route each photo to the best-matching chunk when a reply splits into several messages."""
    if not photos or len(chunks) <= 1:
        return {0: tuple(photos)} if photos else {}
    chunk_entries = []
    doc_freq = {}
    for chunk in chunks:
        toks = _slot_tokens(_strip_html_text(chunk))
        tset = set(toks)
        chunk_entries.append((tset, set(), _slot_bigrams(toks), False))
        for tok in tset:
            doc_freq[tok] = doc_freq.get(tok, 0) + 1
    num_chunks = len(chunks)
    idf = {tok: 1.0 + math.log((num_chunks + 1.0) / (freq + 1.0)) for tok, freq in doc_freq.items()}
    assigned = {}
    for photo in photos[:4]:
        caption_toks = _slot_tokens(photo.caption)
        title_toks = _slot_tokens(photo.title)
        ptoks = set(caption_toks) | set(title_toks)
        pbigrams = _slot_bigrams(caption_toks) | _slot_bigrams(title_toks)
        best_idx = max(
            range(num_chunks),
            key=lambda idx: (_slot_score(ptoks, pbigrams, chunk_entries[idx], idf), idx == 0),
        )
        assigned.setdefault(best_idx, []).append(photo)
    return {idx: tuple(items) for idx, items in assigned.items()}


def _reply_parameters(message, reply_to_original):
    parameters = {"chat_id": message.chat_id}
    if reply_to_original:
        parameters["reply_parameters"] = {"message_id": message.message_id}
    if message.message_thread_id is not None:
        parameters["message_thread_id"] = message.message_thread_id
    if message.business_connection_id is not None:
        parameters["business_connection_id"] = message.business_connection_id
    return parameters


async def reply_photos(message, bot, photos):
    """Deliver a photo-only follow-up without a second answer generation step."""
    parameters = _reply_parameters(message, True)
    _illustrate_reply(parameters, "", photos)
    if "rich_message" in parameters:
        try:
            await bot.do_api_request("sendRichMessage", parameters)
            return
        except BadRequest:
            # Only a definitive rejection permits another upload. A timeout is ambiguous.
            logger.warning("Telegram rejected rich photos. Trying native photo delivery.")
    def caption(photo):
        text = "\n".join(filter(None, (photo.caption, photo.publisher)))
        return text if len(text) <= 1024 else text[:1021].rstrip() + "..."

    if len(photos) == 1:
        photo = photos[0]
        await message.reply_photo(photo=photo.data, filename=f"article0.{photo.extension}",
                                  caption=caption(photo), do_quote=True,
                                  write_timeout=30, read_timeout=20)
    else:
        # Let PTB allocate a distinct multipart attachment name for each album item.
        uploads = [InputMediaPhoto(media=photo.data, filename=f"article{i}.{photo.extension}",
                                   caption=caption(photo)) for i, photo in enumerate(photos[:4])]
        await message.reply_media_group(media=uploads, do_quote=True, write_timeout=30, read_timeout=20)


async def reply_answer(
    message,
    text,
    bot,
    reply_to_original=True,
    native_mentions=None,
    photos=(),
):
    if not is_valid_rich_html(text):
        logger.warning(
            "Rich fallback (reason=local_validation); sending plain text."
        )
        return await reply_plain_answer(
            message,
            text,
            reply_to_original,
            native_mentions=native_mentions,
        )

    parameters = _reply_parameters(message, reply_to_original)
    parameters["rich_message"] = rich_message_payload(text)
    if photos:
        _illustrate_reply(parameters, text, photos)

    try:
        sent = await bot.do_api_request("sendRichMessage", parameters)
        mid = sent.get("message_id") if isinstance(sent, dict) else getattr(sent, "message_id", None)
        return [mid] if isinstance(mid, int) else []
    except BadRequest:
        if "media" in parameters["rich_message"]:
            # A rejected upload has not delivered anything. A timeout is ambiguous.
            retry = photos[:1] if len(photos) > 1 else ()
            return await reply_answer(message, text, bot, reply_to_original, native_mentions, retry)
        logger.warning("Rich fallback (reason=telegram_rejected). Sending plain text.")
        return await reply_plain_answer(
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
    photos=(),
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
    answer = sanitize_generated_rich_html(answer)
    answer = await verify_custom_emoji(answer, bot)
    if is_valid_rich_html(answer):
        chunks = [answer]
    else:
        answer = recover_rich_blocks(answer)
        chunks = _split_rich_answer(answer)
    if chunks is None:
        logger.warning(
            "Rich fallback (reason=single_block_limit); sending plain text."
        )
        return await reply_plain_answer(
            message,
            answer,
            reply_to_original,
            native_mentions=native_mentions,
        )
    if len(chunks) > 1:
        logger.info("Rich answer split into %s Telegram messages.", len(chunks))
    chunk_photos = _assign_photos_to_chunks(chunks, photos)
    delivered = []
    for index, chunk in enumerate(chunks):
        assigned = chunk_photos.get(index)
        ids = await reply_answer(
            message,
            chunk,
            bot,
            reply_to_original=reply_to_original and index == 0,
            native_mentions=native_mentions,
            **({"photos": assigned} if assigned else {}),
        )
        delivered.extend(ids)
    return delivered
