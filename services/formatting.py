import re
from html import escape, unescape
from html.parser import HTMLParser
from urllib.parse import urlsplit


_INLINE_PATTERN = re.compile(
    r"(?P<code>`+)(?P<code_text>.+?)(?P=code)"
    r"|(?P<html_italic></?(?:i|em)(?:\s+[^<>]*?)?/?>)"
    r"|(?P<html_tag></?(?:a|aside|b|blockquote|br|caption|cite|code|"
    r"del|details|footer|h[1-6]|hr|ins|li|mark|ol|p|pre|s|strong|sub|"
    r"summary|sup|table|td|th|tr|tg-math(?:-block)?|tg-spoiler|tg-time|"
    r"u|ul)(?:\s+[^<>]*?)?/?>)"
    r"|(?P<bold>\*\*(?P<bold_text>.+?)\*\*|__(?P<bold_under>.+?)__)"
    r"|(?P<strike>~~(?P<strike_text>.+?)~~)"
    r"|(?P<spoiler>\|\|(?P<spoiler_text>.+?)\|\|)"
    r"|(?P<mark>==(?P<mark_text>.+?)==)"
    r"|(?P<image>!\[(?P<image_text>[^\]]*)\]\((?P<image_url>[^)\s]+)\))"
    r"|(?P<link>\[(?P<link_text>[^\]]+)\]\((?P<link_url>[^)\s]+)\))"
    r"|(?P<math>\$(?P<math_text>[^$\n]*[=^_{}\\][^$\n]*)\$)"
    r"|(?P<plain_emphasis>"
    r"(?<!\*)\*(?P<plain_star>[^*\n]+?)\*(?!\*)"
    r"|(?<!_)_(?P<plain_under>[^_\n]+?)_(?!_))"
, re.IGNORECASE
)
_HTML_BLOCK_PATTERN = re.compile(
    r"</?(?:aside|blockquote|caption|details|footer|h[1-6]|hr|li|ol|p|pre|"
    r"table|td|th|tr|ul)(?:\s+[^<>]*?)?/?>",
    re.IGNORECASE,
)
_HEADING_PATTERN = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})([A-Za-z0-9_+-]*)\s*$")
_LIST_PATTERN = re.compile(r"^\s*([-+*]|\d+[.)])\s+(.+?)\s*$")
_RULE_PATTERN = re.compile(r"^ {0,3}(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$")
_TABLE_RULE_CELL = re.compile(r"^:?-{3,}:?$")
_UNFINISHED_LINK_PATTERN = re.compile(r"!?\[[^\]]*(?:\]\([^)]*)?$")
_CUSTOM_EMOJI_PATTERN = re.compile(
    r"<tg-emoji(?:\s[^<>]*?)?>.*?</tg-emoji>"
    r"|<tg-emoji(?:\s[^<>]*?)?/?>",
    re.IGNORECASE | re.DOTALL,
)
_EMOJI_PATTERN = re.compile(
    "["
    "\U0001F000-\U0001FAFF"
    "\u2600-\u27BF"
    "\ufe0f"
    "\u20e3"
    "]"
)
_PROTECTED_PLACEHOLDER = "\ue000"
_SOURCE_SECTION_PATTERN = re.compile(
    r"(?im)^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*|__)?"
    r"[ \t]*sources[ \t]*(?:\*\*|__)?[ \t]*:?[ \t]*"
    r"(?:\*\*|__)?[ \t]*$"
)
_CODE_TEXT_PATTERN = re.compile(
    r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$"
    r"|(?<!`)(?P<marker>`+)[^`\n]+?(?P=marker)(?!`)"
)


def _escape_text(text):
    return escape(unescape(text))


def _escape_prose(text):
    return escape(clean_user_text(unescape(text)))


def _protect_code(text):
    protected = []

    def replace(match):
        placeholder = (
            f"{_PROTECTED_PLACEHOLDER}{len(protected)}"
            f"{_PROTECTED_PLACEHOLDER}"
        )
        protected.append(match.group(0))
        return placeholder

    text = _CODE_TEXT_PATTERN.sub(replace, text)

    def restore(value):
        for index, original in enumerate(protected):
            value = value.replace(
                f"{_PROTECTED_PLACEHOLDER}{index}{_PROTECTED_PLACEHOLDER}",
                original,
            )
        return value

    return text, restore


def _strip_model_sources(text):
    text, restore = _protect_code(text)
    match = _SOURCE_SECTION_PATTERN.search(text)
    if match is not None:
        text = text[:match.start()].rstrip()
    return restore(text)


def _strip_model_links(text):
    text, restore = _protect_code(text)
    text = re.sub(
        r"<a\b[^>]*>(.*?)</a>",
        r"\1",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"\[(\d+)\]\s*\(\s*[^)\r\n]+\)",
        r"[\1]",
        text,
    )
    text = re.sub(
        r"\[([^\]]+)\]\(\s*<?(?:https?://|mailto:|tel:|tg://)"
        r"[^)\s>]+>?\s*\)",
        r"\1",
        text,
    )
    text = re.sub(
        r"(?:https?://|mailto:|tel:|tg://)[^\s<>)]+",
        "",
        text,
    )
    return restore(text)


def _safe_link(url):
    if url.startswith(("https://", "http://")):
        parsed = urlsplit(url)
        return bool(parsed.netloc)
    if url.startswith(("mailto:", "tel:")):
        return bool(url.split(":", 1)[1])
    return bool(re.fullmatch(r"tg://user\?id=\d+", url))


def _canonical_url(url):
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return (
        f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        f"{parsed.path.rstrip('/')}"
        + (f"?{parsed.query}" if parsed.query else "")
    )


def _protect_style_text(text):
    protected = []

    def replace(match):
        placeholder = f"{_PROTECTED_PLACEHOLDER}{len(protected)}{_PROTECTED_PLACEHOLDER}"
        protected.append(match.group(0))
        return placeholder

    patterns = (
        r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$",
        r"(?<!`)(?P<marker>`+)[^`\n]+?(?P=marker)(?!`)",
        r"\]\((?:https?://|mailto:|tel:|tg://)[^) \t]+\)",
        r"https?://[^\s<>)]+",
        r"<[^<>]+>",
    )
    for pattern in patterns:
        text = re.sub(pattern, replace, text)

    def restore(value):
        for index, original in enumerate(protected):
            value = value.replace(
                f"{_PROTECTED_PLACEHOLDER}{index}{_PROTECTED_PLACEHOLDER}",
                original,
            )
        return value

    return text, restore


def clean_user_text(text):
    if not isinstance(text, str):
        return text
    text = _CUSTOM_EMOJI_PATTERN.sub("", text)
    text = re.sub(
        r"</?(?:i|em)(?:\s+[^<>]*?)?/?>",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text, restore = _protect_style_text(text)
    text = _EMOJI_PATTERN.sub("", text)
    text = re.sub(r"\s+[–—](?=\s|$)", ",", text)
    text = re.sub(r"\s+[–—]\s+", ", ", text)
    text = re.sub(r"(?<=\w)[–—](?=\w)", ", ", text)
    text = re.sub(r"\s+-\s+", ", ", text)
    text = re.sub(r"(?<=\w)-(?=\s|$)", ",", text)
    text = re.sub(r"\s+-(?=\w)", ", ", text)
    text = re.sub(
        r"(?<!\*)\*([^*\n]+?)\*(?!\*)",
        r"\1",
        text,
    )
    text = re.sub(
        r"(?<![\w_])_([^_\n]+?)_(?![\w_])",
        r"\1",
        text,
    )
    return restore(text)


def _inline(text):
    output = []
    position = 0
    for match in _INLINE_PATTERN.finditer(text):
        output.append(_escape_prose(text[position:match.start()]))
        groups = match.groupdict()

        if groups["code"] is not None:
            output.append(
                f"<code>{_escape_text(groups['code_text'])}</code>"
            )
        elif groups["html_italic"] is not None:
            output.append("")
        elif groups["html_tag"] is not None:
            output.append(groups["html_tag"])
        elif groups["bold"] is not None:
            content = groups["bold_text"] or groups["bold_under"]
            output.append(f"<b>{_inline(content)}</b>")
        elif groups["strike"] is not None:
            output.append(f"<s>{_inline(groups['strike_text'])}</s>")
        elif groups["spoiler"] is not None:
            output.append(
                f"<tg-spoiler>{_inline(groups['spoiler_text'])}</tg-spoiler>"
            )
        elif groups["mark"] is not None:
            output.append(f"<mark>{_inline(groups['mark_text'])}</mark>")
        elif groups["image"] is not None:
            output.append(_escape_text(groups["image_text"]))
        elif groups["link"] is not None:
            label = _inline(groups["link_text"])
            url = groups["link_url"]
            if _safe_link(url):
                output.append(
                    f'<a href="{escape(url, quote=True)}">{label}</a>'
                )
            else:
                output.append(f"{label} ({_escape_text(url)})")
        elif groups["math"] is not None:
            output.append(
                f"<tg-math>{_escape_text(groups['math_text'])}</tg-math>"
            )
        else:
            content = groups["plain_star"] or groups["plain_under"]
            output.append(_escape_prose(content))

        position = match.end()

    output.append(_escape_prose(text[position:]))
    return "".join(output)


def _table_cells(line):
    cells = line.strip().strip("|").split("|")
    return [cell.strip() for cell in cells]


def _is_table(lines, index):
    if index + 1 >= len(lines) or "|" not in lines[index]:
        return False
    headers = _table_cells(lines[index])
    separators = _table_cells(lines[index + 1])
    return (
        0 < len(headers) <= 20
        and len(separators) == len(headers)
        and all(_TABLE_RULE_CELL.fullmatch(cell) for cell in separators)
    )


def _is_block_start(lines, index):
    line = lines[index]
    return bool(
        _HEADING_PATTERN.match(line)
        or _FENCE_PATTERN.match(line)
        or _LIST_PATTERN.match(line)
        or line.startswith(">")
        or _RULE_PATTERN.match(line)
        or line.strip() == "$$"
        or _is_table(lines, index)
    )


def _render_table(lines, index, streaming=False):
    headers = _table_cells(lines[index])
    rows = []
    raw_rows = [lines[index], lines[index + 1]]
    valid_rows = True
    index += 2
    while index < len(lines) and "|" in lines[index] and lines[index].strip():
        cells = _table_cells(lines[index])
        if len(cells) == len(headers):
            rows.append(cells)
        elif streaming and index == len(lines) - 1:
            index += 1
            break
        else:
            valid_rows = False
        raw_rows.append(lines[index])
        index += 1

    if not valid_rows:
        readable = []
        for row in raw_rows:
            if row == raw_rows[1]:
                continue
            cells = _table_cells(row)
            readable.append(
                " | ".join(
                    _inline(cell)
                    for cell in cells
                )
            )
        return (
            "<ul>"
            + "".join(f"<li>{item}</li>" for item in readable)
            + "</ul>",
            index,
        )

    output = ["<table><tr>"]
    output.extend(f"<th>{_inline(cell)}</th>" for cell in headers)
    output.append("</tr>")
    for row in rows:
        output.append("<tr>")
        output.extend(f"<td>{_inline(cell)}</td>" for cell in row)
        output.append("</tr>")
    output.append("</table>")
    return "".join(output), index


def _render_list(lines, index):
    first = _LIST_PATTERN.match(lines[index])
    ordered = first.group(1)[0].isdigit()
    tag = "ol" if ordered else "ul"
    items = []
    while index < len(lines):
        match = _LIST_PATTERN.match(lines[index])
        if not match or match.group(1)[0].isdigit() != ordered:
            break
        items.append(f"<li>{_inline(match.group(2))}</li>")
        index += 1
    return f"<{tag}>{''.join(items)}</{tag}>", index


def _render_markdown(text, streaming=False):
    lines = text.splitlines()
    blocks = []
    index = 0

    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue

        fence = _FENCE_PATTERN.match(line)
        if fence:
            marker, language = fence.groups()
            index += 1
            code_lines = []
            while index < len(lines) and not re.match(
                rf"^ {{0,3}}{re.escape(marker[0])}{{{len(marker)},}}\s*$",
                lines[index],
            ):
                code_lines.append(lines[index])
                index += 1
            if index < len(lines):
                index += 1
            code = _escape_text("\n".join(code_lines))
            if re.fullmatch(r"[A-Za-z0-9_+-]{1,32}", language):
                blocks.append(
                    f'<pre><code class="language-{language}">{code}</code></pre>'
                )
            else:
                blocks.append(f"<pre><code>{code}</code></pre>")
            continue

        if line.strip() == "$$":
            index += 1
            formula_lines = []
            while index < len(lines) and lines[index].strip() != "$$":
                formula_lines.append(lines[index])
                index += 1
            if index < len(lines):
                index += 1
            blocks.append(
                f"<tg-math-block>{_escape_text(chr(10).join(formula_lines))}"
                "</tg-math-block>"
            )
            continue

        heading = _HEADING_PATTERN.match(line)
        if heading:
            level = len(heading.group(1))
            blocks.append(f"<h{level}>{_inline(heading.group(2))}</h{level}>")
            index += 1
            continue

        if _RULE_PATTERN.match(line):
            blocks.append("<hr/>")
            index += 1
            continue

        if line.startswith(">"):
            quote_lines = []
            while index < len(lines) and lines[index].startswith(">"):
                quote_lines.append(
                    lines[index].lstrip()[1:].lstrip()
                )
                index += 1
            blocks.append(
                f"<blockquote>{'<br/>'.join(_inline(item) for item in quote_lines)}"
                "</blockquote>"
            )
            continue

        if _is_table(lines, index):
            table, index = _render_table(lines, index, streaming)
            if table:
                blocks.append(table)
            continue

        if _LIST_PATTERN.match(line):
            list_block, index = _render_list(lines, index)
            blocks.append(list_block)
            continue

        paragraph = [line]
        index += 1
        while (
            index < len(lines)
            and lines[index].strip()
            and not _is_block_start(lines, index)
        ):
            paragraph.append(lines[index])
            index += 1
        rendered_paragraph = "<br/>".join(_inline(item) for item in paragraph)
        if _HTML_BLOCK_PATTERN.search(rendered_paragraph):
            blocks.append(rendered_paragraph)
        else:
            blocks.append(f"<p>{rendered_paragraph}</p>")

    return "".join(blocks)


def _mask_code_for_links(text):
    masked = list(text)
    fenced = None
    offset = 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        fence_match = _FENCE_PATTERN.match(body)
        if fenced is not None:
            for index in range(offset, offset + len(line)):
                if masked[index] not in "\r\n":
                    masked[index] = " "
            if fence_match and re.fullmatch(
                rf" {{0,3}}{re.escape(fenced[0])}{{{fenced[1]},}}\s*",
                body,
            ):
                fenced = None
            offset += len(line)
            continue
        if fence_match:
            fenced = fence_match.group(1)[0], len(fence_match.group(1))
            for index in range(offset, offset + len(line)):
                if masked[index] not in "\r\n":
                    masked[index] = " "
            offset += len(line)
            continue

        index = 0
        while index < len(body):
            if body[index] == "\\":
                end = min(index + 2, len(body))
                for position in range(offset + index, offset + end):
                    masked[position] = " "
                index = end
                continue
            if body[index] != "`":
                index += 1
                continue

            end = index
            while end < len(body) and body[end] == "`":
                end += 1
            marker = body[index:end]
            close = body.find(marker, end)
            close_end = close + len(marker) if close >= 0 else len(body)
            for position in range(offset + index, offset + close_end):
                masked[position] = " "
            index = close_end
        offset += len(line)
    return "".join(masked)


def _streaming_source(text):
    link = _UNFINISHED_LINK_PATTERN.search(_mask_code_for_links(text))
    if link:
        text = text[:link.start()]

    output = []
    open_markers = []
    inline_code = None
    fence = None
    lines = text.splitlines(keepends=True)

    def close_markers():
        nonlocal inline_code
        rendered = "".join(output)
        if inline_code is not None:
            if rendered.endswith(inline_code):
                rendered = rendered[:-len(inline_code)]
            else:
                rendered += inline_code
            inline_code = None
        for marker in reversed(open_markers):
            if rendered.endswith(marker):
                rendered = rendered[:-len(marker)]
            else:
                rendered += marker
        output.clear()
        if rendered:
            output.append(rendered)
        open_markers.clear()

    for line in lines:
        body = line.rstrip("\r\n")
        newline = line[len(body):]
        fence_match = _FENCE_PATTERN.match(body)
        if fence is not None:
            output.append(line)
            if fence_match and re.fullmatch(
                rf" {{0,3}}{re.escape(fence[0])}{{{fence[1]},}}\s*",
                body,
            ):
                fence = None
            continue
        if fence_match:
            close_markers()
            output.append(line)
            fence = fence_match.group(1)[0], len(fence_match.group(1))
            continue

        if not body.strip():
            close_markers()
            inline_code = None
            output.append(line)
            continue

        index = 0
        while index < len(body):
            if body[index] == "\\":
                output.append(body[index:index + 2])
                index += 2
                continue
            if inline_code is not None:
                if body[index] == "`":
                    end = index
                    while end < len(body) and body[end] == "`":
                        end += 1
                    marker = body[index:end]
                    output.append(marker)
                    if marker == inline_code:
                        inline_code = None
                    index = end
                else:
                    output.append(body[index])
                    index += 1
                continue
            if body[index] == "`":
                end = index
                while end < len(body) and body[end] == "`":
                    end += 1
                inline_code = body[index:end]
                output.append(inline_code)
                index = end
                continue

            marker = next(
                (
                    candidate
                    for candidate in (
                        "**",
                        "__",
                        "~~",
                        "||",
                        "==",
                        "*",
                        "_",
                    )
                    if body.startswith(candidate, index)
                ),
                None,
            )
            if marker is None:
                output.append(body[index])
                index += 1
                continue
            if marker == "_" and marker not in open_markers:
                previous = body[index - 1] if index else ""
                following = (
                    body[index + 1]
                    if index + 1 < len(body)
                    else ""
                )
                if (
                    previous.isalnum()
                    or following.isspace()
                    or not following
                ):
                    output.append(body[index])
                    index += 1
                    continue
            if open_markers and open_markers[-1] == marker:
                open_markers.pop()
            elif marker in open_markers:
                del open_markers[open_markers.index(marker):]
            else:
                open_markers.append(marker)
            output.append(marker)
            index += len(marker)

        if inline_code is not None and newline:
            output.append(inline_code)
            inline_code = None
        output.append(newline)

    close_markers()
    return "".join(output)


def format_answer(text, streaming=False, sources=None):
    if sources is not None:
        text = _strip_model_links(_strip_model_sources(text))
    if streaming:
        text = _streaming_source(text)
    rendered = _render_markdown(text, streaming=streaming)
    if sources is not None:
        return resolve_citations_in_rich_html(rendered, sources)
    return rendered


class _CitationHTMLParser(HTMLParser):
    def __init__(self, sources):
        super().__init__(convert_charrefs=True)
        self.sources = sources
        self.parts = []
        self.code_depth = 0
        self.link_depth = 0
        self.cited_urls = set()

    def handle_starttag(self, tag, _attrs):
        self.parts.append(self.get_starttag_text())
        if tag in {"code", "pre"}:
            self.code_depth += 1
        if tag == "a":
            self.link_depth += 1

    def handle_startendtag(self, _tag, _attrs):
        self.parts.append(self.get_starttag_text())

    def handle_endtag(self, tag):
        if tag in {"code", "pre"}:
            self.code_depth = max(0, self.code_depth - 1)
        if tag == "a":
            self.link_depth = max(0, self.link_depth - 1)
        self.parts.append(f"</{tag}>")

    def handle_data(self, data):
        if self.code_depth or self.link_depth:
            self.parts.append(escape(data))
            return
        position = 0
        pattern = re.compile(
            r"\[(\d+)\]|https?://[^\s<>)]+"
        )
        for match in pattern.finditer(data):
            self.parts.append(escape(data[position:match.start()]))
            value = match.group(0)
            if value.startswith(("http://", "https://")):
                position = match.end()
                continue
            source_id = match.group(1)
            source = self.sources.get(source_id)
            if source is None:
                self.parts.append("[source unavailable]")
                position = match.end()
                continue
            canonical_url = _canonical_url(source["url"])
            if canonical_url is None:
                self.parts.append("[source unavailable]")
                position = match.end()
                continue
            if canonical_url in self.cited_urls:
                self.parts.append(escape(value))
            else:
                self.cited_urls.add(canonical_url)
                self.parts.append(
                    f'<a href="{escape(source["url"], quote=True)}">'
                    f"{escape(value)}</a>"
                )
            position = match.end()
        self.parts.append(escape(data[position:]))


def resolve_citations_in_rich_html(html, sources):
    parser = _CitationHTMLParser(sources)
    parser.feed(html)
    parser.close()
    return "".join(parser.parts)
