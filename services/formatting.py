import re
from html import escape, unescape
from urllib.parse import parse_qs, urlsplit

from services.rich import RICH_HTML_TAGS


_RICH_TAG_PATTERN = "|".join(
    re.escape(tag) for tag in sorted(RICH_HTML_TAGS, key=len, reverse=True)
    if tag != "tg-thinking"
)
_RAW_RICH_TAG = re.compile(
    rf"</?(?P<tag>{_RICH_TAG_PATTERN})(?:\s+[^<>]*?)?/?>",
    re.IGNORECASE,
)
_RAW_VOID_TAGS = {"br", "hr", "img", "input", "tg-map"}
_HTML_BLOCK_TAGS = (
    "aside", "blockquote", "caption", "details", "figure", "figcaption",
    "footer", "h[1-6]", "hr", "li", "ol", "p", "pre", "table", "td",
    "th", "tr", "ul", "video", "audio", "img", "tg-document", "tg-map",
    "tg-collage", "tg-slideshow", "tg-button-row", "tg-math-block",
)


_INLINE_PATTERN = re.compile(
    r"(?P<code>`+)(?P<code_text>.+?)(?P=code)"
    r"|\\(?P<escaped>[*_$~^`|\\])"
    r"|(?P<html_italic></?(?:i|em)(?:\s+[^<>]*?)?/?>)"
    rf"|(?P<html_tag></?(?:{_RICH_TAG_PATTERN})(?:\s+[^<>]*?)?/?>)"
    r"|(?P<display_math>\$\$(?P<display_math_text>[^$][\s\S]*?)\$\$|\\\[(?P<bracket_math_text>[\s\S]+?)\\\])"
    r"|(?P<bold>\*\*(?P<bold_text>.+?)\*\*|__(?P<bold_under>.+?)__)"
    r"|(?P<underline>(?<!\w)\+\+(?!\s)(?P<underline_text>[^\n+]+?)(?<!\s)\+\+(?!\w))"
    r"|(?P<strike>~~(?P<strike_text>.+?)~~)"
    r"|(?P<spoiler>\|\|(?P<spoiler_text>.+?)\|\|)"
    r"|(?P<mark>==(?P<mark_text>.+?)==)"
    r"|(?P<sub_script>(?<![~\\])~(?!\s|~)(?P<sub_text>[^~\s\n]{1,32})(?<!\s)~(?!~))"
    r"|(?P<sup_script>(?<![\^\\])\^(?!\s|\^)(?P<sup_text>[^\^\s\n]{1,32})(?<!\s)\^(?!\^))"
    r"|(?P<image>!\[(?P<image_text>[^\]]*)\]\s*\((?P<image_url>(?:[^\s()]+|\([^\s()]*\))+)\))"
    r"|(?P<link>\[(?P<link_text>[^\]]+)\]\s*\((?P<link_url>(?:[^\s()]+|\([^\s()]*\))+)\))"
    r"|(?P<bare_url>(?<![\w/\"'=])https?://[^\s<>]+)"
    r"|(?P<paren_math>\\\((?P<paren_math_text>[^)\n]+?)\\\))"
    r"|(?P<math>\$(?P<math_text>(?!\s)(?:[^$\n]*[=^_{}\\+\-*/<>][^$\n]*|[^\s$\n]{1,3})(?<!\s))\$)"
    r"|(?P<plain_emphasis>"
    r"(?<![\w*])\*(?!\s)(?P<plain_star>[^*\n]+?)(?<!\s)\*(?![\w*])"
    r"|(?<!\w)_(?P<plain_under>[^_\n]+?)_(?!\w))"
, re.IGNORECASE
)
_HTML_BLOCK_PATTERN = re.compile(
    r"</?(?:" + "|".join(_HTML_BLOCK_TAGS) + r")(?:\s+[^<>]*?)?/?>",
    re.IGNORECASE,
)
_HEADING_PATTERN = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})([A-Za-z0-9_+-]*)\s*$")
_LIST_PATTERN = re.compile(r"^(\s*)([-+*•▪◦]|\d+[.)])\s+(.+?)\s*$")
_RULE_PATTERN = re.compile(r"^ {0,3}(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$")
_TABLE_RULE_CELL = re.compile(r"^:?-{1,}:?$")
_UNFINISHED_LINK_PATTERN = re.compile(r"!?\[[^\]]*(?:\]\([^)]*)?$")
_PROTECTED_PLACEHOLDER = "\ue000"
_CALLOUT_HEADER = re.compile(r"^\[!(NOTE|TIP|WARNING|CAUTION|IMPORTANT)\]\s*(.*)$", re.IGNORECASE)


_PROTECT_PATTERNS = (
    re.compile(r"(?ms)^ {0,3}(`{3,}|~{3,})[^\n]*\n.*?^ {0,3}\1[ \t]*$"),
    re.compile(r"(?<!`)(?P<marker>`+)[^`\n]+?(?P=marker)(?!`)"),
    re.compile(r"\]\((?:https?://|mailto:|tel:|tg://)(?:[^\s()]+|\([^\s()]*\))+\)"),
    re.compile(r"https?://[^\s<>)]+"),
    re.compile(r"<[^<>]+>"),
)
_STYLE_CLEAN_NEEDED = re.compile(r"[\u2012\u2013\u2014\u2015\u2212-]|[ \t]{2}")
_DASHES = r"[\u2012\u2013\u2014\u2015\u2212]"
_DASH_AFTER_COMMA = re.compile(rf"(?<=,)\s+{_DASHES}\s+")
_DASH_TRAILING = re.compile(rf"\s+{_DASHES}(?=\s|$)")
_DASH_SPACED = re.compile(rf"\s+{_DASHES}\s+")
_DASH_BETWEEN_WORDS = re.compile(rf"(?<!\d)(?<=\w){_DASHES}(?=\w)")
_HYPHEN_SPACED = re.compile(r"(?<=\w\w)[ \t]+-[ \t]+(?=[^\W\d_])")
_HYPHEN_TRAILING = re.compile(r"(?<=[^\W\d_][^\W\d_])-(?=\s|$)")
_DOUBLE_WS = re.compile(r"[ \t]{2,}")
_PROSE_ENTITY_RE = re.compile(r"&(?:amp|lt|gt|quot|apos|#39|#x27);")
_TG_USER_LINK = re.compile(r"tg://user\?id=\d+")
_MATH_NUM_WORDS = re.compile(r"\d[\d,.]*\s+[A-Za-z].*|\d[\d,.]*")
_MATH_NUM_SLASH_WORD = re.compile(r"\d[\d,.]*\s*/\s*[A-Za-z]{2,}\b.*")
_MATH_NUM_OP = re.compile(r"\d[\d,.]*\s*[+\-*/]")
_MATH_TRAILING_OP = re.compile(r"[+\-*/]$")
_MATH_STRUCTURE = re.compile(r"[A-Za-z\\=^_{}]")
_MATH_STRONG = re.compile(r"\\[A-Za-z]+|[_^{}]")
_MATH_ALPHA_WORDS = re.compile(r"[A-Za-z]{2,}")
_STREAM_MARKER_CHARS = frozenset("*_+~|=")
_STREAM_MARKERS = ("**", "__", "++", "~~", "||", "==", "*", "_")


def _safe_link(url):
    if url.startswith(("https://", "http://")):
        try:
            parsed = urlsplit(url)
        except ValueError:
            return False
        return bool(parsed.netloc)
    if url.startswith(("mailto:", "tel:")):
        return bool(url.split(":", 1)[1])
    return bool(_TG_USER_LINK.fullmatch(url))


def _protect_style_text(text):
    protected = []

    def replace(match):
        placeholder = f"{_PROTECTED_PLACEHOLDER}{len(protected)}{_PROTECTED_PLACEHOLDER}"
        protected.append(match.group(0))
        return placeholder

    for pattern in _PROTECT_PATTERNS:
        text = pattern.sub(replace, text)

    def restore(value):
        for index, original in enumerate(protected):
            value = value.replace(
                f"{_PROTECTED_PLACEHOLDER}{index}{_PROTECTED_PLACEHOLDER}",
                original,
            )
        return value

    return text, restore


def clean_user_text(text):
    if not isinstance(text, str) or not _STYLE_CLEAN_NEEDED.search(text):
        return text
    text, restore = _protect_style_text(text)
    text = _DASH_AFTER_COMMA.sub(" ", text)
    text = _DASH_TRAILING.sub(",", text)
    text = _DASH_SPACED.sub(", ", text)
    text = _DASH_BETWEEN_WORDS.sub(", ", text)
    text = _HYPHEN_SPACED.sub(", ", text)
    text = _HYPHEN_TRAILING.sub(",", text)
    text = _DOUBLE_WS.sub(" ", text)
    return restore(text)


_NOT_MATH_PROSE = re.compile(
    r"^\d[\d,.]*\s*(?:to|and|or|vs\.?|per|in|is|at|for|with|from|plus|minus|up|down|"
    r"each|more|less|billion|million|trillion|thousand|bn|mn|usd|eur|inr|gbp|jpy)\b"
    r"|^\d[\d,.]*\s*[\(\[]",
    re.IGNORECASE,
)


def _is_likely_math(expr):
    cleaned = (expr or "").strip()
    if not cleaned:
        return False
    # Currency amounts or price prose like "$5.12 (+2%) and market cap is $12.8B".
    if _MATH_NUM_WORDS.fullmatch(cleaned):
        return False
    if _NOT_MATH_PROSE.match(cleaned):
        return False
    if _MATH_NUM_SLASH_WORD.fullmatch(cleaned):
        return False
    if _MATH_NUM_OP.fullmatch(cleaned):
        return False
    # Reject trailing bare binary operators with no letters/commands/structure.
    if _MATH_TRAILING_OP.search(cleaned) and not _MATH_STRUCTURE.search(cleaned):
        return False
    # Strong math signals always pass.
    if _MATH_STRONG.search(cleaned):
        return True
    # Reject prose spans with 3+ alphabetic words and no LaTeX commands.
    if len(_MATH_ALPHA_WORDS.findall(cleaned)) >= 3:
        return False
    return True


def _prose(text):
    # A model can mix escaped HTML with Markdown. Decode once, then escape as text.
    if "&" in text:
        text = _PROSE_ENTITY_RE.sub(lambda m: unescape(m[0]), text)
    return escape(clean_user_text(text))


def _inline(text):
    output = []
    position = 0
    for match in _INLINE_PATTERN.finditer(text):
        output.append(_prose(text[position:match.start()]))
        groups = match.groupdict()

        if groups["code"] is not None:
            output.append(f"<code>{escape(groups['code_text'])}</code>")
        elif groups["escaped"] is not None:
            output.append(escape(groups["escaped"]))
        elif groups["html_italic"] is not None:
            output.append(groups["html_italic"])
        elif groups["html_tag"] is not None:
            output.append(groups["html_tag"])
        elif groups["display_math"] is not None:
            expr = groups["display_math_text"] or groups["bracket_math_text"]
            output.append(f"<tg-math-block>{escape(expr)}</tg-math-block>")
        elif groups["bold"] is not None:
            content = groups["bold_text"] or groups["bold_under"]
            output.append(f"<b>{_inline(content)}</b>")
        elif groups["underline"] is not None:
            output.append(f"<u>{_inline(groups['underline_text'])}</u>")
        elif groups["strike"] is not None:
            output.append(f"<s>{_inline(groups['strike_text'])}</s>")
        elif groups["spoiler"] is not None:
            output.append(
                f"<tg-spoiler>{_inline(groups['spoiler_text'])}</tg-spoiler>"
            )
        elif groups["mark"] is not None:
            output.append(f"<mark>{_inline(groups['mark_text'])}</mark>")
        elif groups["sub_script"] is not None:
            output.append(f"<sub>{escape(groups['sub_text'])}</sub>")
        elif groups["sup_script"] is not None:
            output.append(f"<sup>{escape(groups['sup_text'])}</sup>")
        elif groups["image"] is not None:
            label = groups["image_text"]
            url = groups["image_url"]
            try:
                parsed = urlsplit(url)
            except ValueError:
                output.append(escape(label))
                position = match.end()
                continue
            if parsed.scheme == "tg" and parsed.netloc == "emoji":
                emoji_id = parse_qs(parsed.query).get("id", [""])[0]
                if re.fullmatch(r"\d{1,24}", emoji_id):
                    output.append(
                        f'<tg-emoji emoji-id="{emoji_id}">{escape(label)}</tg-emoji>'
                    )
                else:
                    output.append(escape(label))
            elif parsed.scheme == "tg" and parsed.netloc == "time":
                query = parse_qs(parsed.query)
                timestamp = query.get("unix", [""])[0]
                date_format = query.get("format", [""])[0]
                if (re.fullmatch(r"-?\d{1,15}", timestamp)
                        and re.fullmatch(r"(?:r|w?[dD]?[tT]?)", date_format)):
                    attr = f' format="{escape(date_format, quote=True)}"' if date_format else ""
                    output.append(
                        f'<tg-time unix="{timestamp}"{attr}>{_inline(label)}</tg-time>'
                    )
                else:
                    output.append(escape(label))
            elif _safe_link(url):
                # A remote media resource needs a trusted media resolver. Until
                # one supplies it, keep the readable caption and link only.
                output.append(
                    f'<a href="{escape(url, quote=True)}">{escape(label or url)}</a>'
                )
            else:
                output.append(escape(label))
        elif groups["link"] is not None:
            label = _inline(groups["link_text"])
            url = groups["link_url"]
            if _safe_link(url):
                output.append(
                    f'<a href="{escape(url, quote=True)}">{label}</a>'
                )
            else:
                output.append(f"{label} ({escape(url)})")
        elif groups["bare_url"] is not None:
            raw_url = groups["bare_url"]
            trimmed = raw_url
            while trimmed and trimmed[-1] in ".,;:!?'\"":
                trimmed = trimmed[:-1]
            while trimmed.endswith(")") and trimmed.count(")") > trimmed.count("("):
                trimmed = trimmed[:-1]
            output.append(escape(trimmed) + _prose(raw_url[len(trimmed):]))
        elif groups["paren_math"] is not None:
            output.append(f"<tg-math>{escape(groups['paren_math_text'])}</tg-math>")
        elif groups["math"] is not None:
            expr = groups["math_text"]
            # Avoid converting currency ranges or price prose into math tags.
            if not _is_likely_math(expr):
                output.append(escape(clean_user_text(match.group(0))))
            else:
                output.append(f"<tg-math>{escape(expr)}</tg-math>")
        elif groups["plain_emphasis"] is not None:
            content = groups["plain_star"] or groups["plain_under"]
            output.append(f"<i>{_inline(content)}</i>")

        position = match.end()

    output.append(_prose(text[position:]))
    return "".join(output)


def _table_cells(line):
    escaped = re.sub(r"`[^`\n]+`|\\\|", lambda m: m[0].replace(r"\|", "|").replace("|", _PROTECTED_PLACEHOLDER),
                     line.strip())
    if escaped.startswith("|"):
        escaped = escaped[1:]
    if escaped.endswith("|"):
        escaped = escaped[:-1]
    return [cell.replace(_PROTECTED_PLACEHOLDER, "|").strip() for cell in escaped.split("|")]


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


_TABLE_CAPTION_PATTERN = re.compile(r"^Table:\s+(.+?)\s*$", re.IGNORECASE)
_CONTAINER_PATTERN = re.compile(
    r"^:::\s*(?P<kind>details|expandable|quote|pullquote|aside|note|tip|warning|info|caution|important|footer|table)"
    r"(?:\s*\[(?P<bracket>[^\]]+)\]|(?:\s*:\s*|\s+)(?P<arg>.*))?\s*$",
    re.IGNORECASE,
)


def _is_definition_start(lines, index):
    if index + 1 >= len(lines):
        return False
    term = lines[index].strip()
    defn = lines[index + 1]
    return bool(
        term
        and not term.startswith((":", ">", "#", "-", "*", "|", "`"))
        and len(term) <= 80
        and re.match(r"^:\s+\S", defn)
    )


def _is_block_start(lines, index):
    line = lines[index]
    return bool(
        _HEADING_PATTERN.match(line)
        or _FENCE_PATTERN.match(line)
        or _LIST_PATTERN.match(line)
        or line.startswith(">")
        or _RULE_PATTERN.match(line)
        or line.strip() in {"$$", r"\["}
        or _CONTAINER_PATTERN.match(line.strip())
        or (_TABLE_CAPTION_PATTERN.match(line) and _is_table(lines, index + 1))
        or _is_table(lines, index)
        or _is_definition_start(lines, index)
    )


def _render_table(lines, index, streaming=False, *, caption=None, flags=()):
    headers = _table_cells(lines[index])
    separators = _table_cells(lines[index + 1])
    aligns = []
    for cell in separators:
        left, right = cell.startswith(":"), cell.endswith(":")
        aligns.append("center" if left and right else "left" if left else "right" if right else None)
    rows = []
    raw_rows = [lines[index], lines[index + 1]]
    valid_rows = True
    index += 2
    while index < len(lines) and "|" in lines[index] and lines[index].strip():
        cells = _table_cells(lines[index])
        if len(cells) == len(headers):
            rows.append(cells)
        elif 0 < len(cells) < len(headers) and not streaming:
            # Safely pad rows that omit trailing empty cells.
            rows.append(cells + [""] * (len(headers) - len(cells)))
        elif streaming and index == len(lines) - 1:
            index += 1
            break
        else:
            valid_rows = False
        raw_rows.append(lines[index])
        index += 1

    if not valid_rows:
        readable = []
        for row_idx, row in enumerate(raw_rows):
            if row_idx == 1:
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

    return _table_html(headers, rows, aligns=aligns, caption=caption, flags=flags), index


def _table_html(headers, rows, *, aligns=None, caption=None, flags=()):
    allowed_flags = [f for f in flags if f in {"bordered", "striped", "compact"}]
    attr_text = (" " + " ".join(allowed_flags)) if allowed_flags else ""
    output = [f"<table{attr_text}>"]
    if caption:
        output.append(f"<caption>{_inline(caption)}</caption>")
    output.append("<tr>")
    aligns = aligns or [None] * len(headers)
    output.extend(
        f'<th align="{align}">{_inline(cell)}</th>' if align
        else f"<th>{_inline(cell)}</th>"
        for cell, align in zip(headers, aligns)
    )
    output.append("</tr>")
    for row in rows:
        output.append("<tr>")
        output.extend(
            f'<td align="{align}">{_inline(cell)}</td>' if align
            else f"<td>{_inline(cell)}</td>"
            for cell, align in zip(row, aligns)
        )
        output.append("</tr>")
    output.append("</table>")
    return "".join(output)


def _render_list(lines, index):
    def parse_level(position, indent):
        first = _LIST_PATTERN.match(lines[position])
        first_marker = first.group(2)
        ordered = first_marker[0].isdigit()
        tag = "ol" if ordered else "ul"
        start = int(re.match(r"\d+", first_marker)[0]) if ordered else None
        items = []

        while position < len(lines):
            if not lines[position].strip():
                next_pos = position + 1
                if next_pos < len(lines) and lines[next_pos].strip():
                    peek = _LIST_PATTERN.match(lines[next_pos])
                    if (peek
                            and (peek.group(2)[0].isdigit() == ordered)
                            and len(peek.group(1).expandtabs(4)) >= indent):
                        position = next_pos
                        continue
                break
            match = _LIST_PATTERN.match(lines[position])
            if not match:
                break
            current_indent = len(match.group(1).expandtabs(4))
            marker = match.group(2)
            current_ordered = marker[0].isdigit()
            if current_indent < indent:
                break
            if current_indent > indent:
                if not items:
                    indent = current_indent
                    continue
                nested, position = parse_level(position, current_indent)
                items[-1]["children"].append(nested)
                continue
            if current_ordered != ordered:
                break
            raw = match.group(3)
            checkbox = re.match(r"\[([ xX])\]\s*(.*)$", raw)
            if checkbox:
                checked = checkbox.group(1).lower() == "x"
                body = checkbox.group(2)
            else:
                checked = None
                body = raw
            items.append({"text": body, "checked": checked, "children": []})
            position += 1

        rendered_items = []
        for item in items:
            prefix = ""
            if item["checked"] is not None:
                checked_attr = " checked" if item["checked"] else ""
                prefix = f'<input type="checkbox"{checked_attr}/>'
            children = "".join(item["children"])
            rendered_items.append(
                f"<li>{prefix}{_inline(item['text'])}{children}</li>"
            )
        attr = f' start="{start}"' if ordered and start != 1 else ""
        return f"<{tag}{attr}>{''.join(rendered_items)}</{tag}>", position

    match = _LIST_PATTERN.match(lines[index])
    indent = len(match.group(1).expandtabs(4))
    result, end = parse_level(index, indent)
    return result, end


_STEP = re.compile(r"^Step\s+([1-9]\d?)\s*[:.)]\s+(.+)$", re.I)
_LABEL = re.compile(r"^([^\W\d_][\w /]{0,26}):[ \t]+(\S.*)$")
_SECTION = re.compile(r"^([^\W\d_][\w /]{1,46}):$")
_COLUMN = re.compile(r" +\| +|\t+")


def _inferred_block(lines, index):
    """Only infer a structure when adjacent lines agree."""
    line = lines[index]
    if _STEP.match(line):
        items = []
        end = index
        while end < len(lines):
            match = _STEP.match(lines[end])
            if not match or int(match[1]) != len(items) + 1:
                break
            items.append(f"<li>{_inline(match[2])}</li>")
            end += 1
        if len(items) >= 2:
            return "<ol>" + "".join(items) + "</ol>", end
    if _LABEL.match(line):
        fields = []
        end = index
        while end < len(lines) and len(fields) <= 10:
            match = _LABEL.match(lines[end])
            if not match or len(match[1].split()) > 4:
                break
            fields.append((match[1], match[2]))
            end += 1
        if 2 <= len(fields) <= 10 and len({key for key, _ in fields}) == len(fields):
            return "<p>" + "<br/>".join(
                f"<b>{escape(key)}:</b> {_inline(value)}" for key, value in fields
            ) + "</p>", end
    if _SECTION.match(line) and index + 1 < len(lines):
        if _LIST_PATTERN.match(lines[index + 1]) or _STEP.match(lines[index + 1]):
            return f"<p><b>{escape(line)}</b></p>", index + 1
    if index + 2 < len(lines) and _COLUMN.search(line) and not line.startswith(("|", " ", "\t")):
        headers = _COLUMN.split(line)
        if 2 <= len(headers) <= 4 and all(re.fullmatch(r"[^\W\d_][\w /%]{0,18}", h) for h in headers):
            rows = []
            end = index + 1
            while end < len(lines) and _COLUMN.search(lines[end]):
                cells = _COLUMN.split(lines[end])
                if len(cells) != len(headers) or any(
                    not cell or len(cell) > 64 or re.search(r"[|\x60<>]|^[-:]+$", cell) for cell in cells
                ):
                    return None
                rows.append(cells)
                end += 1
            if len(rows) >= 2:
                return _table_html(headers, rows), end
    return None


def _render_markdown(text, streaming=False, *, allow_details=True):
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
            code = escape("\n".join(code_lines))
            if language.lower() == "math":
                blocks.append(f"<tg-math-block>{code}</tg-math-block>")
            elif re.fullmatch(r"[A-Za-z0-9_+-]{1,32}", language):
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
                f"<tg-math-block>{escape(chr(10).join(formula_lines))}"
                "</tg-math-block>"
            )
            continue

        inline_display_math = re.fullmatch(r"\s*\$\$([\s\S]+)\$\$\s*", line)
        if inline_display_math:
            blocks.append(
                f"<tg-math-block>{escape(inline_display_math.group(1))}</tg-math-block>"
            )
            index += 1
            continue

        if line.strip() == r"\[":
            index += 1
            formula_lines = []
            while index < len(lines) and lines[index].strip() != r"\]":
                formula_lines.append(lines[index])
                index += 1
            if index < len(lines):
                index += 1
            blocks.append(
                f"<tg-math-block>{escape(chr(10).join(formula_lines))}"
                "</tg-math-block>"
            )
            continue

        container = _CONTAINER_PATTERN.match(line.strip())
        if container:
            kind = container.group("kind").lower()
            kind = {
                "info": "note",
                "caution": "warning",
                "important": "note",
            }.get(kind, kind)
            arg = (container.group("arg") or container.group("bracket") or "").strip()
            depth = 1
            end = index + 1
            while end < len(lines):
                stripped_end = lines[end].strip()
                if _CONTAINER_PATTERN.match(stripped_end):
                    depth += 1
                elif stripped_end == ":::":
                    depth -= 1
                    if depth == 0:
                        break
                end += 1
            # Render even if the model omitted the closing ":::" at the end of a reply.
            inner_lines = lines[index + 1:end]
            inner_text = "\n".join(inner_lines)
            next_index = end + 1 if end < len(lines) else len(lines)
            if kind == "details" and allow_details:
                is_open = False
                title = arg
                if arg.lower().startswith("open "):
                    is_open = True
                    title = arg[5:].strip()
                elif arg.lower() == "open":
                    is_open = True
                    title = ""
                title = title or "Details"
                body = _render_markdown(inner_text, streaming, allow_details=False)
                if body:
                    open_attr = " open" if is_open else ""
                    blocks.append(
                        f"<details{open_attr}><summary>{_inline(title)}</summary>{body}</details>"
                    )
                    index = next_index
                    continue
            elif kind == "expandable":
                body_lines = [item for item in inner_lines if item.strip()]
                if body_lines:
                    rendered = "<br/>".join(_inline(item.strip()) for item in body_lines)
                    blocks.append(f"<blockquote expandable>{rendered}</blockquote>")
                    index = next_index
                    continue
            elif kind == "quote":
                body_lines = [item for item in inner_lines if item.strip()]
                if body_lines:
                    rendered = "<br/>".join(_inline(item.strip()) for item in body_lines)
                    cite_html = f"<br/><cite>{_inline(arg)}</cite>" if arg else ""
                    blocks.append(f"<blockquote>{rendered}{cite_html}</blockquote>")
                    index = next_index
                    continue
            elif kind in {"aside", "pullquote"}:
                # Telegram renders <aside> as a centered pull quote (RichBlockPullQuotation).
                body_lines = [item.strip() for item in inner_lines if item.strip()]
                if body_lines:
                    rendered = "<br/>".join(_inline(item) for item in body_lines)
                    cite_html = f"<cite>{_inline(arg)}</cite>" if arg else ""
                    blocks.append(f"<aside>{rendered}{cite_html}</aside>")
                    index = next_index
                    continue
            elif kind in {"note", "tip", "warning"}:
                # Use blockquote for callouts rather than <aside>, which centers text on Telegram.
                default_label = {
                    "note": "Note",
                    "tip": "Tip",
                    "warning": "Warning",
                }[kind]
                label = arg or default_label
                body_lines = [item.strip() for item in inner_lines if item.strip()]
                if body_lines:
                    formatted_lines = []
                    for item in body_lines:
                        list_match = _LIST_PATTERN.match(item)
                        if list_match:
                            marker = list_match.group(2)
                            prefix = f"{marker} " if marker[0].isdigit() else "• "
                            formatted_lines.append(f"{prefix}{_inline(list_match.group(3))}")
                        else:
                            formatted_lines.append(_inline(item))
                    rendered = "<br/>".join(formatted_lines)
                    blocks.append(f"<blockquote><b>{_inline(label)}</b><br/>{rendered}</blockquote>")
                    index = next_index
                    continue
            elif kind == "footer":
                body_lines = [item.strip() for item in inner_lines if item.strip()]
                if body_lines:
                    blocks.append(
                        f"<footer>{'<br/>'.join(_inline(item) for item in body_lines)}</footer>"
                    )
                    index = next_index
                    continue
            elif kind == "table":
                tokens = arg.split()
                flags = []
                caption_parts = []
                for token in tokens:
                    lower_tok = token.lower()
                    if lower_tok in {"bordered", "striped", "compact"} and not caption_parts:
                        flags.append(lower_tok)
                    else:
                        caption_parts.append(token)
                caption = " ".join(caption_parts).strip() or None
                non_empty = [l for l in inner_lines if l.strip()]
                if non_empty and _TABLE_CAPTION_PATTERN.match(non_empty[0]):
                    caption = caption or _TABLE_CAPTION_PATTERN.match(non_empty[0]).group(1).strip()
                    non_empty = non_empty[1:]
                if non_empty and _is_table(non_empty, 0):
                    table, _ = _render_table(
                        non_empty, 0, streaming, caption=caption, flags=flags,
                    )
                    if table:
                        blocks.append(table)
                        index = next_index
                        continue
            if streaming and not any(item.strip() for item in inner_lines) and end == len(lines):
                index = next_index
                continue

        if _TABLE_CAPTION_PATTERN.match(line) and _is_table(lines, index + 1):
            caption = _TABLE_CAPTION_PATTERN.match(line).group(1).strip()
            table, index = _render_table(lines, index + 1, streaming, caption=caption)
            if table:
                blocks.append(table)
            continue

        if _is_definition_start(lines, index):
            items = []
            while index < len(lines) and _is_definition_start(lines, index):
                term = lines[index].strip()
                defn = lines[index + 1].strip()[1:].strip()
                items.append(f"<li><b>{_inline(term)}:</b> {_inline(defn)}</li>")
                index += 2
            blocks.append("<ul>" + "".join(items) + "</ul>")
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
            callout = _CALLOUT_HEADER.match(quote_lines[0]) if quote_lines else None
            if callout:
                kind_label = {
                    "NOTE": "Note",
                    "TIP": "Tip",
                    "WARNING": "Warning",
                    "CAUTION": "Caution",
                    "IMPORTANT": "Important",
                }[callout.group(1).upper()]
                rest = [callout.group(2), *quote_lines[1:]] if callout.group(2) else quote_lines[1:]
                body_html = []
                for item in rest:
                    item_stripped = item.strip()
                    list_match = _LIST_PATTERN.match(item_stripped)
                    if list_match:
                        marker = list_match.group(2)
                        prefix = f"{marker} " if marker[0].isdigit() else "• "
                        body_html.append(f"{prefix}{_inline(list_match.group(3))}")
                    else:
                        body_html.append(_inline(item))
                tail = ("<br/>" + "<br/>".join(body_html)) if body_html else ""
                blocks.append(f"<blockquote><b>{kind_label}</b>{tail}</blockquote>")
            else:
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

        inferred = _inferred_block(lines, index)
        if inferred:
            block, index = inferred
            blocks.append(block)
            continue

        paragraph = [line]
        index += 1
        while (
            index < len(lines)
            and lines[index].strip()
            and not _CONTAINER_PATTERN.match(lines[index].strip())
            and not _is_block_start(lines, index)
            and not _STEP.match(lines[index])
            and not (_LABEL.match(lines[index]) and index + 1 < len(lines) and _LABEL.match(lines[index + 1]))
            and not (_COLUMN.search(lines[index]) and index + 1 < len(lines) and _COLUMN.search(lines[index + 1]))
        ):
            paragraph.append(lines[index])
            index += 1
        rendered_paragraph = "<br/>".join(_inline(item) for item in paragraph)
        if _HTML_BLOCK_PATTERN.search(rendered_paragraph):
            blocks.append(rendered_paragraph)
        else:
            block = f"<p>{rendered_paragraph}</p>"
            # Suppress consecutive duplicated prose. Preserve quotations and code.
            if (blocks and blocks[-1] == block and len(rendered_paragraph) >= 120
                    and "<" not in rendered_paragraph):
                continue
            blocks.append(block)

    return "".join(blocks)


def _mask_code_for_links(text):
    if "`" not in text and "\\" not in text and "~~~" not in text:
        return text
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

            ch = body[index]
            if ch not in _STREAM_MARKER_CHARS:
                output.append(ch)
                index += 1
                continue
            marker = None
            for candidate in _STREAM_MARKERS:
                if body.startswith(candidate, index):
                    marker = candidate
                    break
            if marker is None:
                output.append(ch)
                index += 1
                continue
            if marker in {"*", "~~", "==", "||"} and marker not in open_markers:
                following = body[index + len(marker)] if index + len(marker) < len(body) else ""
                if following.isspace() or not following:
                    output.append(body[index])
                    index += 1
                    continue
            if marker == "++" and marker not in open_markers:
                previous = body[index - 1] if index else ""
                following = body[index + 2] if index + 2 < len(body) else ""
                if previous.isalnum() or following.isspace() or not following:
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
    return _balance_streaming_html("".join(output))


def _balance_streaming_html(text):
    """Close open raw Rich HTML tags for a valid in-progress draft."""
    masked = _mask_code_for_links(text)
    output = []
    stack = []
    position = 0
    for match in _RAW_RICH_TAG.finditer(masked):
        output.append(text[position:match.start()])
        tag_text = text[match.start():match.end()]
        tag = match.group("tag").lower()
        closing = tag_text.startswith("</")
        self_closing = tag_text.rstrip().endswith("/>")
        if closing:
            if tag in stack:
                while stack and stack[-1] != tag:
                    output.append(f"</{stack.pop()}>")
                stack.pop()
            output.append(tag_text)
        else:
            output.append(tag_text)
            if not self_closing and tag not in _RAW_VOID_TAGS:
                stack.append(tag)
        position = match.end()
    output.append(text[position:])
    output.extend(f"</{tag}>" for tag in reversed(stack))
    return "".join(output)


_FOOTNOTE_DEFINITION = re.compile(
    r"^ {0,3}\[\^([A-Za-z0-9_-]{1,64})\]:[ \t]*(.*)$"
)
_FOOTNOTE_REFERENCE = re.compile(r"\[\^([A-Za-z0-9_-]{1,64})\]")


def _extract_footnotes(text):
    definitions = {}
    kept = []
    fence = None
    for line in text.splitlines():
        fence_match = _FENCE_PATTERN.match(line)
        if fence is None and fence_match:
            fence = (fence_match.group(1)[0], len(fence_match.group(1)))
            kept.append(line)
            continue
        if fence is not None:
            kept.append(line)
            if fence_match and re.fullmatch(
                rf"^ {{0,3}}{re.escape(fence[0])}{{{fence[1]},}}\s*$",
                line,
            ):
                fence = None
            continue
        definition = _FOOTNOTE_DEFINITION.match(line)
        if definition and definition.group(1) not in definitions:
            definitions[definition.group(1)] = definition.group(2)
        else:
            kept.append(line)

    body = "\n".join(kept)
    masked = _mask_code_for_links(body)
    references = []
    for match in _FOOTNOTE_REFERENCE.finditer(masked):
        identifier = match.group(1)
        if identifier in definitions and identifier not in references:
            references.append(identifier)
    if not references:
        return body, ""

    replacements = {}
    for number, identifier in enumerate(references, 1):
        replacements[identifier] = (
            f'<a href="#footnote-{identifier}">[{number}]</a>'
        )
    pieces = []
    position = 0
    for match in _FOOTNOTE_REFERENCE.finditer(masked):
        identifier = match.group(1)
        pieces.append(body[position:match.start()])
        pieces.append(replacements.get(identifier, match.group(0)))
        position = match.end()
    pieces.append(body[position:])

    notes = []
    for number, identifier in enumerate(references, 1):
        notes.append(
            f'<a name="footnote-{identifier}"></a>'
            f"<p><b>[{number}]</b> {_inline(definitions[identifier])}</p>"
        )
    return "".join(pieces), "".join(notes)


def format_answer(text, streaming=False):
    if streaming:
        text = _streaming_source(text)
    text, footnotes = _extract_footnotes(text)
    return _render_markdown(text, streaming=streaming) + footnotes
