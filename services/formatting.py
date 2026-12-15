from dataclasses import dataclass
import logging
import re
from html import escape, unescape
from html.parser import HTMLParser
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AnswerBlock:
    kind: str
    rich: str
    plain: str
    rows: tuple = ()


@dataclass(frozen=True)
class ReferenceAnswer:
    text: str
    source: str = "reply"

    @property
    def kind(self):
        return self.source


@dataclass(frozen=True)
class FormatPlan:
    intent: str = "general"
    requested: str | None = None
    allow_table: bool = True
    length: str = "default"
    revision: bool = False
    reference: ReferenceAnswer | None = None
    reason: str = "conversational"

    @property
    def model_hint(self):
        hints = []
        if self.requested == "table":
            hints.append(
                "Answer shape: table. Use shared criteria only when both "
                "sides have them; do not invent cells."
            )
        elif self.requested == "plain":
            hints.append("Answer shape: plain text. Do not use a table.")
        elif not self.allow_table:
            hints.append(
                "Answer shape: no table. Use short labeled comparisons or "
                "plain prose."
            )
        elif self.requested == "steps":
            hints.append("Answer shape: numbered steps for actions.")
        elif self.requested == "bullets":
            hints.append("Answer shape: a short bullet list.")
        elif self.requested == "code":
            hints.append(
                "Answer shape: a code block with a short explanation."
            )
        if self.revision and self.length == "shorter":
            hints.append(
                "Revise the referenced answer. Keep its meaning and make it "
                "shorter without changing the format by itself."
            )
        elif self.revision:
            hints.append(
                "Revise the referenced answer; keep the useful structure."
            )
        return " ".join(hints)


@dataclass(frozen=True)
class RenderedAnswer:
    blocks: tuple
    layout: str
    layout_reason: str = "inferred_from_answer"
    plan: FormatPlan | None = None

    @property
    def rich(self):
        return "".join(block.rich for block in self.blocks)

    @property
    def plain(self):
        return "\n\n".join(
            block.plain for block in self.blocks if block.plain
        )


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
    r"|(?P<raw_url>https?://[^\s<>()]+)"
    r"|(?P<citation>\[(?P<citation_id>\d+)\])"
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
_LIST_PATTERN = re.compile(
    r"^\s*([-+*]|\d+[.)]|step\s+\d+[:.)])\s+(.+?)\s*$",
    re.IGNORECASE,
)
_INSTRUCTION_REQUEST = re.compile(
    r"\b(?:how\s+(?:to|do i|can i|should i)|step[- ]by[- ]step|"
    r"instructions?\s+(?:for|to)|steps?\s+to|walk me through|"
    r"guide me through|install|configure|set up)\b",
    re.IGNORECASE,
)
_COMPARISON_REQUEST = re.compile(
    r"\b(?:compare|versus|vs\.?|difference between|compared with)\b",
    re.IGNORECASE,
)
_EXPLICIT_TABLE_REQUEST = re.compile(
    r"\b(?:in|as|into)\s+(?:a\s+)?(?:markdown\s+)?table\b|"
    r"\b(?:make|create|build)\s+(?:a\s+|the\s+)?table\b|"
    r"\btable\s+of\s+(?:it|this|that|them|these|those)\b|"
    r"\b(?:format|put|turn|convert|show|present)\s+"
    r"(?:this|that|it|the answer)\s+(?:as|into|in)\s+(?:a\s+)?table\b",
    re.IGNORECASE,
)
_EXPLICIT_STEPS_REQUEST = re.compile(
    r"\b(?:as numbered steps|numbered steps|step[- ]by[- ]step)\b",
    re.IGNORECASE,
)
_EXPLICIT_BULLETS_REQUEST = re.compile(
    r"\b(?:as bullets|as bullet points|bullet points|bulleted list)\b",
    re.IGNORECASE,
)
_EXPLICIT_CODE_REQUEST = re.compile(
    r"\b(?:in a code block|as code|code block)\b",
    re.IGNORECASE,
)
_REVISION_REQUEST = re.compile(
    r"\b(?:shorten|rewrite|rephrase|condense|simplify)\b|"
    r"\b(?:make|keep)\s+(?:it|this|that)\s+"
    r"(?:a\s+(?:bit|little)\s+|slightly\s+|much\s+)?"
    r"(?:shorter|short|briefer|simpler|clearer)\b|"
    r"^\s*(?:shorter|briefer|simpler)\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_EXPLANATION_REQUEST = re.compile(
    r"\b(?:why|explain|what causes|how does|what happens when)\b",
    re.IGNORECASE,
)
_DEBUG_REQUEST = re.compile(
    r"\b(?:broken|failing|failure|error|not working|debug|troubleshoot)\b",
    re.IGNORECASE,
)
_NEWS_REQUEST = re.compile(r"\b(?:news|headlines|news roundup)\b", re.IGNORECASE)
_NEWS_DATE = re.compile(
    r"\b(?:\d{4}-\d{2}-\d{2}|"
    r"\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
    r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
    r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{4})\b",
    re.IGNORECASE,
)
_CODE_REQUEST = re.compile(
    r"\b(?:code|script|snippet|example)\b|"
    r"\b(?:python|javascript|typescript|bash|shell|sql)\s+"
    r"(?:read|load|parse|write|create|convert|query|download)\b",
    re.IGNORECASE,
)
_NO_TABLE_REQUEST = re.compile(
    r"\b(?:no|without|not?)\s+(?:a\s+)?tables?\b|"
    r"\b(?:don't|do not|dont|avoid)\s+(?:use|make|give me|format)\s+"
    r"(?:a\s+)?tables?\b",
    re.IGNORECASE,
)
_PLAIN_TEXT_REQUEST = re.compile(
    r"\b(?:just|only)\s+(?:plain\s+)?text\b|"
    r"\b(?:as|in)\s+plain\s+text\b|"
    r"\bplain\s+text\s+(?:please|pls)\b|"
    r"\bno\s+(?:formatting|markdown|rich\s+formatting)\b",
    re.IGNORECASE,
)
_SHORTER_REQUEST = re.compile(
    r"\b(?:shorten|condense|briefer)\b|"
    r"\b(?:make|keep|trim)\s+(?:it|this|that)\s+"
    r"(?:a\s+(?:bit|little)\s+|slightly\s+|much\s+)?"
    r"(?:shorter|short|briefer)\b|"
    r"^\s*shorter\s*[.!?]*\s*$",
    re.IGNORECASE,
)
_FOLLOW_UP_REFERENCE = re.compile(
    r"^\s*(?:more|follow\s+up|with|and|but|also|instead|again|same|"
    r"what about|how about|make\s+(?:it|this|that)|"
    r"keep\s+(?:it|this|that)|shorter|longer|simpler|"
    r"rewrite|rephrase|continue|expand|explain more|"
    r"put\s+(?:it|this|that)\s+in\s+a\s+table|"
    r"(?:no|without)\s+(?:a\s+)?tables?)\b"
    r"|\b(?:it|that|those|these|they|them|another|the other one)\b",
    re.IGNORECASE,
)
_WHOLE_MESSAGE_REFERENCE = re.compile(
    r"\b(?:whole|entire|full)\s+(?:parent\s+)?message\b|"
    r"\b(?:all|everything)\s+(?:of\s+)?(?:the\s+)?message\b|"
    r"\b(?:whole|entire)\s+thing\b",
    re.IGNORECASE,
)
_IMPERATIVE_STEP = re.compile(
    r"^(?:install|create|open|run|activate|set|add|configure|download|"
    r"import|use|call|start|restart|verify|check|copy|paste|execute|"
    r"save|close|update|upgrade|pip|python|git|npm|cd|mkdir|export|"
    r"source|first|then|next|after that|finally|lastly)\b",
    re.IGNORECASE,
)
_SOURCES_LABEL = re.compile(
    r"^\s*(?:sources?|references?|citations?)\s*:?\s*$",
    re.IGNORECASE,
)
_SOURCES_SECTION = re.compile(
    r"^\s*(?:sources?|references?|citations?)\s*:",
    re.IGNORECASE,
)
_CODE_INDICATOR = re.compile(
    r"^\s*(?:import|from|def|class|for|while|if|elif|else|try|except|"
    r"with|return|print|const|let|var|function|select|create|insert|"
    r"update|delete|where|curl|pip|python|npm|git|cd|mkdir|export|"
    r"source)\b",
    re.IGNORECASE,
)
_CODE_SYNTAX = re.compile(r"[=(){}\[\]]|=>|==|!=|;;|--|\$ ")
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


def _safe_link(url):
    if url.startswith(("https://", "http://")):
        try:
            parsed = urlsplit(url)
        except ValueError:
            return False
        return (
            bool(parsed.hostname)
            and parsed.username is None
            and parsed.password is None
        )
    if url.startswith(("mailto:", "tel:")):
        return bool(url.split(":", 1)[1])
    return bool(re.fullmatch(r"tg://user\?id=\d+", url))


def _canonical_url(url):
    try:
        parsed = urlsplit(url)
    except ValueError:
        return None
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return (
        f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        f"{parsed.path.rstrip('/')}"
        f"{'?' + parsed.query if parsed.query else ''}"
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
        r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',
        r"“(?:\\.|[^”\\])*”|‘(?:\\.|[^’\\])*’",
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


def _validated_sources(sources):
    validated = {}
    if not isinstance(sources, dict):
        return validated
    for source_id, source in sources.items():
        if not isinstance(source_id, str) or not isinstance(source, dict):
            continue
        url = source.get("url")
        title = source.get("title", "")
        if (
            isinstance(url, str)
            and _safe_link(url)
            and url.startswith(("https://", "http://"))
            and isinstance(title, str)
        ):
            validated[source_id] = {"url": url, "title": title}
    return validated


def _requested_format(text):
    if not isinstance(text, str):
        return None
    for pattern, layout in (
        (_EXPLICIT_TABLE_REQUEST, "table"),
        (_EXPLICIT_STEPS_REQUEST, "steps"),
        (_EXPLICIT_BULLETS_REQUEST, "bullets"),
        (_EXPLICIT_CODE_REQUEST, "code"),
    ):
        if pattern.search(text):
            return layout
    return None


def _looks_like_table(text):
    if not isinstance(text, str):
        return False
    lines = text.splitlines()
    return any(_is_table(lines, index) for index in range(len(lines)))


def _intent_from_text(text):
    if not isinstance(text, str) or not text.strip():
        return None
    if _COMPARISON_REQUEST.search(text) or _looks_like_table(text):
        return "comparison"
    if _NEWS_REQUEST.search(text):
        return "news"
    if _CODE_REQUEST.search(text) or "```" in text:
        return "code"
    if _INSTRUCTION_REQUEST.search(text) or re.search(
        r"(?m)^\s*(?:\d+[.)]|step\s+\d+[:.)])\s+",
        text,
        re.IGNORECASE,
    ):
        return "instructions"
    if _EXPLANATION_REQUEST.search(text):
        return "explanation"
    return None


def _quote_text(message):
    from services.conversation import selected_quote

    return selected_quote(message)


def _message_reference_text(message):
    if message is None:
        return ""
    from services.conversation import message_text

    return message_text(message)


def _latest_assistant_reference(history):
    for turn in reversed(history or ()):
        if not isinstance(turn, dict):
            continue
        assistant = turn.get("assistant")
        if isinstance(assistant, dict):
            content = assistant.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
            continue
        if turn.get("role") == "assistant":
            content = turn.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()
    return ""


def _needs_reference(request):
    return bool(
        isinstance(request, str)
        and (
            _REVISION_REQUEST.search(request)
            or _FOLLOW_UP_REFERENCE.search(request)
            or _requested_format(request) is not None
            or _NO_TABLE_REQUEST.search(request)
            or _PLAIN_TEXT_REQUEST.search(request)
        )
    )


def resolve_revision_target(
    message,
    history=None,
    request=None,
    selected_quote=None,
    parent_message=None,
):
    """Prefer an explicit whole-message request, then the quote and parent."""
    quote = (
        selected_quote
        if selected_quote is not None
        else _quote_text(message)
    )

    target = (
        getattr(message, "reply_to_message", None)
        or getattr(message, "external_reply", None)
    )
    parent = (
        parent_message
        if parent_message is not None
        else _message_reference_text(target)
    )
    if parent and isinstance(request, str) and _WHOLE_MESSAGE_REFERENCE.search(
        request
    ):
        return ReferenceAnswer(parent, "reply")
    if quote:
        return ReferenceAnswer(quote, "quote")
    if parent:
        return ReferenceAnswer(parent, "reply")

    if not _needs_reference(request):
        return None
    text = _latest_assistant_reference(history)
    return ReferenceAnswer(text, "history") if text else None


def choose_format(request, reference=None, known_intent=None):
    text = request if isinstance(request, str) else ""
    explicit_plain = bool(_PLAIN_TEXT_REQUEST.search(text))
    explicit_no_table = bool(_NO_TABLE_REQUEST.search(text))
    requested = (
        None
        if explicit_plain or explicit_no_table
        else _requested_format(text)
    )
    if explicit_plain:
        requested = "plain"

    known = known_intent if isinstance(known_intent, str) else None
    explicit_override = explicit_plain or explicit_no_table
    if requested is None and not explicit_override and known in {
        "table", "steps", "bullets", "code", "plain",
    }:
        requested = known
    elif (
        requested is None
        and not explicit_override
        and known in {"instructions"}
    ):
        requested = "steps"

    revision = bool(
        isinstance(text, str) and _REVISION_REQUEST.search(text)
    )
    length = (
        "shorter"
        if isinstance(text, str) and _SHORTER_REQUEST.search(text)
        else "default"
    )
    reference_intent = (
        _intent_from_text(reference.text)
        if reference is not None
        else None
    )

    intent = None
    if requested == "table":
        intent = "comparison"
    elif requested == "steps":
        intent = "instructions"
    elif requested == "code":
        intent = "code"
    if intent is None:
        for pattern, candidate in (
            (_COMPARISON_REQUEST, "comparison"),
            (_NEWS_REQUEST, "news"),
            (_CODE_REQUEST, "code"),
            (_INSTRUCTION_REQUEST, "instructions"),
            (_EXPLANATION_REQUEST, "explanation"),
        ):
            if isinstance(text, str) and pattern.search(text):
                intent = candidate
                break
    if intent is None and known and known not in {
        "table", "steps", "bullets", "code", "plain",
    }:
        intent = known
    if intent is None and reference_intent and (
        revision
        or requested is not None
        or _FOLLOW_UP_REFERENCE.search(text)
    ):
        intent = reference_intent
    if intent is None:
        intent = "general"

    reason = (
        "explicit_plain_request"
        if explicit_plain
        else "explicit_no_table_request"
        if explicit_no_table
        else f"explicit_{requested}_request"
        if requested is not None
        else "revision_request"
        if revision
        else intent
    )
    return FormatPlan(
        intent=intent,
        requested=requested,
        allow_table=not (explicit_plain or explicit_no_table),
        length=length,
        revision=revision,
        reference=reference,
        reason=reason,
    )


def intent_for_request(text, known_intent=None):
    plan = choose_format(text, known_intent=known_intent)
    if plan.requested == "steps":
        return "instructions"
    if plan.requested is not None:
        return plan.requested
    return None if plan.intent == "general" else plan.intent


def formatting_cue(request, previous_answer=None):
    """Compatibility wrapper around the single format plan.

    Handlers pass the plan itself; this remains for callers that only need
    the short generation hint.
    """
    reference = (
        ReferenceAnswer(str(previous_answer), "history")
        if previous_answer
        else None
    )
    return choose_format(request, reference=reference).model_hint


def _safe_html_tag(raw):
    match = re.fullmatch(
        r"<(?P<end>/)?(?P<tag>[A-Za-z][A-Za-z0-9:-]*)"
        r"(?:\s+(?P<attrs>[^<>]*?))?(?P<close>/)?>",
        raw,
    )
    if not match:
        return ""
    ending, tag, raw_attrs, self_closing = match.groups()
    tag = tag.lower()
    if not raw_attrs:
        return f"</{tag}>" if ending else f"<{tag}{'/' if self_closing else ''}>"
    if ending:
        return f"</{tag}>"

    attr_matches = list(re.finditer(
        r"([A-Za-z][A-Za-z0-9_-]*)\s*=\s*"
        r'(?:"([^"]*)"|\'([^\']*)\'|([^\s]+))',
        raw_attrs,
    ))
    attrs = {}
    for item in attr_matches:
        name = item.group(1).lower()
        value = next(
            (group for group in item.groups()[1:] if group is not None),
            "",
        )
        attrs[name] = value
    if len(attrs) != len(attr_matches):
        return f"<{tag}>"
    if tag == "a" and set(attrs) == {"href"} and _safe_link(attrs["href"]):
        return f'<a href="{escape(attrs["href"], quote=True)}">'
    if tag == "code" and set(attrs) == {"class"} and re.fullmatch(
        r"language-[A-Za-z0-9_+-]{1,32}",
        attrs["class"],
    ):
        return f'<code class="{escape(attrs["class"], quote=True)}">'
    if tag == "tg-time" and set(attrs) == {"unix"} and re.fullmatch(
        r"\d{1,15}",
        attrs["unix"],
    ):
        return f'<tg-time unix="{attrs["unix"]}">'
    return f"<{tag}>"


def _escape_prose(text):
    protected_text, restore = _protect_style_text(clean_user_text(text))
    return escape(restore(unescape(protected_text)))


def _inline(text, sources=None, cited_urls=None):
    output = []
    position = 0
    sources = sources or {}
    cited_urls = cited_urls if cited_urls is not None else set()
    for match in _INLINE_PATTERN.finditer(text):
        output.append(_escape_prose(
            text[position:match.start()]
        ))
        groups = match.groupdict()

        if groups["code"] is not None:
            output.append(f"<code>{escape(groups['code_text'])}</code>")
        elif groups["html_italic"] is not None:
            output.append("")
        elif groups["html_tag"] is not None:
            output.append(_safe_html_tag(groups["html_tag"]))
        elif groups["bold"] is not None:
            content = groups["bold_text"] or groups["bold_under"]
            output.append(
                f"<b>{_inline(content, sources, cited_urls)}</b>"
            )
        elif groups["strike"] is not None:
            output.append(
                f"<s>{_inline(groups['strike_text'], sources, cited_urls)}</s>"
            )
        elif groups["spoiler"] is not None:
            output.append(
                "<tg-spoiler>"
                f"{_inline(groups['spoiler_text'], sources, cited_urls)}"
                "</tg-spoiler>"
            )
        elif groups["mark"] is not None:
            output.append(
                f"<mark>{_inline(groups['mark_text'], sources, cited_urls)}</mark>"
            )
        elif groups["image"] is not None:
            output.append(escape(groups["image_text"]))
        elif groups["link"] is not None:
            url = groups["link_url"]
            source = sources.get(url)
            label = _inline(groups["link_text"], sources, cited_urls)
            if source and source["url"] not in cited_urls:
                cited_urls.add(source["url"])
                output.append(
                    f'<a href="{escape(source["url"], quote=True)}">'
                    f"{label}</a>"
                )
            elif source:
                output.append(label)
            elif _safe_link(url):
                output.append(
                    f'<a href="{escape(url, quote=True)}">{label}</a>'
                )
            else:
                output.append(label)
        elif groups["raw_url"] is not None:
            raw_url = groups["raw_url"]
            url = raw_url.rstrip(".,!?;:")
            suffix = raw_url[len(url):]
            source = next(
                (
                    candidate
                    for candidate in sources.values()
                    if _canonical_url(candidate["url"])
                    == _canonical_url(url)
                ),
                None,
            )
            if not sources:
                output.append(escape(raw_url))
            elif source and source["url"] not in cited_urls:
                cited_urls.add(source["url"])
                output.append(
                    f'<a href="{escape(source["url"], quote=True)}">'
                    f"{escape(url)}</a>{escape(suffix)}"
                )
            elif source:
                output.append(escape(suffix))
            else:
                output.append(escape(suffix))
        elif groups["citation"] is not None:
            source = sources.get(groups["citation_id"])
            if source and source["url"] not in cited_urls:
                cited_urls.add(source["url"])
                output.append(
                    f'<a href="{escape(source["url"], quote=True)}">'
                    f"{escape(match.group(0))}</a>"
                )
            elif source:
                output.append(escape(match.group(0)))
            elif (
                output
                and text[match.end():match.end() + 1] in ".,!?;:"
            ):
                output[-1] = output[-1].rstrip()
        elif groups["math"] is not None:
            output.append(f"<tg-math>{escape(groups['math_text'])}</tg-math>")
        else:
            content = groups["plain_star"] or groups["plain_under"]
            output.append(escape(clean_user_text(content)))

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


def _key_value(line):
    match = re.match(r"^\s*([^:\n]{1,40}):\s+(.+?)\s*$", line)
    if not match:
        return None
    return match.groups()


def _is_key_value_rows(lines):
    return len(lines) > 1 and all(_key_value(line) for line in lines)


def _whole_bold(line):
    match = re.fullmatch(
        r"\s*(?:\*\*(.+?)\*\*|__(.+?)__)\s*",
        line,
    )
    return (match.group(1) or match.group(2)) if match else None


def _render_table(
    lines,
    index,
    streaming=False,
    sources=None,
    cited_urls=None,
):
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
                    _inline(cell, sources, cited_urls)
                    for cell in cells
                )
            )
        return (
            "<ul>"
            + "".join(f"<li>{item}</li>" for item in readable)
            + "</ul>",
            index,
            (),
        )

    if not rows:
        return (
            f"<p>{' | '.join(_inline(cell, sources, cited_urls) for cell in headers)}</p>",
            index,
            (),
        )

    output = ["<table><tr>"]
    output.extend(
        f"<th>{_inline(cell, sources, cited_urls)}</th>"
        for cell in headers
    )
    output.append("</tr>")
    for row in rows:
        output.append("<tr>")
        output.extend(
            f"<td>{_inline(cell, sources, cited_urls)}</td>"
            for cell in row
        )
        output.append("</tr>")
    output.append("</table>")
    return "".join(output), index, tuple([headers, *rows])


def _render_list(lines, index, sources=None, cited_urls=None):
    first = _LIST_PATTERN.match(lines[index])
    ordered = _ordered_marker(first.group(1))
    items = []
    plain_items = []
    numbers = []
    base_indent = len(lines[index]) - len(lines[index].lstrip(" \t"))
    while index < len(lines):
        match = _LIST_PATTERN.match(lines[index])
        if not match:
            break
        indent = len(lines[index]) - len(lines[index].lstrip(" \t"))
        if indent < base_indent:
            break
        if indent > base_indent:
            if not items:
                break
            nested, index, nested_plain = _render_list(
                lines,
                index,
                sources,
                cited_urls,
            )
            number, inline, existing_nested = items[-1]
            items[-1] = (number, inline, existing_nested + nested)
            plain_items[-1] += "\n" + nested_plain
            continue
        if _ordered_marker(match.group(1)) != ordered:
            break
        inline = _inline(match.group(2), sources, cited_urls)
        marker_number = re.search(r"\d+", match.group(1))
        number = int(marker_number.group(0)) if marker_number else None
        numbers.append(number)
        marker = (
            f"{number}. "
            if ordered and marker_number
            else "- "
        )
        indentation = "  " * max(0, indent // 2)
        plain_items.append(
            f"{indentation}{marker}{plain_text(inline)}"
        )
        index += 1
        nested = ""
        nested_plain = ""
        if (
            index < len(lines)
            and _LIST_PATTERN.match(lines[index])
            and len(lines[index]) - len(lines[index].lstrip(" \t"))
            > base_indent
        ):
            nested, index, nested_plain = _render_list(
                lines,
                index,
                sources,
                cited_urls,
            )
            plain_items[-1] += "\n" + nested_plain
        items.append((number, inline, nested))

    continuous_from_one = (
        ordered
        and numbers
        and numbers[0] == 1
        and all(
            number == index
            for index, number in enumerate(numbers, 1)
        )
    )
    if ordered and not continuous_from_one:
        list_block = "".join(
            f"<p><b>{number}.</b> {inline}</p>{nested}"
            for number, inline, nested in items
        )
    else:
        tag = "ol" if ordered else "ul"
        list_block = (
            f"<{tag}>"
            + "".join(
                f"<li>{inline}{nested}</li>"
                for _, inline, nested in items
            )
            + f"</{tag}>"
        )
    return (
        list_block,
        index,
        "\n".join(plain_items),
    )


def _ordered_marker(marker):
    return marker[0].isdigit() or marker.lower().startswith("step")


def _sequential_steps(lines, streaming):
    text = " ".join(line.strip() for line in lines)
    parts = re.split(
        r"(?<=[.!?])\s+(?=(?:then|next|after that|finally|lastly)\b)",
        text,
        flags=re.IGNORECASE,
    )
    if len(parts) < 2:
        return ()
    markers = re.compile(
        r"^(?:first(?:ly)?|to begin|start by|then|next|after that|"
        r"finally|lastly)\b",
        re.IGNORECASE,
    )
    if not all(markers.match(part) for part in parts):
        return ()
    if streaming and not all(re.search(r"[.!?][\"”']?$", part) for part in parts):
        return ()
    return tuple(parts)


def _render_markdown(text, streaming=False, sources=None, intent=None):
    lines = text.splitlines()
    blocks = []
    index = 0
    cited_urls = set()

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
            closed = index < len(lines)
            if closed:
                index += 1
            if streaming and not closed:
                readable = "\n".join(code_lines)
                if readable:
                    blocks.append((
                        "paragraph",
                        f"<p>{escape(readable)}</p>",
                        (),
                    ))
                continue
            code = escape("\n".join(code_lines))
            if re.fullmatch(r"[A-Za-z0-9_+-]{1,32}", language):
                blocks.append((
                    "code",
                    f'<pre><code class="language-{language}">'
                    f"{code}</code></pre>",
                    (),
                    "\n".join(code_lines),
                ))
            else:
                blocks.append((
                    "code",
                    f"<pre><code>{code}</code></pre>",
                    (),
                    "\n".join(code_lines),
                ))
            continue

        if line.strip() == "$$":
            index += 1
            formula_lines = []
            while index < len(lines) and lines[index].strip() != "$$":
                formula_lines.append(lines[index])
                index += 1
            if index < len(lines):
                index += 1
            blocks.append((
                "paragraph",
                f"<p>{escape(chr(10).join(formula_lines))}</p>",
                (),
            ))
            continue

        heading = _HEADING_PATTERN.match(line)
        if heading:
            blocks.append((
                "heading",
                f"<p>{_inline(heading.group(2), sources, cited_urls)}</p>",
                (),
            ))
            index += 1
            continue

        if _RULE_PATTERN.match(line):
            index += 1
            continue

        if line.startswith(">"):
            quote_lines = []
            while index < len(lines) and lines[index].startswith(">"):
                quote_lines.append(
                    lines[index].lstrip()[1:].lstrip()
                )
                index += 1
            blocks.append((
                "paragraph",
                f"<p>{'<br/>'.join(_inline(item, sources, cited_urls) for item in quote_lines)}</p>",
                (),
            ))
            continue

        if _is_table(lines, index):
            table_start = index
            table, index, rows = _render_table(
                lines,
                index,
                streaming,
                sources,
                cited_urls,
            )
            table_closed = index < len(lines) or text.endswith("\n\n")
            if streaming and not table_closed:
                raw_table = "\n".join(lines[table_start:index])
                blocks.append((
                    "paragraph",
                    f"<p>{escape(raw_table)}</p>",
                    (),
                ))
                continue
            if table:
                kind = (
                    "table"
                    if rows
                    else "bullets"
                    if table.startswith("<ul>")
                    else "paragraph"
                )
                blocks.append((kind, table, rows))
            continue

        if _LIST_PATTERN.match(line):
            ordered = _ordered_marker(
                _LIST_PATTERN.match(line).group(1)
            )
            list_block, index, list_plain = _render_list(
                lines,
                index,
                sources,
                cited_urls,
            )
            kind = (
                "ordered_list"
                if ordered
                else "bullets"
            )
            blocks.append((kind, list_block, (), list_plain))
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
        steps = _sequential_steps(paragraph, streaming)
        if steps:
            blocks.append((
                "ordered_list",
                "<ol>"
                + "".join(
                    f"<li>{_inline(step, sources, cited_urls)}</li>"
                    for step in steps
                )
                + "</ol>",
                (),
            ))
            continue
        if len(paragraph) == 1 and _whole_bold(paragraph[0]) is not None:
            paragraph = [_whole_bold(paragraph[0])]
        kind = (
            "key_value_rows"
            if _is_key_value_rows(paragraph)
            else (
                "citation_references"
                if re.fullmatch(
                    r"(?:\s*\[\d+\]\s*)+",
                    "\n".join(paragraph),
                )
                else "paragraph"
            )
        )
        if kind == "key_value_rows":
            rendered_paragraph = "<br/>".join(
                f"<b>{_inline(_key_value(item)[0], sources, cited_urls)}:</b> "
                f"{_inline(_key_value(item)[1], sources, cited_urls)}"
                for item in paragraph
            )
        else:
            rendered_paragraph = "<br/>".join(
                _inline(item, sources, cited_urls) for item in paragraph
            )
        if _HTML_BLOCK_PATTERN.search(rendered_paragraph):
            blocks.append((kind, rendered_paragraph, ()))
        else:
            blocks.append((kind, f"<p>{rendered_paragraph}</p>", ()))

    return blocks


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
    masked_text = _mask_code_for_links(text)
    link = _UNFINISHED_LINK_PATTERN.search(masked_text)
    if link:
        text = text[:link.start()]
        masked_text = masked_text[:link.start()]
    trailing_url = re.search(
        r"https?://[^\s<>()]+$",
        masked_text.rstrip(),
    )
    if trailing_url:
        text = text[:trailing_url.start()]

    output = []
    open_markers = []
    inline_code = None
    fence = None
    lines = text.splitlines(keepends=True)

    def close_markers():
        nonlocal inline_code
        rendered = "".join(output)
        if inline_code is not None:
            marker_start = rendered.rfind(inline_code)
            if marker_start >= 0:
                rendered = (
                    rendered[:marker_start]
                    + rendered[marker_start + len(inline_code):]
                )
            inline_code = None
        for marker in reversed(open_markers):
            if marker == "||":
                rendered += marker
                continue
            marker_start = rendered.rfind(marker)
            if marker_start >= 0:
                rendered = (
                    rendered[:marker_start]
                    + rendered[marker_start + len(marker):]
                )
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


class _PlainTextExtractor(HTMLParser):
    BLOCK_TAGS = {
        "aside", "blockquote", "caption", "details", "footer", "h1", "h2",
        "h3", "h4", "h5", "h6", "hr", "li", "ol", "p", "pre", "table",
        "tr", "ul",
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.link_hrefs = []
        self.code_depth = 0
        self.lists = []

    def handle_starttag(self, tag, attrs):
        if tag in {"code", "pre"}:
            self.code_depth += 1
        if tag in {"ol", "ul"}:
            self.lists.append([tag, 0])
        if tag == "a":
            self.link_hrefs.append(dict(attrs).get("href"))
        if tag in {"td", "th"}:
            if self.parts and not self.parts[-1].endswith("\n"):
                self.parts.append(" | ")
        if tag in self.BLOCK_TAGS and tag != "li":
            self.parts.append("\n")
        if tag == "li" and self.lists:
            current = self.lists[-1]
            indentation = "  " * (len(self.lists) - 1)
            if current[0] == "ol":
                current[1] += 1
                self.parts.append(f"{indentation}{current[1]}. ")
            else:
                self.parts.append(f"{indentation}- ")

    def handle_startendtag(self, tag, attrs):
        if tag in self.BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "a":
            href = self.link_hrefs.pop() if self.link_hrefs else None
            if href:
                self.parts.append(f" ({href})")
        if tag in {"code", "pre"}:
            self.code_depth = max(0, self.code_depth - 1)
        if tag in {"ol", "ul"} and self.lists:
            self.lists.pop()
        if tag in self.BLOCK_TAGS and not (
            tag in {"ol", "ul"} and self.lists
        ) and not (
            tag == "li"
            and self.parts
            and self.parts[-1].endswith("\n")
        ):
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(
            data if self.code_depth else clean_user_text(data)
        )


def plain_text(text):
    extractor = _PlainTextExtractor()
    extractor.feed(text)
    extractor.close()
    return re.sub(r"\n{3,}", "\n\n", "".join(extractor.parts)).strip()


@dataclass(frozen=True)
class LayoutDecision:
    layout: str
    reason: str


def _table_headers(table):
    if not table.rows:
        return ()
    return tuple(plain_text(cell).strip() for cell in table.rows[0])


def _comparison_table_fits(table):
    rows = table.rows
    if len(rows) < 2:
        return False
    headers = rows[0]
    if not 2 <= len(headers) <= 3:
        return False
    if not all(_table_headers(table)):
        return False
    widths = []
    for row in rows:
        if len(row) != len(headers):
            return False
        for cell in row:
            width = len(plain_text(cell))
            if width > 56:
                return False
            widths.append(width)
    return max(widths or [0]) <= 56


def _is_dated_news_roundup(block):
    items = block.plain.splitlines()
    return (
        len(items) >= 2
        and all(
            _NEWS_DATE.search(item) and re.search(r"\[\d+\]", item)
            for item in items
        )
    )


def _shape_layout(plan, blocks):
    table = next((block for block in blocks if block.kind == "table"), None)
    if table is not None:
        if _comparison_table_fits(table):
            return LayoutDecision(
                "table",
                (
                    "shared_criteria"
                    if plan.intent == "comparison"
                    else "recognized_table"
                ),
            )
        return LayoutDecision(
            "labeled_rows",
            (
                "comparison_details_uneven"
                if plan.intent == "comparison"
                else "recognized_table_too_wide"
            ),
        )

    if any(block.kind == "ordered_list" for block in blocks):
        return LayoutDecision("steps", "recognized_numbered_actions")

    if any(block.kind == "code" for block in blocks):
        if plan.intent in {"explanation", "debugging"}:
            return LayoutDecision("debugging", "cause_then_fenced_fix")
        return LayoutDecision("code_first", "recognized_fenced_code")

    if plan.intent == "news" and any(
        block.kind == "bullets" and _is_dated_news_roundup(block)
        for block in blocks
    ):
        return LayoutDecision("news", "dated_cited_items")

    if (
        len(blocks) == 1
        and blocks[0].kind in {"paragraph", "heading"}
    ):
        if plan.intent == "explanation":
            return LayoutDecision("explanation", "answer_first_prose")
        return LayoutDecision("plain", "single_readable_reply")

    if not blocks:
        return LayoutDecision("plain", "empty_answer")
    return LayoutDecision("explanation", "distinct_points_or_blocks")


def _reference_kinds(reference):
    if reference is None:
        return set()
    return {
        parsed_block[0]
        for parsed_block in _render_markdown(reference.text)
    }


def _layout_for_plan(plan, blocks):
    table = next((block for block in blocks if block.kind == "table"), None)
    ordered = any(block.kind == "ordered_list" for block in blocks)
    bullets = any(block.kind == "bullets" for block in blocks)
    code = any(block.kind == "code" for block in blocks)
    reference_kinds = (
        _reference_kinds(plan.reference) if plan.revision else set()
    )
    converted_table = any(
        block.kind == "key_value_rows" and block.rows
        for block in blocks
    )

    if plan.requested == "table" and table is not None:
        return LayoutDecision(
            "table",
            (
                "revision_preserved_structure"
                if plan.revision
                else "explicit_table_request"
            ),
        )
    if (
        plan.revision
        and plan.requested is None
        and table is not None
        and "table" in reference_kinds
    ):
        return LayoutDecision("table", "revision_preserved_structure")
    if plan.requested == "plain":
        return LayoutDecision(
            "plain" if len(blocks) <= 1 else "explanation",
            "explicit_plain_request",
        )
    if converted_table:
        reason = (
            "explicit_plain_request"
            if plan.requested == "plain"
            else "explicit_no_table"
            if not plan.allow_table
            else "explicit_table_empty_header"
            if plan.requested == "table"
            else "comparison_details_uneven"
        )
        return LayoutDecision("labeled_rows", reason)
    if plan.requested == "steps" and ordered:
        return LayoutDecision("steps", "explicit_steps_request")
    if plan.requested == "bullets" and bullets:
        return LayoutDecision("explanation", "explicit_bullets_request")
    if plan.requested == "code" and code:
        return LayoutDecision("code_first", "explicit_code_request")
    if plan.requested == "table" and table is None:
        decision = _shape_layout(plan, blocks)
        return LayoutDecision(
            decision.layout,
            f"requested_table_not_recognized_{decision.reason}",
        )
    if plan.intent == "comparison" and table is not None:
        if _comparison_table_fits(table):
            return LayoutDecision("table", "shared_criteria")
        return LayoutDecision("labeled_rows", "comparison_details_uneven")
    if (
        plan.intent == "comparison"
        and not plan.allow_table
        and any(
            block.kind in {"key_value_rows", "heading"}
            for block in blocks
        )
    ):
        return LayoutDecision("labeled_rows", "explicit_no_table")

    decision = _shape_layout(plan, blocks)
    if plan.revision:
        preserved = bool(
            {block.kind for block in blocks}
            & reference_kinds
            & {"table", "ordered_list", "bullets", "code"}
        )
        return LayoutDecision(
            decision.layout,
            (
                "revision_preserved_structure"
                if preserved
                else "revision_answer_shape"
            ),
        )
    return decision


def labeled_table_html(table):
    rows = re.findall(r"<tr>(.*?)</tr>", table.rich)
    if len(rows) < 2:
        return table.rich
    headers = re.findall(r"<th>(.*?)</th>", rows[0])
    first_header = re.sub(r"<[^>]+>", "", headers[0]).strip().lower()

    if first_header in {"alternative", "choice", "option", "product"}:
        parsed_rows = []
        for row in rows[1:]:
            values = re.findall(r"<td>(.*?)</td>", row)
            if len(values) != len(headers):
                return table.rich
            parsed_rows.append(values)
        criteria = []
        for column, header in enumerate(headers[1:], 1):
            if not re.sub(r"<[^>]+>", "", header).strip():
                continue
            paired_values = [
                (
                    f"<b>{values[0]}:</b> {values[column]}"
                    if re.sub(r"<[^>]+>", "", values[0]).strip()
                    else values[column]
                )
                for values in parsed_rows
            ]
            criteria.append(
                f"<p><b>{header}</b>"
                + (
                    f"<br/>{'<br/>'.join(paired_values)}"
                    if paired_values
                    else ""
                )
                + "</p>"
            )
        return "".join(criteria)

    output = []
    for row in rows[1:]:
        values = re.findall(r"<td>(.*?)</td>", row)
        if len(values) != len(headers):
            return table.rich
        if not first_header or first_header in {
            "criterion", "feature", "property", "aspect",
        }:
            fields = [
                f"<b>{header}:</b> {value}"
                for header, value in zip(headers[1:], values[1:])
                if re.sub(r"<[^>]+>", "", header).strip()
            ]
            label = f"<b>{values[0]}</b>"
            output.append(
                f"<p>{label}"
                + (f"<br/>{'<br/>'.join(fields)}" if fields else "")
                + "</p>"
            )
            continue
        fields = [
            f"<b>{header}:</b> {value}"
            for header, value in zip(headers, values)
            if re.sub(r"<[^>]+>", "", header).strip()
        ]
        output.append(f"<p>{'<br/>'.join(fields)}</p>")
    return "".join(output)


def _option_label(line):
    raw = line.strip()
    if not raw:
        return None
    raw = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", raw).strip()
    bold = _whole_bold(raw)
    if bold and len(bold) <= 48:
        return bold.strip()
    heading = _HEADING_PATTERN.match(raw)
    if heading and len(heading.group(2)) <= 48:
        return heading.group(2).strip()
    colon = re.fullmatch(r"([^:|]{1,48}):", raw)
    if colon:
        return colon.group(1).strip()
    if (
        len(raw) <= 24
        and not re.search(r"[.!?|]", raw)
        and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 ._+/-]*", raw)
    ):
        return raw
    return None


def _key_value_line(line):
    raw = line.strip()
    if not raw:
        return None
    raw = re.sub(r"^(?:[-*+]\s+|\d+[.)]\s+)", "", raw).strip()
    match = re.match(
        r"^(?:\*\*|__)?([^:\n]{1,40}?)(?:\*\*|__)?\s*:\s*(.+?)\s*$",
        raw,
    )
    if not match:
        return None
    key, value = match.groups()
    key = key.strip()
    value = value.strip()
    if not key or not value or re.fullmatch(r"https?", key, re.IGNORECASE):
        return None
    return key, value


def _parse_stacked_groups(lines):
    groups = []
    index = 0
    while index < len(lines):
        label = _option_label(lines[index])
        if label is None or _key_value_line(lines[index]) is not None:
            index += 1
            continue
        start = index
        index += 1
        pairs = []
        while index < len(lines) and lines[index].strip():
            pair = _key_value_line(lines[index])
            if pair is None:
                pairs = []
                break
            pairs.append(pair)
            index += 1
        if len(pairs) >= 2:
            groups.append((label, pairs, start, index))
        else:
            index = start + 1
    return groups


def _group_runs(groups, lines):
    runs = []
    current = []
    for group in groups:
        if current:
            gap = lines[current[-1][3]:group[2]]
            if any(line.strip() for line in gap):
                runs.append(current)
                current = []
        current.append(group)
    if current:
        runs.append(current)
    return runs


def _shared_group_keys(run):
    labels = [group[0].casefold() for group in run]
    if len(set(labels)) != len(labels):
        return None
    keys = [key.casefold() for key, _ in run[0][1]]
    if len(set(keys)) != len(keys):
        return None
    for group in run[1:]:
        if [key.casefold() for key, _ in group[1]] != keys:
            return None
    return keys


def _stacked_table_lines(run, keys):
    labels = [group[0] for group in run]
    if any("|" in label for label in labels):
        return None
    rows = []
    for key in run[0][1]:
        criterion = key[0]
        values = []
        for group in run:
            mapping = {
                item_key.casefold(): item_value
                for item_key, item_value in group[1]
            }
            value = mapping.get(criterion.casefold())
            if value is None or "|" in value:
                return None
            values.append(value)
        if "|" in criterion:
            return None
        rows.append([criterion, *values])
    table = [
        "| Criterion | " + " | ".join(labels) + " |",
        "| --- | " + " | ".join("---" for _ in labels) + " |",
    ]
    table.extend(
        "| " + " | ".join(row) + " |"
        for row in rows
    )
    return table


def _recover_stacked_table(text, plan):
    if (
        not text.strip()
        or not plan.allow_table
        or (
            plan.requested != "table"
            and plan.intent != "comparison"
        )
    ):
        return text
    lines = text.splitlines()
    if any(_is_table(lines, index) for index in range(len(lines))):
        return text

    replacements = {}
    for run in _group_runs(_parse_stacked_groups(lines), lines):
        if len(run) < 2:
            continue
        keys = _shared_group_keys(run)
        if keys is None:
            continue
        table = _stacked_table_lines(run, keys)
        if table is None:
            continue
        replacements[run[0][2]] = (run[-1][3], table)
        logger.info(
            "Answer structure recovered "
            "(kind=table, reason=repeated_criteria)."
        )
    if not replacements:
        return text

    output = []
    index = 0
    while index < len(lines):
        replacement = replacements.get(index)
        if replacement is not None:
            end, table = replacement
            output.extend(table)
            index = end
            continue
        output.append(lines[index])
        index += 1
    return "\n".join(output)


def _looks_like_code(lines):
    meaningful = [line for line in lines if line.strip()]
    if len(meaningful) < 2:
        return False
    signals = sum(
        1
        for line in meaningful
        if _CODE_INDICATOR.match(line) or _CODE_SYNTAX.search(line)
    )
    return signals >= 2 and signals * 2 >= len(meaningful)


def _code_language(lines):
    text = "\n".join(lines)
    if re.search(
        r"(?m)^\s*(?:import|from|def|class|print)\b|^#!.*python",
        text,
    ):
        return "python"
    if re.search(
        r"(?mi)^\s*(?:select|create|insert|update|delete|from|where)\b",
        text,
    ):
        return "sql"
    if re.search(r"(?m)^\s*(?:const|let|var|function)\b", text):
        return "javascript"
    if re.search(
        r"(?m)^\s*(?:curl|pip|python -m|npm|git|cd|mkdir|export|source)\b",
        text,
    ):
        return "bash"
    return ""


def _recover_indented_code(text):
    lines = text.splitlines()
    output = []
    index = 0
    fenced = False
    while index < len(lines):
        line = lines[index]
        if _FENCE_PATTERN.match(line):
            fenced = not fenced
            output.append(line)
            index += 1
            continue
        if (
            fenced
            or not line.strip()
            or not line.startswith(("    ", "\t"))
        ):
            output.append(line)
            index += 1
            continue

        raw_block = []
        while index < len(lines) and (
            not lines[index].strip()
            or lines[index].startswith(("    ", "\t"))
        ):
            raw_block.append(lines[index])
            index += 1
        trimmed = list(raw_block)
        while trimmed and not trimmed[0].strip():
            trimmed.pop(0)
        while trimmed and not trimmed[-1].strip():
            trimmed.pop()
        if not trimmed:
            output.extend(raw_block)
            continue
        indent = min(
            len(item) - len(item.lstrip(" \t"))
            for item in trimmed
            if item.strip()
        )
        dedented = [
            item[indent:] if item.strip() else ""
            for item in trimmed
        ]
        if not _looks_like_code(dedented):
            output.extend(raw_block)
            continue
        language = _code_language(dedented)
        output.append(f"```{language}")
        output.extend(dedented)
        output.append("```")
        logger.info(
            "Answer structure recovered "
            "(kind=code, reason=indented_code)."
        )
    return "\n".join(output)


def _recover_structures(text, plan):
    if plan.requested == "plain":
        return text
    text = _recover_stacked_table(text, plan)
    return _recover_indented_code(text)


def _typed_blocks(parsed):
    blocks = []
    emphasize_headings = len(parsed) > 1
    for parsed_block in parsed:
        kind, rich, rows = parsed_block[:3]
        if kind == "heading" and emphasize_headings:
            rich = f"<p><b>{rich[3:-4]}</b></p>"
        if not rich:
            continue
        block_plain = (
            parsed_block[3]
            if len(parsed_block) > 3
            else plain_text(rich)
        )
        if block_plain or kind == "code":
            blocks.append(AnswerBlock(kind, rich, block_plain, rows))
    return blocks


def _clearly_ordered(block):
    items = []
    for line in block.plain.splitlines():
        if not line.strip() or line.startswith(("  ", "\t")):
            continue
        text = re.sub(r"^\s*[-*+]\s+", "", line).strip()
        if text:
            items.append(text)
    return (
        len(items) >= 2
        and all(_IMPERATIVE_STEP.match(item) for item in items)
    )


def _bullets_to_steps(block):
    rich = block.rich.replace("<ul>", "<ol>", 1)
    closing = rich.rfind("</ul>")
    if closing >= 0:
        rich = rich[:closing] + "</ol>" + rich[closing + len("</ul>"):]
    lines = block.plain.splitlines()
    number = 0
    for index, line in enumerate(lines):
        if line.startswith(("  ", "\t")):
            continue
        match = re.match(r"^\s*[-*+]\s+(.+)$", line)
        if match:
            number += 1
            lines[index] = f"{number}. {match.group(1)}"
    return AnswerBlock(
        "ordered_list",
        rich,
        "\n".join(lines),
        block.rows,
    )


def _apply_plan(blocks, plan):
    reference_kinds = (
        _reference_kinds(plan.reference) if plan.revision else set()
    )
    preserve_table = (
        plan.revision
        and plan.requested is None
        and plan.allow_table
        and "table" in reference_kinds
    )
    transformed = []
    for block in blocks:
        if block.kind == "table":
            keep_native = (
                (
                    plan.requested == "table"
                    and all(_table_headers(block))
                )
                or (
                    plan.allow_table
                    and plan.requested != "plain"
                    and _comparison_table_fits(block)
                )
                or (
                    preserve_table
                    and all(_table_headers(block))
                )
            )
            if keep_native:
                transformed.append(block)
                continue
            reason = (
                "explicit_plain_request"
                if plan.requested == "plain"
                else "explicit_no_table"
                if not plan.allow_table
                else "explicit_table_empty_header"
                if plan.requested == "table"
                else "comparison_details_uneven"
            )
            logger.info(
                "Answer block transformed "
                "(kind=table, reason=%s, action=labeled_sections).",
                reason,
            )
            transformed.append(
                AnswerBlock(
                    "key_value_rows",
                    labeled_table_html(block),
                    block.plain,
                    block.rows,
                )
            )
            continue
        if (
            block.kind == "bullets"
            and plan.intent == "instructions"
            and (not plan.revision or plan.requested == "steps")
            and _clearly_ordered(block)
        ):
            logger.info(
                "Answer block transformed "
                "(kind=bullets, reason=ordered_actions, action=numbered_steps)."
            )
            transformed.append(_bullets_to_steps(block))
            continue
        transformed.append(block)
    return transformed


def _source_body(block):
    text = block.plain.strip()
    if not text:
        return False
    lines = [line for line in text.splitlines() if line.strip()]
    return bool(lines) and all(
        re.search(r"\[\d+\]", line) or "http://" in line or "https://" in line
        for line in lines
    )


def _strip_sources_section(blocks, sources):
    if not sources:
        return blocks
    stripped = []
    index = 0
    while index < len(blocks):
        block = blocks[index]
        if _SOURCES_SECTION.match(block.plain):
            logger.info(
                "Answer block removed "
                "(kind=%s, reason=duplicate_sources_section).",
                block.kind,
            )
            index += 1
            continue
        if (
            _SOURCES_LABEL.match(block.plain)
            and index + 1 < len(blocks)
            and _source_body(blocks[index + 1])
        ):
            logger.info(
                "Answer block removed "
                "(kind=%s, reason=duplicate_sources_section).",
                block.kind,
            )
            index += 2
            continue
        stripped.append(block)
        index += 1
    return stripped


def normalize_answer(text, plan=None, sources=None, streaming=False):
    if plan is None:
        plan = choose_format(None)
    if not isinstance(text, str):
        text = str(text or "")
    if streaming:
        text = _streaming_source(text)
    else:
        text = _recover_structures(text, plan)
    safe_sources = _validated_sources(sources)
    parsed = _render_markdown(
        text,
        streaming=streaming,
        sources=safe_sources,
        intent=plan.intent,
    )
    blocks = _apply_plan(_typed_blocks(parsed), plan)
    blocks = _strip_sources_section(blocks, safe_sources)
    decision = _layout_for_plan(plan, blocks)
    return RenderedAnswer(
        tuple(blocks),
        decision.layout,
        decision.reason,
        plan,
    )


def render_answer(
    text,
    intent=None,
    sources=None,
    streaming=False,
    request=None,
    previous_answer=None,
    plan=None,
):
    if plan is None:
        reference = (
            ReferenceAnswer(str(previous_answer), "history")
            if previous_answer
            else None
        )
        plan = choose_format(
            request,
            reference=reference,
            known_intent=intent,
        )
    return normalize_answer(
        text,
        plan=plan,
        sources=sources,
        streaming=streaming,
    )


def format_answer(
    text,
    streaming=False,
    intent=None,
    sources=None,
    request=None,
    previous_answer=None,
    plan=None,
):
    return render_answer(
        text,
        intent=intent,
        sources=sources,
        streaming=streaming,
        request=request,
        previous_answer=previous_answer,
        plan=plan,
    ).rich
