"""Telegram Rich Message capability data and concise model guidance.

The registry is intentionally code, rather than a prose-only prompt. Telegram's
machine-readable Bot API reference remains the source of truth; this module
records what that schema means for Tard's renderer and delivery path.
"""

from __future__ import annotations

import re
import unicodedata


BOT_API_VERSION = "10.5"
VERIFIED_DATE = "2026-12-15"
SCHEMA_SOURCES = {
    "api_markdown": "https://core.telegram.org/bots/api.md",
    "rich_messages": "https://core.telegram.org/bots/api/rich-messages.md",
    "api_changelog": "https://core.telegram.org/bots/api-changelog.md",
    "widgets": "https://core.telegram.org/bots/widgets.md",
}

RICH_LIMITS = {
    "text_characters": 32768,
    "blocks": 500,
    "nesting_depth": 16,
    "media_attachments": 50,
    "table_columns": 20,
    "buttons_per_row": 8,
    "callback_data_bytes": (1, 64),
    "media_reference_id_characters": (1, 64),
    "heading_size": (1, 6),
    "map_zoom": (0, 24),
}

RICH_TEXT_TYPES = (
    "bold", "italic", "underline", "strikethrough", "spoiler",
    "date_time", "text_mention", "subscript", "superscript", "marked",
    "code", "custom_emoji", "mathematical_expression", "url",
    "email_address", "phone_number", "bank_card_number", "ton_address",
    "mention", "hashtag", "cashtag", "bot_command", "button", "anchor",
    "anchor_link", "reference", "reference_link",
)

RICH_BLOCK_TYPES = (
    "paragraph", "heading", "pre", "footer", "divider",
    "mathematical_expression", "anchor", "list", "blockquote",
    "expandable_blockquote", "pullquote", "collage", "slideshow", "table",
    "details", "map", "buttons", "animation", "audio", "document",
    "photo", "video", "voice_note", "thinking",
)

INPUT_RICH_BLOCK_TYPES = RICH_BLOCK_TYPES

RICH_HTML_ATTRIBUTES = {
    "a": {"href", "name"},
    "code": {"class"},
    "tg-emoji": {"emoji-id"},
    "tg-time": {"unix", "format"},
    "ol": {"start", "type", "reversed"},
    "li": {"value", "type"},
    "input": {"type", "checked"},
    "blockquote": {"expandable"},
    "img": {"src", "alt", "tg-spoiler"},
    "video": {"src", "tg-spoiler"},
    "audio": {"src", "tg-spoiler"},
    "tg-document": {"src"},
    "tg-map": {"lat", "long", "zoom"},
    "table": {"bordered", "striped", "compact"},
    "td": {"colspan", "rowspan", "align", "valign"},
    "th": {"colspan", "rowspan", "align", "valign"},
    "details": {"open"},
    "tg-reference": {"name"},
    "tg-button": {
        "type", "style", "url", "data", "text", "query",
        "forward-text", "request-write-access", "allow-user-chats",
        "allow-bot-chats", "allow-group-chats", "allow-channel-chats",
    },
    "tg-button-row": {"align"},
}

RICH_HTML_TAGS = frozenset({
    "a", "b", "strong", "i", "em", "u", "ins", "s", "strike", "del",
    "code", "pre", "mark", "sub", "sup", "tg-spoiler", "tg-reference",
    "tg-emoji", "tg-time", "tg-math", "tg-math-block", "h1", "h2", "h3",
    "h4", "h5", "h6", "p", "br", "footer", "hr", "ul", "ol", "li",
    "input", "blockquote", "aside", "cite", "img", "video", "audio",
    "tg-document", "figure", "figcaption", "tg-map", "tg-collage",
    "tg-slideshow", "table", "caption", "tr", "th", "td", "details",
    "summary", "tg-button", "tg-button-row", "tg-thinking",
})

RICH_MARKDOWN_FEATURES = (
    "bold", "italic", "strikethrough", "mark", "spoiler", "inline_code",
    "links", "user_mentions", "custom_emoji", "date_time", "headings",
    "paragraphs", "fenced_code", "dividers", "unordered_lists",
    "ordered_lists", "task_lists", "blockquotes", "media_blocks", "tables",
    "footnotes", "inline_math", "display_math", "details", "collages",
    "slideshows",
)

CAPABILITY_REGISTRY = {
    "schema": {
        "bot_api_version": BOT_API_VERSION,
        "verified_date": VERIFIED_DATE,
        "sources": SCHEMA_SOURCES,
    },
    "limits": RICH_LIMITS,
    "representations": {
        "markdown": {"telegram": True, "tard": "implemented"},
        "html": {"telegram": True, "tard": "implemented"},
        "blocks": {
            "telegram": True,
            "tard": "schema_registered; generated as validated HTML",
        },
        "media": {"telegram": True, "tard": "restricted; no media resolver"},
        "is_rtl": {"telegram": True, "tard": "implemented by text direction detection"},
        "skip_entity_detection": {
            "telegram": True,
            "tard": "optional transport payload flag; false by default",
        },
    },
    "rich_text_types": RICH_TEXT_TYPES,
    "rich_text_plain_forms": ("string", "array"),
    "input_rich_block_types": INPUT_RICH_BLOCK_TYPES,
    "rich_block_types": RICH_BLOCK_TYPES,
    "draft_only_blocks": ("thinking",),
    "html": {
        "tags": tuple(sorted(RICH_HTML_TAGS)),
        "attributes": {key: tuple(sorted(value)) for key, value in RICH_HTML_ATTRIBUTES.items()},
        "named_entities": (
            "lt", "gt", "amp", "quot", "apos", "nbsp", "hellip",
            "mdash", "ndash", "lsquo", "rsquo", "ldquo", "rdquo",
        ),
        "draft_only_tags": ("tg-thinking",),
    },
    "validation_rules": {
        "input_representation": "exactly one of markdown, html, or blocks",
        "date_time_format": r"^(?:r|w?[dD]?[tT]?)$",
        "ordered_list_types": ("1", "a", "A", "i", "I"),
        "table_horizontal_alignment": ("left", "center", "right"),
        "table_vertical_alignment": ("top", "middle", "bottom"),
        "button_styles": ("danger", "success", "primary", "link"),
        "button_actions": (
            "url", "callback_data", "web_app", "login_url", "switch_inline_query",
            "switch_inline_query_current_chat", "switch_inline_query_chosen_chat",
            "copy_text", "disabled",
        ),
        "implemented_button_actions": ("url", "copy_text", "disabled"),
        "callback_data_bytes": RICH_LIMITS["callback_data_bytes"],
        "media_reference_id_pattern": r"^[A-Za-z0-9_-]{1,64}$",
        "public_media_url_schemes": ("http", "https"),
        "custom_emoji": "verify via getCustomEmojiStickers; otherwise use alternative text",
        "map_coordinates": {"latitude": (-90, 90), "longitude": (-180, 180)},
        "anchors": "unique names; every #link target must exist",
        "tables": "inline cell content only; row and colspan dimensions must fit 20 columns",
        "named_html_entities": (
            "lt", "gt", "amp", "quot", "apos", "nbsp", "hellip", "mdash",
            "ndash", "lsquo", "rsquo", "ldquo", "rdquo",
        ),
    },
    "methods": {
        "sendRichMessage": {"telegram": True, "tard": "implemented"},
        "sendRichMessageDraft": {
            "telegram": True,
            "tard": "implemented for private chats with stop handling",
        },
        "getCustomEmojiStickers": {
            "telegram": True,
            "tard": "on-demand verification before delivery",
        },
        "sendWidget": {
            "telegram": True,
            "tard": "unavailable; kept separate from core renderer",
            "restriction": "production supports private chats only",
        },
    },
    "widgets": {
        "implemented": False,
        "production_chat_types": ("private",),
        "html_bytes": 32768,
        "compressed_bytes": 4096,
        "request_bytes": 64,
        "isolated_from_rich_messages": True,
    },
    "components": {
        "inline_text": "implemented",
        "date_time": "implemented",
        "headings_lists_quotes_details": "implemented",
        "tables": "implemented with dimension validation",
        "math": "implemented as raw LaTeX markup; Telegram rendering not live-verified",
        "anchors_references": "implemented with local target validation",
        "custom_emoji": "implemented with API verification and text fallback",
        "media_uploads": "restricted; no trusted media-selection resolver",
        "maps": "schema-validated; generation requires verified coordinates",
        "collages_slideshows": "schema-validated; generation requires trusted media",
        "buttons": "URL and copy only; callback and authentication actions disabled",
        "widgets": "unavailable; separate API and production restrictions apply",
    },
    "verification": {
        "unit_tests": "covered by repository regression suite; 204 passed locally",
        "live_telegram": "not_performed",
    },
}


_CODE_INTENT = re.compile(r"\b(?:code|program|script|function|api|install|command|terminal|bug)\b", re.I)
_COMPARE_INTENT = re.compile(r"\b(?:compare|comparison|versus|vs\.?|difference|benchmark|options?)\b", re.I)
_MATH_INTENT = re.compile(r"\b(?:equation|calculate|derivative|integral|formula|math|solve)\b|[=^_{}\\]", re.I)
_DETAIL_INTENT = re.compile(r"\b(?:explain|steps|guide|troubleshoot|research|report|detailed|why)\b", re.I)
_SEARCH_INTENT = re.compile(
    r"\b(?:latest|current(?:ly)?|recent(?:ly)?|today|news|headlines?|price|prices|cost|weather|"
    r"forecast|score|scores|standing|standings|fixture|fixtures|schedule|market(?:\s*cap)?|"
    r"crypto|coin|token|stock|exchange\s+rate|release|update|updates|search|look up|find|verify|"
    r"fact[ -]?check|who is|what happened|trending|breaking|arxiv|papers?)\b",
    re.I,
)


def presentation_guidance(text: str, chat_type: str = "private", *, search_intent: str | None = None) -> str:
    """Return a small Telegram-specific rendering guide for this request."""
    body = (text or "").strip()
    details = []
    if _CODE_INTENT.search(body):
        details.append(
            "For code, preserve exact literals and indentation. Use inline code for identifiers "
            "and fenced blocks with a language only for multiline code. Use :::warning for gotchas."
        )
    if _COMPARE_INTENT.search(body) or search_intent == "comparison":
        details.append(
            "For a useful comparison, state the recommendation first and use a compact native "
            "Markdown table only when rows share the same criteria. Wrap styled comparison tables "
            "in :::table bordered striped compact Caption ... ::: when a caption helps."
        )
    if _MATH_INTENT.search(body):
        details.append(
            "For real mathematics, use inline $...$ or display $$...$$ LaTeX, and ~sub~ or ^sup^ "
            "for concise chemical or unit notation. Keep formulas raw inside delimiters; do not "
            "invent numeric timestamps or coordinates."
        )
    if _DETAIL_INTENT.search(body):
        details.append(
            "For a longer explanation, use semantic headings, ordered steps, :::note or :::tip "
            "callouts for key takeaways, and :::details blocks for secondary depth. Keep the direct "
            "answer visible first."
        )
    if search_intent == "market":
        details.append(
            "Market/price layout: lead with the live price wrapped in ==...==, show a compact table "
            "of Price, 24h Change, Market Cap, and Volume/Range when supplied, and add a short "
            ":::footer with the recency timestamp (no URLs)."
        )
    elif search_intent == "sports":
        details.append(
            "Sports layout: for standings use a clean native Markdown table (Pos, Team, GP/W/D/L/GD/Pts) "
            "with all supplied teams; for fixtures use a compact table of Date (UTC), Fixture, and "
            "Competition plus **bold** headline bullets for key team news."
        )
    if search_intent or _SEARCH_INTENT.search(body):
        details.append(
            "Web result layout: lead with the answer, use **bold** headline bullets for roundups, "
            "compact tables (<=4 cols, inline cells only) for comparisons/specs/scores/forecasts, "
            "==mark== for key numbers or dates, :::note/:::warning for caveats or conflicts, "
            ":::details for depth, and :::footer for a recency note without URLs."
        )
    room = "private chat" if chat_type == "private" else "group chat"
    guide = (
        f"Telegram rich ({room}, 32k chars/500 blocks/16 depth): keep simple chat plain. "
        "Inline: **bold**, ++underline++, ~~strike~~, ==mark==, ~sub~, ^sup^, ||spoiler||, `code`, $math$. "
        "Blocks: # headings, lists/- [x] tasks, Term+: Def, > quote, :::quote Author, :::expandable, "
        ":::aside Author (centered pull quote), :::note/:::tip/:::warning (callout), "
        ":::details [open] Title, :::table bordered striped compact Caption (or Table: Caption), "
        "fenced code, $$math$$, :::footer. No raw HTML, URLs, buttons, media, emoji, italics, "
        "or invented emoji IDs/timestamps."
    )
    if details:
        guide += " " + " ".join(details)
    return guide


def is_rtl_text(text: str) -> bool:
    """True when strong right-to-left characters dominate visible text."""
    rtl = 0
    ltr = 0
    for char in text:
        direction = unicodedata.bidirectional(char)
        if direction in {"R", "AL"}:
            rtl += 1
        elif direction == "L":
            ltr += 1
    return rtl > 0 and rtl >= ltr
