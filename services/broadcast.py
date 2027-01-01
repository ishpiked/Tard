"""Split an owner instruction into the original message and an explicit recipient scope."""
import re


_VERB = re.compile(
    r"^(/?broadcast|announce|send (?:out )?(?:a |the )?broadcast|make an announcement|send|post|share)"
    r"(?=$|[\s:：,.!?])", re.I,
)
_TARGET = (
    r"(?:(?:only|just)\s+)?(?:(?:to|in|into|across|for|with)\s+)?(?:(?:only|just)\s+)?"
    r"(?:(?P<quantifier>all(?:\s+of)?|each|every)\s+)?(?:(?:the|my|your|our)\s+)?"
    r"(?:(?P<group>group(?:\s+chat)?s?|gcs?)|(?P<user>(?:private\s+)?users?|private\s+chats?|dms?|subscribers?)"
    r"|(?P<all>everyone|everybody|chats?|all|both))"
    r"(?:\s+only)?"
)
_PREFIX = re.compile(_TARGET + r"(?=$|[\s:：,.!?])", re.I)
_SUFFIX = re.compile(r"(?:^|\s)(?=(?:only |just )?(?:to|in|into|across|for|with)\s)" + _TARGET
                     + r"(?:\s+(?:please|pls|plz|now|instead))?[.?!]*$", re.I)
_REFERENCE = re.compile(r"(?:this|that|it)(?: message| text| post)?(?=$|[\s:：,.!?])", re.I)
_LABEL = re.compile(r"(?:(?:a |the )?(?:message|text|announcement) (?:saying|that says)|saying|say)\s+", re.I)
_RESTRICTION = re.compile(
    r"^(?:[@#-]|\d+\b|(?:except|excluding|without|but|not|only|and|or|apart|other than|with|from|where|"
    r"who|that|in|on|called|named|id|starting with|outside|matching)\b)", re.I,
)
_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "«": "»"}


def _scope(match):
    # A reference to a single chat is not permission to address the entire category.
    noun = match["group"] or match["user"] or match["all"]
    if not match["quantifier"] and not noun.lower().endswith("s") and noun.lower() not in {
            "everyone", "everybody", "all", "both"}:
        return None
    return "groups" if match["group"] else "users" if match["user"] else "all"


def audience(text):
    """An audience correction replaces the recipient snapshot and needs a new preview."""
    text = " ".join(text.casefold().split()).strip(" .?!")
    text = re.sub(r"^(?:(?:no,|nah,|actually|sorry|instead|please|i mean|i meant)[, ]+)+", "", text)
    text = re.sub(r"^(?:(?:only |just )?send (?:it |this |that )?|change (?:it|the audience|audience) to |"
                  r"switch to |make it |do )", "", text)
    text = re.sub(r"(?:,? (?:instead|please|pls|plz))+$", "", text)
    text = re.sub(r" (?:that )?(?:you are|you're|ur|u r) in$", "", text)
    match = _PREFIX.fullmatch(text)
    return _scope(match) if match else None


def control(text):
    """Short replies only have a meaning while handling a particular broadcast."""
    text = " ".join(text.casefold().replace("’", "'").split()).strip(" !?.")
    text = re.sub(r"^(?:(?:hey|yo|tard|bro|please|pls|can you|could you|can u|wait|no|actually)[, ]+)+", "", text)
    text = re.sub(r"(?:,? (?:please|pls|plz|bro|now|right now|rn))+$", "", text)
    if re.fullmatch(r"(?:stop|cancel|abort|halt|kill|end)(?: sending)?(?: (?:it|this|that|"
                    r"(?:(?:the|my|this|that) )?(?:broadcast|announcement|delivery)))?|"
                    r"(?:don't|dont|do not) send(?: it| that| anything)?|never ?mind|call it off", text):
        return "stop"
    if re.fullmatch(r"(?:status|progress|update|how far|how many (?:sent|left|delivered)(?: so far)?|"
                    r"how many (?:chats|groups|users) (?:got it|received it|are left)|"
                    r"did (?:it send|you send (?:it|that))|is it (?:done|sent|finished)|how's it going)", text):
        return "status"
    return None


def _quoted(text):
    close = _QUOTES.get(text[:1])
    if close and (end := text.rfind(close)) > 0:
        return text[1:end], text[end + 1:].strip(" ,.!?")
    return None


def literal(text):
    """Remove a single pair of enclosing quotes, preserving case and embedded line breaks."""
    quoted = _quoted(text)
    return quoted[0] if quoted and not quoted[1] else text


def parse(text):
    verb = _VERB.match(text)
    if not verb:
        return None
    implicit = verb[0].casefold() in {"send", "post", "share"}
    rest = text[verb.end():].strip(" \t")
    if rest.startswith((":", "：", "\n")):
        return None if implicit else ("audience", literal(rest[1:].strip()))
    rest = rest.lstrip(", ")
    ref = _REFERENCE.match(rest)
    after_ref = rest[ref.end():].strip() if ref else re.sub(r"^(?:a |the )?message\s+", "", rest, flags=re.I)
    target = _PREFIX.match(after_ref)
    # Prefer the address before a colon. Everything after the delimiter is content,
    # even if it contains another instruction or ends with an audience name.
    if target:
        tail = after_ref[target.end():].lstrip(" \t")
        scope = _scope(target)
        if not scope or _RESTRICTION.match(tail.lstrip(", ")):
            return "audience", ""
        if not tail.strip(".!?") or tail.casefold().rstrip(".!?") in {"please", "pls", "plz"}:
            return ("reference/" if ref else "compose/") + scope, ""
        if tail.startswith((':', '：', ',', '\n')):
            return "compose/" + scope, literal(tail[1:].strip())
        if _SUFFIX.search(tail):
            return "audience", ""
        body = _LABEL.sub("", tail)
        # "All" can also start a longer, unsupported audience such as "all admins".
        if (target["all"] or "").casefold() in {"all", "both"} and body == tail and body[:1] not in _QUOTES:
            return "audience", ""
        if body[:1] in _QUOTES and (not (quoted := _quoted(body)) or quoted[1]):
            return "audience", ""
        return "compose/" + scope, literal(body)

    body = _LABEL.sub("", rest)
    quoted = _quoted(body)
    if quoted:
        payload, address = quoted
        scope = audience(address)
        if scope:
            return "compose/" + scope, payload
        if implicit and not re.search(r"\b(?:groups?|users?|everyone|chats?|dms?)\b", address, re.I):
            return None
        return "audience", payload
    if body[:1] in _QUOTES or re.match(r"^(?:only |just )?(?:to|in|into|across|for)\b", after_ref, re.I):
        return None if implicit else ("audience", "")
    if suffix := _SUFFIX.search(body):
        payload = body[:suffix.start()].rstrip(" ,")
        scope = _scope(suffix)
        if scope and payload and not _SUFFIX.search(payload):
            return "compose/" + scope, payload
        return "audience", ""
    if implicit:
        return None
    if ref and not after_ref.strip(".!?"):
        return "reference/", ""
    return "audience", body
