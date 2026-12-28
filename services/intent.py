"""Recognize high-confidence conversational requests without another model call."""

import re


GROUP_ARRIVAL = "group_arrival"
MEMBER_ARRIVAL = "member_arrival"


_POLITE = re.compile(
    r"^(?:(?:hey|yo|okay|ok|please|pls|plz|can you|could you|would you|will you)\b[,\s]+)+",
    re.I,
)
_EDIT = re.compile(
    r"^(?:just )?(?:rewrite|rephrase|summari[sz]e|translate|proofread|paraphrase|shorten|"
    r"format|simplify|polish|draft|word this|turn (?:this|that|it) into|"
    r"(?:put|make) (?:this|that|it|the (?:answer|reply)) (?:in|into|more|less|shorter|longer)|"
    r"(?:check|fix|correct|review) (?:my |the |this )?(?:grammar|spelling|code|draft|sentence|wording)|"
    r"what (?:do|should|can) i (?:say|reply|text)|how (?:do|should) i (?:reply|respond)|"
    r"write (?:me )?(?:a |an )?(?:reply|message|poem|joke|story|caption|email))\b",
    re.I,
)
_CELEBRATION = re.compile(
    r"^(?:(?:i|we) (?:just )?(?:got|have|heard|received) (?:some |really )?"
    r"(?:good|great|amazing) news|(?:i |we )?(?:just |finally )?(?:got (?:the job|promoted|accepted)|"
    r"passed (?:my|the) (?:exam|test|interview)|won (?:my|our|the) (?:first )?(?:game|match|tournament))|"
    r"(?:i |we )?finally (?:did it|made it|beat|cleared|finished|shipped|ranked up))\b", re.I,
)
_LISTEN = re.compile(
    r"^(?:(?:i|we)(?:'ve| have)? (?:just )?(?:got|have|heard|received) (?:a |some |really )?(?:(?:bad|awful|terrible) )?news|"
    r"(?:i|we) (?:have|want|need) to (?:share|tell you) (?:the |some )?news|"
    r"(?:what|why|how).{0,35}\byou (?:just )?(?:said|told me|claimed)\b.{0,80}\b(?:news|search|live feed)\b|"
    r"i (?:just )?(?:need|want) to vent|can i vent|just listen|"
    r"i(?:'m| am) (?:really |so )?(?:overwhelmed|exhausted|heartbroken|lonely)|"
    r"i (?:don't|do not) want advice|bas suno|(?:i|we) (?:just )?(?:got rejected|"
    r"lost (?:my|our) job|failed (?:my|the) exam))\b", re.I,
)
_CORRECTION = re.compile(
    r"^(?:(?:no|nope|nah|nahi)[, ]+)?(?:i meant|i mean\b|that's not what i meant|"
    r"you misunderstood|i said|mera matlab|not that one)\b", re.I,
)
_ACK = re.compile(
    r"(?:(?:ok(?:ay)?|oh|ah|cool|great|nice|thanks?|thank you|got it|makes sense|"
    r"understood|alright|fair enough|lol|lmao|acha|accha|theek hai|shukriya)[\s!,.]*)+",
    re.I,
)
_BARE_GREETING = re.compile(
    r"^(?:hi|hello|hey|yo|sup|hiya|good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+are\s+you(?:\s+today)?|what(?:'s| is)\s+up|wsg|wyd)\W*$",
    re.IGNORECASE,
)
_PURE_MATH = re.compile(r"^(?:what(?:'s| is)\s+)?[\d\s+\-*/^().=]+$", re.IGNORECASE)
_FOLLOWING_LOOKUP = re.compile(
    r"(?:(?:[.!?;]+\s+)|\b(?:and then|then|but|also|and also|and|actually)\s*,?\s+)"
    r"(?:please )?(?:(?:can|could|would) you )?"
    r"(?P<lookup>(?:search|look up|browse|google|find sources|(?:deep )?research|"
    r"verify online|fact[ -]?check)\b.+)$",
    re.I,
)
_NO_LOOKUP = re.compile(
    r"\b(?:stay offline|offline only|use only what you know|"
    r"(?:do not|don't|dont|never|without|no need to|no need for|skip|stop|no)\s+"
    r"(?:use |using )?(?:a |the )?(?:web |online |live )?(?:search(?:ing)?|brows(?:e|ing)|"
    r"research(?:ing)?|googl(?:e|ing)|look(?:ing)? (?:(?:it|this|that) )?up|internet|web|sources?|"
    r"check(?:ing)? online|go(?:ing)? online)|"
    r"(?:search|google) (?:mat|nahi) (?:kar|karo))\b", re.I,
)


def request_body(text):
    return _POLITE.sub("", text.strip().replace("’", "'")).strip()


def acknowledgement(text):
    return bool(text and _ACK.fullmatch(text.strip()))


def greeting_or_math(text):
    return bool(_BARE_GREETING.match(text) or _PURE_MATH.match(text))


def simple_conversation(text):
    """Only skip classification if a conversational cue covers the whole turn."""
    body = request_body(text).rstrip(" .!?")
    if _CELEBRATION.fullmatch(body):
        return True
    match = _LISTEN.match(body)
    return bool(match and body[match.end():].lower() in {"", " to tell you", " to share"})


def conversation_cue(text):
    body = request_body(text)
    if re.match(r"^summari[sz]e (?:the )?(?:today's|latest|current|recent|breaking|world) "
                r"(?:[\w']+ ){0,4}(?:news|headlines|updates|research|studies)\b", body, re.I):
        return None
    if _EDIT.match(body):
        return "editing"
    if _LISTEN.match(body):
        return "listening"
    if _CELEBRATION.match(body):
        return "celebration"
    if _CORRECTION.match(body):
        return "correction"
    if acknowledgement(text):
        return "acknowledgement"
    return None


def lookup_declined(text):
    return bool(_NO_LOOKUP.search(request_body(text)))


def skip_lookup(text):
    if lookup_declined(text):
        return True
    return conversation_cue(text) in {"editing", "listening", "acknowledgement", "celebration"}


def lookup_start(masked):
    """Separate a new lookup from earlier text without overriding an opt out."""
    match = _FOLLOWING_LOOKUP.search(masked)
    if not match:
        return 0
    prefix = masked[:match.start("lookup")]
    if _NO_LOOKUP.search(prefix) and not re.search(r"\b(?:actually|instead)\s*,?\s*$", prefix, re.I):
        return 0
    return match.start("lookup")
