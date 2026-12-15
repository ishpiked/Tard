"""Recognize high-confidence conversational requests without another model call."""

import re


GROUP_ARRIVAL = "group_arrival"
MEMBER_ARRIVAL = "member_arrival"


_POLITE = re.compile(
    r"^(?:(?:hey|okay|ok|please|pls|plz|can you|could you|would you|will you)\b[,\s]+)+",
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
_LISTEN = re.compile(
    r"^(?:i (?:just )?(?:got|have|heard|received) (?:some |really )?(?:bad|awful|terrible|good) news|"
    r"i (?:just )?(?:need|want) to vent|can i vent|just listen|"
    r"i(?:'m| am) (?:really |so )?(?:overwhelmed|exhausted|heartbroken|lonely)|"
    r"i (?:don't|do not) want advice|bas suno)\b", re.I,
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
_FOLLOWING_LOOKUP = re.compile(
    r"(?:(?:[.!?;]+\s+)|\b(?:and then|then|but|also|and also|and|actually)\s*,?\s+)"
    r"(?:please )?(?:(?:can|could|would) you )?"
    r"(?:search|look up|browse|google|find sources)\b",
    re.I,
)
_NO_LOOKUP = re.compile(
    r"\b(?:(?:do not|don't|dont|never|without|no need to|skip|stop|no)\s+"
    r"(?:use |using |a |the )?(?:web |online |live )?(?:search(?:ing)?|brows(?:e|ing)|"
    r"googl(?:e|ing)|look(?:ing)? (?:it )?up|internet|web|sources?)|"
    r"(?:search|google) (?:mat|nahi) (?:kar|karo))\b", re.I,
)


def request_body(text):
    return _POLITE.sub("", text.strip().replace("’", "'")).strip()


def acknowledgement(text):
    return bool(text and _ACK.fullmatch(text.strip()))


def conversation_cue(text):
    body = request_body(text)
    if re.match(r"^summari[sz]e (?:today's|the latest|current) (?:news|headlines)\b", body, re.I):
        return None
    if _EDIT.match(body):
        return "editing"
    if _LISTEN.match(body):
        return "listening"
    if _CORRECTION.match(body):
        return "correction"
    if acknowledgement(text):
        return "acknowledgement"
    return None


def skip_lookup(text):
    body = request_body(text)
    if _NO_LOOKUP.search(body) and not _FOLLOWING_LOOKUP.search(body):
        return True
    cue = conversation_cue(text)
    if cue in {"editing", "listening", "acknowledgement"}:
        return not bool(_FOLLOWING_LOOKUP.search(body))
    return False
