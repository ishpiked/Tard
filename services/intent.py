"""Recognize high-confidence conversational requests without another model call."""

import re
import unicodedata


GROUP_ARRIVAL = "group_arrival"
MEMBER_ARRIVAL = "member_arrival"


_POLITE = re.compile(
    r"^(?:(?:hey|yo|okay|ok|please|pls|plz|can you|could you|would you|will you)\b[,\s]+)+",
    re.I,
)
_EDIT = re.compile(
    r"^(?:just )?(?:rewrite|rephrase|summari[sz]e|translate|proofread|paraphrase|shorten|"
    r"format|simplify|polish|draft|word this|turn (?:this|that|it) into|"
    r"(?:make|keep) (?:it|that|this|the answer) (?:concise|brief|casual|formal|clearer|simpler|friendlier)|"
    r"(?:put|make) (?:this|that|it|the (?:answer|reply)) (?:in|into|more|less|shorter|longer)|"
    r"(?:check|fix|correct|review) (?:my |the |this )?(?:grammar|spelling|code|draft|sentence|wording)|"
    r"write (?:me )?(?:a |an )?(?:reply|message|poem|joke|story|caption|email))\b",
    re.I,
)
_COMPOSE = re.compile(
    r"^(?:just )?(?:(?:write|build|create|implement|generate|debug|refactor|fix|review|show me)"
    r"(?: me)?(?: (?:a|an|the|this|some|my|simple|short|sample|example|small|working|"
    r"python|javascript|typescript|java|rust|sql|bash|go|c\+\+|shell)){0,5}"
    r" (?:program|script|code|snippet|function|class|regex|query|test|command|app|bot)|"
    r"(?:rewrite|rephrase|proofread|paraphrase|shorten|polish|reformat|draft|"
    r"correct (?:this|the|my) (?:sentence|grammar|text))|"
    r"(?:what (?:do|should|can) i (?:say|reply|text)|how (?:do|should) i (?:reply|respond))|"
    r"translate (?:this|the following|this text|this sentence)(?=\s*:)|"
    r"(?:put|turn|convert|make|present|show|give me) (?:(?:this|that|it|these|those)"
    r"(?: (?:news|results?|prices?|scores?|points?|data))?|(?:the|your|my) (?:last |previous )?"
    r"(?:answer|reply|message|results?|text|draft)) (?:as|in|into) (?:a |an )?"
    r"(?:table|list|bullets?|bullet points?|paragraph|json|csv|markdown|plain text|email)"
    r")\b", re.I,
)
_LOCAL_FOLLOWUP = re.compile(
    r"(?:(?:write|give me|make) (?:a |an )?(?:short |brief )?(?:summary|recap|outline) of "
    r"(?:(?:the |your )?(?:[\w']+ ){0,3}above|(?:that|those|this|these|your last|the previous)"
    r"(?: (?:news|stories|headlines|answer|reply|results|points))?)|"
    r"(?:a (?:little|bit) )?(?:shorter|longer|simpler|clearer|more concise|more formal)|"
    r"(?:now |just )?(?:in |as )(?:a )?(?:table|bullet points?|bullets|one sentence|plain text)|"
    r"(?:continue|go on|keep going|why|how so|explain that|say that again|are you sure|"
    r"try a different (?:way|approach)|that didn't work|that doesn't work))(?: please)?[.!?]*", re.I,
)
_QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”|(?<!\w)[\x27‘][^\x27’\n]*[\x27’](?!\w)')
# "What does this mean?" may refer to a link in the parent message.
_TERM = r"(?!(?:this|that|it|he|she|they|you|we|these|those)\b)[^\W\d_]+(?:['-][^\W\d_]+)*"
_VOCABULARY = re.compile(
    r"(?:(?:(?:give|tell|teach|show|list) (?:me )?|gimme |what are |examples of |a list of )?"
    r"(?:(?:some|a few|common|basic|popular|funny|mild|strong|useful|[0-9]{1,2}) ){0,3}"
    r"(?:[\w'-]+ ){0,2}(?:(?:cuss|swear|curse|bad|dirty|rude|vulgar) ?words?|"
    r"slang(?: words?| terms?| phrases?)?|profanity|insults?|gaali(?:s|ya+n)?|idioms?|greetings|phrases)"
    r"(?: in [\w'-]+(?: [\w'-]+)?)?"
    r"(?: with (?:english )?(?:meanings?|translations?|pronunciation|examples?|transliteration)"
    r"(?: and (?:meanings?|translations?|pronunciation|examples?|transliteration))?)?"
    rf"|(?:what does {_TERM} mean|(?:the )?meaning of {_TERM}|{_TERM} meaning)(?: in [\w'-]+)?"
    r"|how (?:do (?:you|i)|to) say [\w' -]{1,65} in [\w'-]+"
    r")(?: please| pls| plz)?", re.I,
)
_VOCABULARY_LOOKUP = re.compile(
    r"\b(?:search|google|look up|check|verify|browse|find|research|online|sources?|cite|"
    r"latest|new|current|recent|trending|viral|today|this (?:week|month|year)|news|20\d\d)\b", re.I,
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
    r"keep (?:this|that|it|this conversation) (?:private|confidential|between us)|"
    r"(?:do not|don't|dont|never|without|no need to|no need for|skip|stop)\s+"
    r"(?:use |using )?(?:a |the )?(?:web |online |live )?(?:search(?:ing)?|brows(?:e|ing)|"
    r"research(?:ing)?|googl(?:e|ing)|look(?:ing)? (?:(?:it|this|that) )?up|internet|web|sources?|"
    r"check(?:ing)? online|go(?:ing)? online)|"
    r"(?<!have )(?<!has )(?<!had )(?<!with )(?<!there is )(?<!there are )no\s+"
    r"(?:web |online |live )?(?:search(?:ing)?|brows(?:e|ing)|research(?:ing)?|googl(?:e|ing)|"
    r"look(?:ing)? (?:(?:it|this|that) )?up|internet(?! access| connection)|web(?! access)|sources?(?! for| yet))|"
    r"(?:search|google) (?:mat|nahi) (?:kar|karo))\b", re.I,
)


def request_body(text):
    return _POLITE.sub("", text.strip().replace("’", "'")).strip()


def mask_quotes(text):
    return _QUOTED.sub(lambda match: " " * len(match[0]), text)


def presentation_body(text):
    """Separate trailing layout and attachment instructions in either order."""
    if mask_quotes(text) != text:
        return text, False
    visual = False
    for _ in range(2):
        match = re.search(
            r"(?:,\s*|\s+)(?:(?:in|as|using) (?:a |an )?(?:compact |short )?"
            r"(?:table|(?:\d+ )?(?:bullets?|bullet points?|sentences?|words)|plain text|list)"
            r"|(?P<media>with|without|including|and (?:attach|include|add)) "
            r"(?:(?:some|sum|any|relevant|a few|\d{1,2}) )?(?:photos?|pictures?|pics?|visuals?|images?)"
            r"(?: attached)?(?: if possible| please)?)[.!?]*$", text, re.I,
        )
        if not match:
            break
        if match["media"]:
            visual = match["media"].casefold() != "without"
        text = text[:match.start()].rstrip(" ,")
    return text, visual


def requested_medium(text):
    """Resolve a complete delivery-only turn. Leave any new subject or task to the planner."""
    if not text or len(text) > 160 or "\n" in text or mask_quotes(text) != text:
        return ""
    body = " ".join(request_body(text).casefold().split()).strip(" ,.!?")
    body = re.sub(r"^(?:(?:now|just|actually|aye|hey|yo|bro|bruh|dude|please|pls)[ ,]+)+", "", body)
    body = re.sub(r"(?:[ ,]+(?:please|pls|instead|now|too|as well|if possible))+$", "", body)
    # An imperative, a first-person request or a bare format, optionally
    # referring to the reply. A mention in a question or a refusal won't fit.
    match = re.fullmatch(
        r"(?:(?:(?:can|could|would) (?:you|u) )?(?:attach|include|send|give|show|drop|add|record|gimme)"
        r"(?: me)? |i (?:need|want|would like) |(?:can|could) i (?:get|have) )?"
        r"(?:(?:this|that|it) (?:as|in|with) )?(?:(?:a|an|the|some|sum|any|those|these) )?"
        r"(?:(?P<voice>v\.?n|voice ?note|(?:voice|audio) (?:message|reply))|"
        r"(?P<photos>images?|photos?|pictures?|pics?|visuals?|illustrations?))"
        r"(?: (?:of|for|to|with) (?:it|this|that|these|those|them|the (?:stories|news|above)))?", body)
    return match.lastgroup if match else ""


def unquote_query(text):
    return text[1:-1] if _QUOTED.fullmatch(text) else text


def vocabulary_request(text):
    """Recognize a complete language exercise without treating a quoted word as an instruction."""
    if not text or len(text) > 200 or "\n" in text:
        return False
    body = " ".join(_QUOTED.sub("term", request_body(text)).split()).rstrip(" .!?")
    # Combining marks in scripts such as Malayalam split regex words. Match a
    # simplified copy only, keeping the original spelling in the model input.
    if not body.isascii():
        body = "".join(c for c in body if not unicodedata.category(c).startswith("M"))
    return bool(_VOCABULARY.fullmatch(body) and not _VOCABULARY_LOOKUP.search(body))


def local_task(text):
    """High confidence requests to work on supplied text or code, even if it contains a link."""
    body = request_body(text)
    return bool(_COMPOSE.match(body) or _LOCAL_FOLLOWUP.fullmatch(body))


def acknowledgement(text):
    return bool(text and _ACK.fullmatch(text.strip()))


def greeting_or_math(text):
    return bool(_BARE_GREETING.match(text) or _PURE_MATH.match(text))


def simple_conversation(text):
    """Only skip classification if a conversational cue covers the whole turn."""
    body = request_body(text).rstrip(" .!?")
    if _CELEBRATION.fullmatch(body) or vocabulary_request(text):
        return True
    match = _LISTEN.match(body)
    return bool(match and body[match.end():].lower() in {"", " to tell you", " to share"})


def conversation_cue(text):
    body = request_body(text)
    if re.match(
        r"^(?:summari[sz]e|translate) (?:the |this )?(?:\d{1,2} )?"
        r"(?:today(?:'s)?|this week(?:'s)?|this month(?:'s)?|latest|current|recent|breaking|world|new|top) "
        r"(?:[\w']+ ){0,4}(?:news|headlines?|updates?|research|stud(?:y|ies)|developments?|stor(?:y|ies)|results?|papers?|report)\b"
        r"|^summari[sz]e (?:what happened|the (?:latest|recent|current|election|match|paper|study|game|race))\b",
        body, re.I,
    ):
        return None
    if _EDIT.match(body) or _COMPOSE.match(body):
        return "editing"
    if vocabulary_request(text):
        return "vocabulary"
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
    if lookup_declined(text) or local_task(text):
        return True
    return conversation_cue(text) in {"editing", "vocabulary", "listening", "acknowledgement", "celebration"}


def lookup_start(masked):
    """Separate a new lookup from earlier text without overriding an opt out."""
    match = _FOLLOWING_LOOKUP.search(masked)
    if not match:
        return 0
    prefix = masked[:match.start("lookup")]
    if _NO_LOOKUP.search(prefix) and not re.search(r"\b(?:actually|instead)\s*,?\s*$", prefix, re.I):
        return 0
    return match.start("lookup")
