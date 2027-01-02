"""Choose a performance from the request and edit only the intended spoken text."""
import asyncio
import json
import logging
import re
from dataclasses import dataclass

from config.settings import NARRATION_PROMPT, SPEECH_VOICE
from services.intent import local_task, mask_quotes, request_body
from services.model import GenerationBudget, narrate_section
from services.search import without_sources

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Performance:
    voice: str = SPEECH_VOICE
    tone: str = ""
    verbatim: bool = False


_ROLE = (
    r"daniel|troy|diana|(?:young |old |older |elderly )?(?:girl|woman|lady|female)|"
    r"(?:old|older|elderly|senior|young|younger)(?:[ -](?:man|guy|male|boy)|(?= voice|$))|"
    r"grandpa|grandfather|old timer|feminine|masculine|boy|male|default"
)
_TONE = (
    r"sarcastic|deadpan|dramatic|cheerful(?: singsong)?|excited|warm|friendly|casual|professional|"
    r"formal|confident|authoritative|gravelly|whispering|playful|mocking|breathy|singsong"
)
_SPEAKER = rf"(?:(?P<tone>{_TONE}) )?(?P<role>{_ROLE})(?:['’]?s)?"
_PERSONA = re.compile(
    rf"\b(?P<how>in|with|using|use|as|like|sound like|voiced by) (?:an? |the |your )?"
    rf"(?P<of>voice of (?:an? |the )?)?{_SPEAKER}(?P<voice> voice)?\b", re.I,
)
_SELECT = re.compile(
    r"^(?:(?:now|instead|again|this time)[, ]+)?"
    r"(?P<change>(?:(?:change|switch|set)(?: (?:your|the|my|this|that|it))?(?: voice)? (?:to|into)|"
    r"make (?:your voice|it)(?: sound)?(?: like)?|try|use|go with|(?:i want|give me)(?: to hear)?) )?"
    rf"(?:an? |the )?(?P<of>voice of (?:an? |the )?)?{_SPEAKER}(?P<voice> voice)?"
    r"(?:[, ]+(?:now|instead|again|this time|please|pls|plz|bro))*[.!?]*$", re.I,
)
_NAMED_NOTE = re.compile(rf"\b{_SPEAKER} (?P<note>voice ?(?:note|message|reply)|vn)\b", re.I)
_CHANGE = re.compile(
    rf"^(?:switch|change|set)(?: (?:your|the))?(?: voice)? to (?:an? |the )?{_SPEAKER}(?: voice)?"
    r"(?:[, ]+(?:and |to )?|$)", re.I,
)
_DELIVERY = re.compile(
    rf"\b(?:(?:in|with) (?:an? )?(?P<tone>{_TONE}) (?:tone|voice)|"
    r"(?P<adverb>sarcastically|cheerfully|dramatically|professionally|playfully|excitedly|"
    r"authoritatively|confidently|casually|formally|warmly|deadpan)|"
    r"(?:in a |with a )(?P<whisper>(?:gravelly )?whisper)|with (?P<sarcasm>sarcasm|mock sympathy))\b", re.I,
)
_EXACT = re.compile(r"\b(?:verbatim|word[ -]for[ -]word|exactly(?: as (?:written|sent))?|"
                    r"without changing (?:a|any) words?)\b", re.I)
_COMMAND = re.compile(
    r"\b(?:read|record|say|speak|talk|narrate|whisper|vn|voice (?:note|message|reply)|"
    r"(?:in|by|with) voice|out loud|aloud)\b", re.I,
)
_CUE = re.compile(r"\[[a-zA-Z][a-zA-Z-]{0,19}(?: [a-zA-Z][a-zA-Z-]{0,19}){0,2}\]")


def _voice(role):
    if re.search(r"diana|girl|woman|lady|female|feminine", role, re.I):
        return "diana"
    if re.match(r"troy|old|elderly|senior|grand", role, re.I):
        return "troy"
    return SPEECH_VOICE


def _direction(match):
    return " ".join(filter(None, (match["tone"], _voice(match["role"]), "voice")))


def performance_request(text):
    """Remove delivery instructions before routing a question or extracting a script."""
    default = Performance()
    if not text:
        return text, default
    # A quoted line, the words after "saying" and an inline script are data.
    masked = re.split(r"[:：\n]|\b(?:saying|that says)\b", mask_quotes(text), maxsplit=1, flags=re.I)[0]
    header = text[:len(masked)]
    tail = text[len(header):]
    if (local_task(header)
            or re.search(r"\b(?:don['’]?t|do not|never|text only|just text|no audio|no voice|"
                         r"how (?:do|can|should) (?:i|we)|how to|he said|she said|example|what does|if i|"
                         r"(?:why|how) (?:do|did|would) you (?:speak|use|reply|respond|change|switch))\b", masked, re.I)):
        return text, default
    body = request_body(re.sub(r"^(?:can|could|would) u ", "", header, flags=re.I))
    selection = _SELECT.fullmatch(body)
    if selection and (selection["of"] or selection["voice"] or
                      (selection["change"] or "").lower().strip() not in {"", "give me", "i want"}):
        style = Performance(_voice(selection["role"]), (selection["tone"] or "").lower())
        if tail:
            script = re.sub(r"^(?:saying|that says)\b", "", tail, flags=re.I).lstrip(" \t\n:：")
            return "read aloud: " + script, style
        return "speak", style

    # Normalize a requested narrator inside the noun phrase before matching the task.
    # Do this only on the instruction, never inside a quote or the script itself.
    named = _NAMED_NOTE.search(masked)
    if named and (_NAMED_NOTE.match(body) or re.match(
            r"^(?:record|make|send|give|gimme|drop|reply|answer|respond|read|say|speak)\b", body, re.I)):
        prefix = "record a " if _NAMED_NOTE.match(body) else header[:named.start()]
        note = named["note"] + " in " + _direction(named)
        header = prefix + note + header[named.end():]
        masked = mask_quotes(header)
    change = _CHANGE.match(body)
    if change and change.end() < len(body):
        header = "use " + _direction(change) + " to " + body[change.end():] + " "
        masked = mask_quotes(header)
    persona = _PERSONA.search(masked)
    delivery = _DELIVERY.search(masked)
    exact = _EXACT.search(masked)
    command = _COMMAND.search(masked)
    if not command and not (persona and (persona["voice"] or persona["of"]
                                         or re.match(r"^(?:please )?use\b", masked, re.I))
                            or delivery and "voice" in delivery[0].lower()):
        return text, default
    if (persona and not persona["voice"] and not persona["of"] and persona["how"].lower() in {"in", "with"}
            and not re.search(r"\b(?:aloud|out loud|speak|voice note|vn|"
                              r"(?:read|say|record|narrate|speak) (?:this|it|that))\s*$",
                              masked[:persona.start()], re.I)):
        # Locations and characters in the story aren't requests for a narrator.
        persona = None
    action = re.match(r"^(narrate|whisper)\b", request_body(masked), re.I)
    if not (persona or delivery or exact or action):
        return text, default

    voice, tone = SPEECH_VOICE, ""
    if persona:
        voice = _voice(persona["role"])
        tone = (persona["tone"] or "").lower()
        if delivery and persona.start() <= delivery.start() < persona.end():
            delivery = None
    if delivery:
        word = next(group for group in delivery.groups() if group).lower()
        tone = {"sarcastically": "sarcastic", "sarcasm": "sarcastic", "dramatically": "dramatic",
                "whispering": "whisper"}.get(word, word.removesuffix("ly") if delivery["adverb"] else word)
    if action and action[1].lower() == "whisper" and not tone:
        tone = "whisper"

    cleaned = header
    for match in sorted((m for m in (persona, delivery, exact) if m), key=lambda m: m.start(), reverse=True):
        cleaned = cleaned[:match.start()] + " " + cleaned[match.end():]
    cleaned = re.sub(r"^(?:to |and )", "", request_body(cleaned.strip(" ,")), flags=re.I)
    cleaned = re.sub(r" +(?=[,.!?])", "", re.sub(r" +", " ", cleaned)).strip(" ,")
    if tail and tail[0].isalpha():
        tail = " " + tail
    if persona:
        cleaned = re.sub(r"^(?:(?:can|could|would) u |now |this time,? )|(?:,? (?:please|pls|plz|instead|this time))+(?=[.!?]*$)",
                         "", cleaned, flags=re.I).strip(" ,")
        cleaned = re.sub(r"^(?:speak|talk|reply|answer|respond)[, ]+and ", "", cleaned, flags=re.I)
        cleaned = re.sub(r"^(?:talk|speak)(?: to me)?\b", "speak", cleaned, flags=re.I)
        if re.fullmatch(r"(?:(?:read|say|speak|record|do|narrate|repeat|redo|make|try)(?: (?:this|that|it))? )?"
                        r"(?:again|the same|the same thing)|(?:do|repeat|redo|make) (?:it|this|that)", cleaned.rstrip(".!?"), re.I):
            cleaned = "read it aloud"
        elif re.fullmatch(r"(?:record|send|give me|gimme|make)(?: me)? (?:it|this|that)[.!?]*", cleaned, re.I):
            cleaned = "read this aloud"
        elif cleaned.lower().strip(".!?") in {"", "now", "instead", "please", "pls"}:
            cleaned = "read aloud" if tail else "speak"
    reference = re.fullmatch(r"(?:read|say|speak|narrate|whisper)(?: (it|this|that))?[.!?]*", cleaned, re.I)
    if reference:
        if cleaned.lower() != "speak" or tail:
            cleaned = f"read {reference[1]} aloud" if reference[1] else "read aloud"
    elif re.match(r"^(?:say|read|speak|narrate|whisper)\s+", cleaned, re.I) and not re.search(
            r"\b(?:aloud|out loud|voice note|vn|in voice|as audio)\b", cleaned, re.I):
        words = cleaned.split(maxsplit=1)[1]
        if re.match(r"^(?:something|anything|(?:me )?a (?:joke|story|poem))\b", words, re.I):
            cleaned = "reply in voice, tell me " + words.removeprefix("me ")
        else:
            cleaned = "read aloud " + words
    elif not _COMMAND.search(cleaned):
        cleaned = re.sub(r"^(?:reply|respond|answer)\b[ ,]*", "", cleaned, flags=re.I)
        cleaned = f"reply in voice, {cleaned}" if cleaned else ("read aloud" if tail else "speak")
    return (cleaned + tail).strip(), Performance(voice, tone, bool(exact))


def plain_script(text):
    """Strip performance cues from the text fallback."""
    return " ".join(_CUE.sub("", text).split())


def _usable(script, source, verbatim):
    if not script or len(script) > len(source) * 2 + 80:
        return False
    if re.search(r"https?://|www\.|[<>{}|\x60]|(?:^|\n)\s*(?:#|[-*] |:::)|\*\*|"
                 r"^(?:script|narrat(?:or|ion)|voiceover|here['’]s (?:the|your) script)\s*:", script, re.I):
        return False
    before, after = plain_script(source), plain_script(script)
    if "[" in after or "]" in after or script.endswith("]"):
        return False
    if not after or (verbatim and before != after):
        return False
    figures = r"[+-]?\d+(?:[.,:/-]\d+)*%?"
    if re.findall(figures, before) != re.findall(figures, after):
        return False
    negation = r"\b(?:not|never|no|cannot)\b|n['’]t\b"
    if bool(re.search(negation, before, re.I)) != bool(re.search(negation, after, re.I)):
        return False
    if not set(_CUE.findall(source)) <= set(_CUE.findall(script)):
        return False
    # Reject summaries, unrelated answers and obvious truncation.
    words = set(re.findall(r"\w+", before.casefold()))
    retained = words.intersection(re.findall(r"\w+", after.casefold()))
    return len(after) >= len(before) * 0.60 and len(retained) >= len(words) * 0.40


async def narrate(clients, sections, style):
    """One edit for ordinary scripts. Share a budget and deadline across long readings."""
    parts = list(sections)
    if getattr(clients, "groq", None) and (getattr(clients, "munito", None) or getattr(clients, "nvidia", None)):
        budget = GenerationBudget()
        deadline = asyncio.get_running_loop().time() + 25
        for index, source in enumerate(parts):
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0 or not budget.can_attempt():
                break
            data = {"voice": style.voice, "tone": style.tone or "natural", "verbatim": style.verbatim,
                    "section": index + 1, "sections": len(parts), "source": source}
            messages = [{"role": "system", "content": NARRATION_PROMPT},
                        {"role": "user", "content": json.dumps(data, ensure_ascii=False)}]
            try:
                edited = await asyncio.wait_for(narrate_section(messages, clients, budget), remaining)
                edited = without_sources(edited).strip()
                if _usable(edited, source, style.verbatim):
                    parts[index] = edited
            except Exception as error:
                logger.warning("Voice script editing unavailable (%s).", type(error).__name__)
                break
    script = " ".join(parts)
    if style.tone and not script.lower().startswith(f"[{style.tone}]"):
        script = f"[{style.tone}] {script}"
    return script
