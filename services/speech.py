"""Groq speech tools. All audio stays in memory for the current request."""
import asyncio
import io
import re
import logging
import time
from itertools import chain

import av
import openai

from config.settings import SPEECH_MODEL, SPEECH_VOICE, VOICE_REPLY_MODE
from services.intent import acknowledgement, local_task, mask_quotes
from services.model import BUDGET_LIMIT_MESSAGE, ProviderUnavailable

logger = logging.getLogger(__name__)
ORPHEUS = SPEECH_MODEL
WHISPER = ("whisper-large-v3-turbo", "whisper-large-v3")
_READ = re.compile(
    r"^(?:(?:please|can you|could you)\s+)*(?:read|say|speak)\s+"
    r"(?:(?:this|it|that|the message|the quote)\s+)?(?:out loud|aloud)"
    r"(?:\s+please)?[?.!:,\s]*(.*)$", re.I | re.S,
)
_NOTE = r"(?:v\.?n\.?|voice\s*note|(?:voice|audio) (?:reply|message|note))"
_PREFIX = r"(?:(?:please|pls|plz|hey|yo|bro|can (?:you|u)|could you|would you)[,\s]+)*"
_RECORD = rf"(?:send|give|gimme|drop|make|record)(?: me)? (?:an? |one |your )?{_NOTE}(?: for me)?"
_SPOKEN_TASK = re.compile(
    rf"^{_PREFIX}(?:(?:read|say|speak)(?: to me| me)? (?:out loud|aloud)[, ]+|"
    rf"read (?:me |to me |(?=.+ (?:out loud|aloud)\b))|{_RECORD} (?:of|about|with) )(?P<task>.+?)"
    rf"(?: (?:out loud|aloud))?(?: please| pls)?[.!?]*$", re.I,
)
_INFORMATION = re.compile(
    r"^(?:(?:what|who|where|when|how|why|which)\b|(?:find|look up|check|search for|tell me)\s+|"
    r"(?:(?:the|a|one|single|today['’]?s|this morning['’]?s|latest|current|top|biggest|breaking|"
    r"recent|live|main|world|global|tech|business|sports?|\d+)\s+(?:[\w'’]+ ){0,4})?"
    r"(?:news|headlines?|top stor(?:y|ies)|weather|forecast|temperature|scores?|results?|"
    r"fixtures?|standings|prices?|exchange rate|updates?)\b)", re.I,
)
_TARGET = r"(?:it|this|that|the above|your (?:last |previous )?(?:answer|reply|message))"
_SCRIPT = re.compile(
    rf"^{_PREFIX}(?:(?:say|speak|read) (?:this|that|it)\s*[:：]\s*|"
    rf"{_RECORD}(?:\s*[:：]\s*|\s+(?:saying|that says|reading|of)\s*[:：]?\s+))(.+)$", re.I | re.S,
)
_REFERENCE = re.compile(
    rf"^{_PREFIX}(?:(?:send|record|make|read|give|say|speak)(?: me)? {_TARGET} "
    rf"(?:as|in|into|via) (?:an? )?(?:{_NOTE}|audio|voice)|"
    rf"(?:turn|convert) {_TARGET} (?:in)?to (?:an? )?{_NOTE}|"
    rf"(?:[\w']+[, ]+){{0,3}}i (?:already )?(?:(?:told|asked) (?:you|ya|u) to |said[, ]+){_RECORD}|"
    rf"(?:read|say|speak) (?:it|this|that) (?:in|with) your voice|"
    rf"(?:this|it|that|the above) (?:as|in) (?:an? )?{_NOTE}|"
    rf"{_RECORD} (?:for|with) {_TARGET})(?: please| pls| bro)?[.!?]*$", re.I,
)
_WAIT = re.compile(rf"^{_PREFIX}(?:record(?: me)? (?:an? )?{_NOTE}(?: for me)?|"
                   rf"{_RECORD} for me)(?: please| pls)?[.!?]*$", re.I)
_DIRECT = re.compile(
    rf"(?:(?:please|pls|plz|hey|yo|bro|can you|could you|would you)[,\s]+)*"
    rf"(?:{_RECORD}|"
    rf"(?:reply|respond|answer)(?: to me)? (?:in|with|by|as|via) (?:an? )?(?:{_NOTE}|voice|audio)|"
    rf"(?:(?:a |one )?{_NOTE} (?:please|pls|plz))|voice\s*note|"
    rf"(?:say|tell me) (?:something|anything) (?:in|as) (?:an? )?{_NOTE}|"
    r"(?:speak|say (?:it )?out loud)(?: to me| (?:something|anything)(?: funny| cool)?)?|"
    r"(?:let me|can i|i (?:want to|wanna)) hear your voice|"
    r"(?:ek )?(?:vn|voice note) (?:bhej(?:o| de)?|suna(?:o)?))"
    r"(?:[,\s]+(?:please|pls|plz|bro|now|rn|again))*[.!?]*", re.I,
)
_REQUEST = re.compile(
    r"\b(?:(?:reply|answer|respond|say (?:it|this))\s+(?:to me\s+)?(?:in|with|by|as|via)\s+"
    rf"(?:an? |your )?(?:{_NOTE}|voice|audio)|"
    rf"{_RECORD}|(?:in|as|via) (?:an? )?{_NOTE}(?=(?: please| pls| bro)?[!?., ]*$)|"
    r"(?:i (?:prefer|want)|please use) (?:a |an )?(?:voice|audio)(?: replies| reply)?|"
    r"(?:voice|audio) reply(?: please)?)\b", re.I,
)
_TEXT = re.compile(r"\b(?:text only|in text|as text|text instead|prefer text|just text|"
                   r"(?:no|without|not (?:in|as)) (?:an? )?(?:audio|voice|vn)|"
                   r"(?:don['’]?t|do not|never) (?:speak|read|send|reply|use|record|give|drop))\b", re.I)
_STRUCTURE = re.compile(r"(?im)https?://|[|<\x60]|:::+|\[\d+\]|^\s*(?:[-*#]|\d+\.)\s|[{}]|=>")
_FAILURE = re.compile(r"\b(?:couldn['’]?t (?:verify|read|run|find|access|check|finish|generate)|"
                      r"can['’]?t (?:verify|access)|timed out|try again|something went wrong|"
                      r"search failed|unavailable right now|no response received)\b", re.I)


def _text_only(text):
    return bool(_TEXT.search(text) or local_task(text) or re.search(
        r"\x60|(?m:^\s*>)|"
        r"\b(?:explain how to|how (?:can|do|did|should) (?:I|we|you)|what(?: is|['’]s) (?:a|an)|how to|"
        r"can't|cannot|don't|do not)\s+(?:\w+ ){0,5}(?:audio|voice|vn|aloud|out loud)\b", text, re.I,
    ))


def spoken_query(text):
    """Separate a request for information from words supplied for narration."""
    match = _SPOKEN_TASK.fullmatch(text.strip())
    if not match or _text_only(text):
        return ""
    task = match["task"].strip()
    if (not task or task[0] in "\"'“‘:：" or re.match(
            r"^(?:this(?! morning)|that|it|these|those|my|our|your|the following|exactly|verbatim)\b", task, re.I)):
        return ""
    return task if _INFORMATION.match(task) else ""


def reading_request(text, decision=None):
    """Return None for conversation or the literal text to read (possibly a reply)."""
    if spoken_query(text):
        return None
    match = _SCRIPT.fullmatch(text.strip())
    if match:
        script = match[1].strip()
        if re.fullmatch(r"(?:this|it|that|the above|your (?:last )?(?:reply|answer))[.!?]*", script, re.I):
            return ""
        return script.strip('"“”')
    if _text_only(text):
        return None
    if _REFERENCE.fullmatch(text.strip()) or _WAIT.fullmatch(text.strip()):
        return ""
    match = _READ.fullmatch(text.strip())
    if match:
        return match[1].strip().strip('"“”')
    quoted = re.fullmatch(r'(?:please )?(?:read|say) ["“](.+)["”] (?:out loud|aloud)[.!?]*', text, re.I | re.S)
    if quoted:
        return quoted[1]
    if (getattr(decision, "intent", "") == "read" and decision.delivery == "voice"
            and decision.focus in text and not re.search(
                r"\b(?:said|asked|means?|example|whether|if|what does)\b", mask_quotes(text), re.I)):
        return decision.focus
    return None


def recording_turn(data, scope, speaker, message, text, *, has_media=False, previous=None):
    """A pending recording consumes only the next eligible turn from this speaker."""
    now = time.monotonic()
    pending = data.setdefault("recordings", {})
    for key, deadline in tuple(pending.items()):
        if deadline < now:
            del pending[key]
    key = (scope, speaker)
    waiting = pending.pop(key, None)
    if (not speaker or has_media or not text or getattr(message, "forward_origin", None)
            or getattr(message, "has_protected_content", False) or getattr(message, "edit_date", None)):
        return None
    reading = reading_request(text)
    if (not getattr(message, "reply_to_message", None) and not getattr(message, "external_reply", None)
            and not getattr(message, "quote", None) and reading == ""):
        if (previous and previous.get("speaker") == speaker and previous.get("at") is not None
                and 0 <= now - previous["at"] < 120 and not _WAIT.fullmatch(text.strip())
                and re.search(r"\b(?:that|it|your (?:last |previous )?(?:reply|answer|message)|"
                              r"i (?:already )?(?:told|asked))\b", text, re.I)):
            return ("reading", previous["assistant"]["content"])
        if len(pending) >= 128:
            pending.pop(next(iter(pending)))
        pending[key] = now + 120
        return ("direct", "Send me the words you want me to record. You can also reply to a message with “read this aloud”.")
    if waiting and reading is None and not spoken_query(text):
        if re.fullmatch(r"(?:cancel|stop|never ?mind|nvm|forget it)[.!]?", text, re.I):
            return ("direct", "Recording cancelled.")
        if not (text.endswith("?") or text.startswith("/") or _text_only(text) or _REQUEST.search(text)
                or re.match(r"(?i)^(?:search|look up|what|who|when|where|why|how|can you|tell me|instead)\b", text)):
            return ("reading", text)
    return None


def direct_voice(text):
    """A standalone request to hear the bot, with no text to read verbatim."""
    return bool(_DIRECT.fullmatch(text.strip()))


def voice_request(text, *, incoming_voice=False, decision=None):
    if query := spoken_query(text):
        return query, True
    if direct_voice(text) or reading_request(text) is not None:
        return text, True
    if _text_only(text):
        return text, False
    delivery = getattr(decision, "delivery", "")
    masked = mask_quotes(text)
    match = _REQUEST.search(masked)
    if not match and masked != text and _REQUEST.search(text):
        return text, False
    if match and re.search(r"\b(?:if|whether|said|told|asked|means?|example|learn to|i (?:can|will|should|could))\b",
                           masked[:match.start()], re.I):
        return text, False
    if (delivery == "text" and getattr(decision, "intent", "") == "chat"
            and not (incoming_voice and VOICE_REPLY_MODE == "voice_notes")
            and not (match and re.fullmatch(r"(?: please| pls| bro)?[!?., ]*", masked[match.end():], re.I)
                     and re.search(r"^(?:tell|explain|answer|say|give|why|who|what|when|where)\b", masked, re.I))
            and not (match and re.fullmatch(r"(?:(?:please|can you|could you|hey|yo|pls)[,\s]+)*",
                                            masked[:match.start()], re.I))):
        return text, False
    if match:
        rest = (text[:match.start()] + " " + text[match.end():]).strip(" ,:.?!")
        rest = re.sub(r"^(?:(?:please|can you|could you|hey|yo|pls)[,\s]+)*and\s+", "", rest, flags=re.I)
        return ("Reply briefly." if rest.lower() in {"", "please", "can you", "could you"} else rest), True
    return text, bool(delivery == "voice" or (delivery == "perform" and VOICE_REPLY_MODE == "auto")
                      or (incoming_voice and VOICE_REPLY_MODE == "voice_notes"))


def spoken_answer(request, answer, *, failed=False, literal=False):
    if failed or not answer or (not literal and (answer == BUDGET_LIMIT_MESSAGE or _FAILURE.search(answer))):
        return ""
    text = answer.strip()
    if not literal and (len(text) > 580 or len(text.splitlines()) > 4
                        or re.search(r"\b(?:code|json|csv|table|spreadsheet|source links?|commands?)\b", request, re.I)):
        return ""
    if _STRUCTURE.search(text) or len(text) > 1000 or not any(c.isalnum() for c in text):
        return ""
    if (not literal and sum(c.isalpha() for c in text) < 4
            and (not direct_voice(request) or acknowledgement(text) or not any(c.isalpha() for c in text))):
        return ""
    text = text.replace("**", "").replace("==", "")
    if not literal:
        text = re.sub(r"\[[^\]\n]{1,45}\]", "", text).strip()
        if re.search(r"\bwhisper\b", request, re.I):
            text = "[whisper] " + text
        elif re.search(r"\bcheerful(?:ly)?\b", request, re.I):
            text = "[cheerful] " + text
    if not re.search(r"\w", re.sub(r"\[[^\]]*\]", "", text)):
        return ""
    return text


def voice_sources(answer, outcome):
    """Move only links resolved against this turn's evidence into a plain caption."""
    if not outcome or outcome.status != "ok":
        return answer, ""
    lines = []
    body = answer
    for i, result in enumerate(outcome.results, 1):
        sid = str(result.source_id or i)
        marker = f"[{sid}]({result.url})"
        if sid.isdecimal() and marker in body:
            lines.append(f"[{sid}] {result.url}")
            body = body.replace(marker, "")
    caption = "\n".join(lines)
    if not caption or len(caption.encode("utf-16-le")) > 2048:
        return answer, ""
    body = re.sub(r"\s*:::footer\s+Sources:[\s·]*:::\s*$", "", body)
    # A short cited roundup may still arrive as bullets despite the speech prompt.
    items = [line.strip() for line in body.splitlines() if line.strip()]
    if 1 <= len(items) <= 4 and all(re.match(r"^(?:[-*•]|\d+[.)])\s+", line) for line in items):
        spoken = [re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line).replace("**", "").strip() for line in items]
        body = " ".join(item if item.endswith((".", "?", "!")) else item + "." for item in spoken if item)
    return re.sub(r"\s+([.,?!])", r"\1", body).strip(), caption


async def deliver_voice(message, clients, text, *, caption=""):
    """One send attempt. The caller retains the original text until success."""
    stage = "synthesis" if getattr(clients, "groq", None) else "configuration"
    try:
        voice = await asyncio.wait_for(speak(clients, text), 45)
        stage = "telegram"
        sent = await message.reply_voice(voice=voice, filename="voice.ogg",
                                         caption=caption or None, parse_mode=None,
                                         do_quote=True, write_timeout=20, read_timeout=15)
        return (sent.message_id,) if getattr(sent, "message_id", None) else ()
    except Exception as error:
        logger.warning("Voice reply unavailable (stage=%s, reason=%s, status=%s).",
                       stage, type(error).__name__, getattr(error, "status_code", None))
        return None


class SpeechError(Exception):
    pass


async def transcribe(clients, data, extension, *, full=False):
    if not getattr(clients, "groq", None):
        raise SpeechError("Voice transcription needs a Groq API key on the bot.")
    for model in (reversed(WHISPER) if full else WHISPER):
        async def recognize(slot):
            return await slot.audio.transcriptions.create(
                file=("recording." + extension, data), model=model, response_format="json",
            )
        try:
            result = await clients.request("groq", model, recognize, 30)
            if getattr(clients, "usage", None):
                clients.usage.api("groq", model, "transcribe", getattr(result, "usage", None))
            text = getattr(result, "text", None)
            if isinstance(text, str) and text.strip():
                if getattr(clients, "usage", None):
                    clients.usage.totals["transcripts"] += 1
                return text.strip()
        except (openai.APIError, asyncio.TimeoutError, ProviderUnavailable) as exc:
            if getattr(exc, "status_code", None) in (400, 401, 402, 403, 413, 415, 422):
                break
    raise SpeechError("I couldn't transcribe that recording. Try a shorter, clearer clip.")


def _chunks(text):
    # A bracketed direction belongs to the word that follows it.
    if not text or len(text) > 1000:
        raise SpeechError("Please send up to 1,000 characters to read aloud.")
    chunk = ""
    for part in re.findall(r"(?:\[[^\]\n]+\]\s*)*\S+", text):
        if len(part) > 200:
            raise SpeechError("Please shorten any single word or voice direction over 200 characters.")
        if chunk and len(chunk) + 1 + len(part) > 200:
            yield chunk
            chunk = ""
        chunk = (chunk + " " + part).strip()
    if chunk:
        yield chunk


def _opus(clips):
    output = io.BytesIO()
    samples = 0
    with av.open(output, mode="w", format="ogg") as target:
        stream = target.add_stream("libopus", rate=48000)
        stream.layout = "mono"
        stream.bit_rate = 48000
        for clip in clips:
            if not clip.startswith(b"RIFF") or len(clip) > 8 * 1024 * 1024:
                raise SpeechError("The speech service returned invalid audio.")
            with av.open(io.BytesIO(clip), format="wav") as source:
                resampler = av.AudioResampler(format="s16", layout="mono", rate=48000)
                for frame in chain(source.decode(audio=0), (None,)):
                    for converted in resampler.resample(frame):
                        converted.pts = samples
                        samples += converted.samples
                        if samples > 48000 * 180:
                            raise SpeechError("That voice note would be too long. Try a shorter passage.")
                        for packet in stream.encode(converted):
                            target.mux(packet)
        for packet in stream.encode():
            target.mux(packet)
    if not samples:
        raise SpeechError("The voice service returned empty audio.")
    return output.getvalue()


async def speak(clients, text):
    if not getattr(clients, "groq", None):
        raise SpeechError("Voice generation needs a Groq API key on the bot.")
    chunks = list(_chunks(text.strip()))
    if len(chunks) > 8:
        raise SpeechError("Please split that passage into shorter sentences.")
    clips = []
    for chunk in chunks:
        async def synthesize(slot):
            response = await slot.audio.speech.create(
                input=chunk, model=SPEECH_MODEL, voice=SPEECH_VOICE, response_format="wav",
            )
            return response.content
        clips.append(await clients.request("groq", ORPHEUS, synthesize, 20))
        if getattr(clients, "usage", None):
            clients.usage.api("groq", ORPHEUS, "speech")
    voice = await asyncio.to_thread(_opus, clips)
    if getattr(clients, "usage", None):
        clients.usage.totals["voice notes"] += 1
    return voice
