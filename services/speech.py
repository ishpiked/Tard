"""Groq speech tools. All audio stays in memory for the current request."""
import asyncio
import io
import re
import logging
from itertools import chain

import av
import openai

from config.settings import SPEECH_MODEL, SPEECH_VOICE, VOICE_REPLY_MODE
from services.intent import acknowledgement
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
_DIRECT = re.compile(
    rf"(?:(?:please|pls|plz|hey|yo|bro|can you|could you|would you)[,\s]+)*"
    rf"(?:(?:send|give|drop|make|record)(?: me)? (?:an? |one |your )?{_NOTE}|"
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
    rf"(?:send|give|make|drop|record)(?: me)? (?:a |an )?{_NOTE}|"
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


def reading_request(text, decision=None):
    """Return None for conversation or the literal text to read (possibly a reply)."""
    if _TEXT.search(text) or re.search(r"\x60|(?m:^\s*>)", text):
        return None
    match = _READ.fullmatch(text.strip())
    if match:
        return match[1].strip().strip('"“”')
    quoted = re.fullmatch(r'(?:please )?(?:read|say) ["“](.+)["”] (?:out loud|aloud)[.!?]*', text, re.I | re.S)
    if quoted:
        return quoted[1]
    if getattr(decision, "intent", "") == "read" and decision.focus in text:
        return decision.focus
    return None


def direct_voice(text):
    """A standalone request to hear the bot, with no text to read verbatim."""
    return bool(_DIRECT.fullmatch(text.strip()))


def voice_request(text, *, incoming_voice=False, decision=None):
    if direct_voice(text):
        return text, True
    if _TEXT.search(text) or re.search(
            r"\b(?:explain how to|how (?:can|do|did|should) (?:I|we|you)|what(?: is|['’]s) (?:a|an)|how to|can't|cannot|don't|do not)"
            r"\s+(?:\w+ ){0,5}(?:audio|voice|vn)\b", text, re.I):
        return text, False
    if re.search(r"\x60|(?m:^\s*>)", text):
        return text, False
    delivery = getattr(decision, "delivery", "")
    masked = re.sub(r'''["“][^"”\n]*["”]|(?<!\w)['‘][^'’\n]*['’](?!\w)''', lambda m: " " * len(m[0]), text)
    match = _REQUEST.search(masked)
    if not match and masked != text and _REQUEST.search(text):
        return text, False
    if match and re.search(r"\b(?:if|whether|said|told|asked|means?|example|learn to|i (?:can|will|should|could))\b",
                           masked[:match.start()], re.I):
        return text, False
    if (delivery == "text" and getattr(decision, "intent", "") == "chat"
            and not (incoming_voice and VOICE_REPLY_MODE == "voice_notes")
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
    if failed or not answer or answer == BUDGET_LIMIT_MESSAGE or _FAILURE.search(answer):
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
    return re.sub(r"\s+([.,?!])", r"\1", body).strip(), caption


async def deliver_voice(message, clients, text, *, caption=""):
    """One send attempt. The caller retains the original text until success."""
    try:
        voice = await asyncio.wait_for(speak(clients, text), 45)
        sent = await message.reply_voice(voice=voice, filename="voice.ogg",
                                         caption=caption or None, parse_mode=None,
                                         do_quote=True, write_timeout=20, read_timeout=15)
        return (sent.message_id,) if getattr(sent, "message_id", None) else ()
    except Exception as error:
        logger.warning("Voice reply unavailable (reason=%s).", type(error).__name__)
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
            text = getattr(result, "text", None)
            if isinstance(text, str) and text.strip():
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
    return await asyncio.to_thread(_opus, clips)
