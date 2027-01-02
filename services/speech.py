"""Speech recognition and voice notes. Audio stays in memory for the current request."""
import asyncio
import io
import re
import logging
import time
from itertools import chain

import av
import edge_tts
import openai

from config.settings import MUNITO_AUDIO_MODEL, SPEECH_MODEL, SPEECH_VOICE, VOICE_REPLY_MODE, munito_aliases_active
from services.intent import acknowledgement, local_task, mask_quotes, requested_medium
from services.model import BUDGET_LIMIT_MESSAGE, ProviderUnavailable, _retry_after
from services.narration import Performance, narrate, performance_request, plain_script
from services.search import without_sources

logger = logging.getLogger(__name__)
ORPHEUS = SPEECH_MODEL
_EDGE_VOICE = "en-US-AndrewMultilingualNeural"
_MAX_AUDIO_BYTES = 8 * 1024 * 1024
WHISPER = ("whisper-large-v3-turbo", "whisper-large-v3")
_NOTE_CHARS = 4096
_CLIP_CHARS = 200
_ALOUD = r"(?:out a?loud|aloud)"
_READ = re.compile(
    r"^(?:(?:now|please|can you|could you|would you)[,\s]+)*(?:read|say|speak)\s+"
    rf"(?:(?:this|it|that|the message|the quote|your (?:last )?(?:reply|answer))\s+)?{_ALOUD}\b"
    r"(?:\s+please)?[?.!:,\s]*(.*)$", re.I | re.S,
)
_NOTE = r"(?:v\.?n\.?|voice\s*note|(?:voice|audio) (?:reply|message|note))"
_PREFIX = r"(?:(?:please|pls|plz|hey|yo|bro|can (?:you|u)|could you|would you)[,\s]+)*"
_RECORD = rf"(?:send|give|gimme|drop|make|record)(?: me)? (?:an? |one |your )?{_NOTE}(?: for me)?"
_SPOKEN_TASK = re.compile(
    rf"^{_PREFIX}(?:now )?(?:(?:read|say|speak)(?: to me| me)? {_ALOUD}[, ]+|"
    rf"read (?:me |to me |(?=.+ {_ALOUD}\b))|{_RECORD} (?:of|about|with) )(?P<task>.+?)"
    rf"(?: {_ALOUD})?(?: please| pls)?[.!?]*$", re.I,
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
                   r"(?:don['’]?t|do not|never) (?:speak|read|say|narrate|whisper|send|reply|use|record|give|drop))\b", re.I)
_STRUCTURE = re.compile(r"(?im)https?://|[|<\x60]|:::|~~~|[{}]|=>")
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
    text, _ = performance_request(text)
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
    quoted = re.fullmatch(rf'(?:please )?(?:read|say) ["“](.+)["”] {_ALOUD}[.!?]*', text, re.I | re.S)
    if quoted:
        return quoted[1]
    if (getattr(decision, "intent", "") == "read" and decision.delivery == "voice"
            and decision.focus in text and not re.search(
                r"\b(?:said|asked|means?|example|whether|if|what does)\b", mask_quotes(text), re.I)):
        return "" if re.fullmatch(_TARGET, decision.focus, re.I) else decision.focus
    return None


def remember_recording(data, scope, speaker, message, sent, script):
    """Allow an immediate voice correction for a delivered private text reading."""
    parent = getattr(message, "reply_to_message", None)
    if (not speaker or not sent or len(script) > 8000 or getattr(message, "external_reply", None)
            or any(getattr(item, "forward_origin", None) or getattr(item, "has_protected_content", False)
                   for item in (message, parent))):
        return
    recent = data.setdefault("recent_recordings", {})
    key = scope, speaker
    if old := recent.pop(key, None):
        old[2].cancel()
    if len(recent) >= 8:
        recent.pop(next(iter(recent)))[2].cancel()
    timer = asyncio.get_running_loop().call_later(120, recent.pop, key, None)
    recent[key] = (sent, script, timer)


def recent_script(previous, speaker, message):
    """Only the same private speaker's immediate answer is eligible for a delivery correction."""
    if (not speaker or not previous or previous.get("speaker") != speaker or previous.get("at") is None
            or not 0 <= time.monotonic() - previous["at"] < 120
            or any(getattr(message, key, None) for key in (
                "reply_to_message", "external_reply", "quote", "forward_origin", "has_protected_content", "edit_date",
            ))):
        return ""
    return previous["assistant"]["content"]


def recording_turn(data, scope, speaker, message, text, *, has_media=False, previous=None,
                   style=Performance(), styled=False, selection=False):
    """A pending recording consumes only the next eligible turn from this speaker."""
    now = time.monotonic()
    pending = data.setdefault("recordings", {})
    for key, (deadline, _) in tuple(pending.items()):
        if deadline < now:
            del pending[key]
    key = (scope, speaker)
    waiting = pending.pop(key, None)
    recent = data.get("recent_recordings", {}).pop(key, None)
    if recent:
        recent[2].cancel()
    if (not speaker or has_media or not text or getattr(message, "forward_origin", None)
            or getattr(message, "has_protected_content", False) or getattr(message, "edit_date", None)):
        return None
    reading = reading_request(text)
    parent = getattr(message, "reply_to_message", None)
    if (recent and not getattr(message, "external_reply", None) and not getattr(message, "quote", None)
            and not getattr(parent, "has_protected_content", False)
            and (not parent or getattr(parent, "message_id", None) in recent[0])
            and (selection or (reading == "" and re.search(r"\b(?:it|that)\b", text, re.I)))):
        return "reading", recent[1], style
    if waiting and selection:
        pending[key] = (now + 120, style)
        return "direct", "Got it. Send me the words to record.", style
    if waiting and reading and not styled and not parent and not getattr(message, "external_reply", None):
        return "reading", reading, waiting[1]
    if (not getattr(message, "reply_to_message", None) and not getattr(message, "external_reply", None)
            and not getattr(message, "quote", None)
            and (reading == "" or requested_medium(text) == "voice")):
        script = recent_script(previous, speaker, message)
        if (script and not _WAIT.fullmatch(text.strip())
                and (requested_medium(text) == "voice" or re.search(
                    r"\b(?:that|it|your (?:last |previous )?(?:reply|answer|message)|"
                    r"i (?:already )?(?:told|asked))\b", text, re.I))):
            return ("reading", script, style)
        if reading is None:
            return None
        if len(pending) >= 128:
            pending.pop(next(iter(pending)))
        pending[key] = (now + 120, style)
        return ("direct", "Send me the words you want me to record. You can also reply to a message with “read this aloud”.", style)
    if waiting and reading is None and not spoken_query(text):
        if re.fullmatch(r"(?:cancel|stop|never ?mind|nvm|forget it)[.!]?", text, re.I):
            return ("direct", "Recording cancelled.", style)
        if not (text.endswith("?") or text.startswith("/") or _text_only(text) or _REQUEST.search(text)
                or re.match(r"(?i)^(?:search|look up|what|who|when|where|why|how|can you|tell me|instead)\b", text)):
            return ("reading", text, waiting[1])
    return None


def direct_voice(text):
    """A standalone request to hear the bot, with no text to read verbatim."""
    return bool(_DIRECT.fullmatch(text.strip()) or requested_medium(text) == "voice")


def voice_request(text, *, incoming_voice=False, decision=None):
    text, _ = performance_request(text)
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
    """Clean the source before the narration pass, retaining a usable local fallback."""
    if failed or not answer or (not literal and (answer == BUDGET_LIMIT_MESSAGE or _FAILURE.search(answer))):
        return ""
    if not literal and re.search(r"\b(?:code|json|csv|table|spreadsheet|source links?|commands?)\b", request, re.I):
        return ""
    text = without_sources(answer)
    text = re.sub(r"(?im)^:::(?:note|warning|details|footer)?[ \t]*", "", text)
    text = re.sub(r"(?i)</?(?:b|strong|i|em|u|blockquote|h[1-6]|p)>|<br\s*/?>",
                  lambda m: "\n" if re.match(r"<(?:/h|/p|br)", m[0], re.I) else "", text)
    if literal:
        # A readable message may have inline labels, links or a Markdown table.
        text = re.sub(r"(?<!\x60)\x60([^\x60\n]+)\x60(?!\x60)", r"\1", text)
        text = re.sub(r"https?://\S+", "", text, flags=re.I)
        text = re.sub(r"(?m)^[ \t]*\|[ :|\-]+\|[ \t]*$", "", text)
        # Telegram flattens a rich table to rows without Markdown's outer pipes.
        text = re.sub(r"(?m)^[ \t]*(\|[^\n]+\||[^\n]*? \| [^\n]+)[ \t]*$",
                      lambda row: ", ".join(cell.strip() for cell in row[1].split("|") if cell.strip()) + ".", text)
    if _STRUCTURE.search(text) or not any(c.isalnum() for c in text):
        return ""
    if (not literal and sum(c.isalpha() for c in text) < 4
            and (not direct_voice(request) or acknowledgement(text) or not any(c.isalpha() for c in text))):
        return ""
    lines = []
    for raw in text.splitlines():
        line = raw.strip()
        item = re.match(r"^(?:#{1,6}|[-*•>]|\d+[.)])\s+", line)
        if item:
            line = line[item.end():].strip()
        line = line.replace("**", "").replace("==", "")
        line = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)", r"\1", line).strip()
        if not line:
            continue
        if (item or raw.strip().endswith("**")) and line[-1] not in ".!?:…":
            line += "."
        lines.append(line)
    text = " ".join(lines)
    if not literal:
        text = re.sub(r"\[[^\]\n]{1,45}\]", "", text).strip()
        if re.fullmatch(r"whisper", request.strip(), re.I):
            text = "[whisper] " + text
        elif re.fullmatch(r"cheerful(?:ly)?", request.strip(), re.I):
            text = "[cheerful] " + text
    if not re.search(r"\w", re.sub(r"\[[^\]]*\]", "", text)):
        return ""
    return text


async def deliver_voice(message, clients, text, style=Performance()):
    """Send ordered notes. Return acknowledged IDs and only the undelivered script."""
    script = await narrate(clients, _chunks(text, 8000), style)
    parts = list(_chunks(script, _NOTE_CHARS))
    ids = []
    use_edge = not getattr(clients, "groq", None)
    for index, part in enumerate(parts):
        stage = "synthesis"
        try:
            if not use_edge:
                try:
                    voice = await asyncio.wait_for(speak(clients, part, style.voice, tone=style.tone), 135)
                except (SpeechError, ProviderUnavailable, openai.APIError, asyncio.TimeoutError,
                        av.error.FFmpegError, OSError, ValueError) as error:
                    # Discard the incomplete note. Don't retry a failed provider on every part.
                    logger.warning("Primary speech unavailable (%s).", type(error).__name__)
                    use_edge = True
            if use_edge:
                stage = "edge"
                voice = await asyncio.wait_for(_edge_speech(part), 60)
            stage = "telegram"
            sent = await message.reply_voice(voice=voice, filename="voice.ogg", do_quote=True,
                                             write_timeout=30, read_timeout=20)
            if getattr(sent, "message_id", None):
                ids.append(sent.message_id)
        except Exception as error:
            # A timeout may mean Telegram accepted the note. Never retry the upload.
            logger.warning("Voice reply unavailable (stage=%s, reason=%s, status=%s).",
                           stage, type(error).__name__, getattr(error, "status_code", None))
            return tuple(ids), plain_script(" ".join(parts[index:]))
    return tuple(ids), ""


class SpeechError(Exception):
    pass


async def transcribe(clients, data, extension, *, full=False):
    attempts = []
    if getattr(clients, "groq", None):
        attempts.extend(("groq", model) for model in (reversed(WHISPER) if full else WHISPER))
    if (getattr(clients, "munito", None) and not munito_aliases_active()
            and extension in {"wav", "mp3", "flac", "ogg", "webm", "mp4", "m4a"}):
        attempts.append(("munito", MUNITO_AUDIO_MODEL))
    if not attempts:
        raise SpeechError("Voice transcription is unavailable for that recording right now.")
    deadline = time.monotonic() + 60
    unavailable = set()
    for provider, model in attempts:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or provider in unavailable:
            continue
        async def recognize(slot):
            return await slot.audio.transcriptions.create(
                file=("recording." + extension, data), model=model, response_format="json",
            )
        try:
            result = await clients.request(provider, model, recognize, min(remaining, 30))
            text = getattr(result, "text", None)
            if isinstance(text, str) and text.strip():
                return text.strip()
        except (openai.APIError, asyncio.TimeoutError, ProviderUnavailable, ValueError) as exc:
            if getattr(exc, "status_code", None) in (400, 401, 402, 413, 415, 422):
                unavailable.add(provider)
    raise SpeechError("I couldn't transcribe that recording. Try a shorter, clearer clip.")


def _chunks(text, limit=_CLIP_CHARS):
    """Prefer a sentence or clause boundary, keeping directions with their words."""
    text = " ".join(text.split())
    start = 0
    while len(text) - start > limit:
        window = text[start:start + limit + 1]
        # A space inside a direction is not a word boundary. A cue and
        # the first word it controls must reach the same Orpheus call.
        cuts = [m.start() for m in re.finditer(r"\[[^\]\n]{1,41}\]|(?<!\]) ", text[start:start + limit + 43])
                if m[0] == " " and m.start() <= limit]
        cut = cuts[-1] if cuts else limit
        for marks, minimum in ((".!?…", limit * 0.55), (",;:", limit * 0.8)):
            boundary = next((i for i in reversed(cuts) if i >= minimum
                             and window[:i].rstrip("\"”’')").endswith(tuple(marks))), None)
            if boundary:
                cut = boundary
                break
        yield window[:cut]
        start += cut
        if text[start] == " ":
            start += 1
    if start < len(text):
        yield text[start:]


def _encode_clip(clip, stream, target, samples, *, mp3=False):
    if (not isinstance(clip, bytes) or not clip or len(clip) > _MAX_AUDIO_BYTES
            or (not mp3 and not clip.startswith(b"RIFF"))):
        raise SpeechError("The speech service returned invalid audio.")
    start = samples
    with av.open(io.BytesIO(clip), format="mp3" if mp3 else "wav") as source:
        if not source.streams.audio:
            raise SpeechError("The speech service returned no audio stream.")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=48000)
        for frame in chain(source.decode(audio=0), (None,)):
            for converted in resampler.resample(frame):
                converted.pts = samples
                samples += converted.samples
                if samples - start > 48000 * (720 if mp3 else 90):
                    raise SpeechError("The speech service returned an oversized clip.")
                for packet in stream.encode(converted):
                    target.mux(packet)
    if samples == start:
        raise SpeechError("The voice service returned empty audio.")
    return samples


def _edge_opus(audio):
    output = io.BytesIO()
    with av.open(output, mode="w", format="ogg") as target:
        stream = target.add_stream("libopus", rate=48000)
        stream.layout = "mono"
        stream.bit_rate = 48000
        _encode_clip(audio, stream, target, 0, mp3=True)
        for packet in stream.encode():
            target.mux(packet)
    return output.getvalue()


async def _edge_speech(part):
    script = plain_script(part)
    if not script:
        raise SpeechError("Send some words to read aloud.")
    speech = edge_tts.Communicate(script, voice=_EDGE_VOICE, connect_timeout=8, receive_timeout=20)
    audio = bytearray()
    async for event in speech.stream():
        if event["type"] != "audio":
            continue
        data = event["data"]
        if not isinstance(data, bytes) or len(audio) + len(data) > _MAX_AUDIO_BYTES:
            raise SpeechError("The speech service returned invalid audio.")
        audio.extend(data)
    if not audio:
        raise SpeechError("The speech service returned empty audio.")
    return await asyncio.to_thread(_edge_opus, bytes(audio))


async def _clip(clients, chunk, voice=SPEECH_VOICE):
    async def synthesize(slot):
        response = await slot.audio.speech.create(
            input=chunk, model=SPEECH_MODEL, voice=voice, response_format="wav",
        )
        return response.content

    try:
        return await clients.request("groq", ORPHEUS, synthesize, 20)
    except openai.RateLimitError as error:
        # The shared client has already tried available backups. Respect a short explicit cooldown.
        delay = _retry_after(error)
        if not 0 < delay <= 3:
            raise
        # A timer can wake up one clock tick early. Recheck the same clock
        # used by ModelClients before spending the single retry.
        ready_at = time.monotonic() + delay
        while (remaining := ready_at - time.monotonic()) > 0:
            await asyncio.sleep(remaining)
        return await clients.request("groq", ORPHEUS, synthesize, 20)


async def speak(clients, text, voice=SPEECH_VOICE, *, tone=""):
    if not getattr(clients, "groq", None):
        raise SpeechError("Voice generation needs a Groq API key on the bot.")
    # Independent synthesis calls have no memory of an explicitly requested tone.
    prefix = f"[{tone}] " if tone else ""
    chunks = [chunk if chunk.startswith("[") else prefix + chunk
              for chunk in _chunks(text.removeprefix(prefix), _CLIP_CHARS - len(prefix))]
    if not chunks:
        raise SpeechError("Send some words to read aloud.")
    output = io.BytesIO()
    samples = 0
    with av.open(output, mode="w", format="ogg") as target:
        stream = target.add_stream("libopus", rate=48000)
        stream.layout = "mono"
        stream.bit_rate = 48000
        # Check the first clip before concurrent work. Keep only one pair of WAVs in flight.
        index = 0
        while index < len(chunks):
            batch = chunks[index:index + (2 if index else 1)]
            clips = await asyncio.gather(*(_clip(clients, chunk, voice) for chunk in batch), return_exceptions=True)
            for clip in clips:
                if isinstance(clip, BaseException):
                    raise clip
                encoding = asyncio.create_task(asyncio.to_thread(_encode_clip, clip, stream, target, samples))
                try:
                    samples = await asyncio.shield(encoding)
                except asyncio.CancelledError:
                    # Never close the PyAV container while the encoder is still writing to it.
                    await asyncio.gather(encoding, return_exceptions=True)
                    raise
            index += len(batch)
        for packet in stream.encode():
            target.mux(packet)
    return output.getvalue()
