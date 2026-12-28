"""Identify music from locally computed Shazam fingerprints."""
import asyncio
import hashlib
import html
import io
import re
import time
import wave
from collections import OrderedDict

import av
import httpx
from shazamio import Shazam

from services.intent import local_task, mask_quotes
from services.planner import is_offline_request

_QUERY = re.compile(
    r"\b(?:shazam (?:it|this|that)|(?:what|which)(?:['’]?s| is)? (?:this |that |the |background |name of )*"
    r"(?:song|track|music|tune|bgm|soundtrack|audio)(?:\s+(?:is|playing|name|title|in|on|here|used)\b|[?!. ]*$)|"
    r"(?:recognize|recognise|name|identify|find|id|tell me|what['’]?s|what is) (?:me |the |this |that |name of |background )*"
    r"(?:song|track|music|tune|bgm|soundtrack)|(?:song|track|music|bgm) (?:name|id|title|ka naam|konsa|kaun ?sa)|"
    r"(?:kaun ?sa|kon ?sa) (?:song|gaana|gana)|who (?:sings|sang) this|"
    r"(?:what['’]?s|what is) playing (?:here|in (?:this|the) (?:clip|video|background)))\b", re.I,
)
_FORMATS = {"mp4": "mov", "mov": "mov", "m4a": "mov", "webm": "matroska", "mkv": "matroska",
            "avi": "avi", "mp3": "mp3", "mpeg": "mp3", "mpga": "mp3", "flac": "flac",
            "wav": "wav", "ogg": "ogg"}
_WINDOW_SECONDS = 12
_RATE = 16000
_WINDOW_BYTES = _WINDOW_SECONDS * _RATE * 2
_BUSY = "Song recognition is busy right now. Please try again later."
_NO_MATCH = "I couldn't match that song. Try a clip with 12 seconds of clear music."


def song_request(text):
    if not text or is_offline_request(text) or local_task(text):
        return False
    clean = mask_quotes(text)
    return bool((_QUERY.search(clean) or re.fullmatch(r"(?:song|track|music|bgm|shazam)\s*\?+", clean, re.I))
                and not re.search(r"\b(?:don['’]?t|do not|without|no upload|recommend|suggest|lyrics|"
                                  r"should i|would fit|would suit|reminds|meaning|about|how (?:can|do) i|"
                                  r"did (?:he|she|they) (?:say|mention)|if i|example|quoted)\b",
                                  clean, re.I))


class SongError(Exception):
    pass


def _wav(pcm):
    output = io.BytesIO()
    with wave.open(output, "wb") as f:
        f.setparams((1, 2, _RATE, 0, "NONE", ""))
        f.writeframes(pcm)
    return output.getvalue()


def _samples(data, extension):
    fmt = _FORMATS.get(extension)
    if not fmt:
        raise SongError("Please send a video or audio clip in MP4, WebM, MP3, WAV or OGG.")
    pcm = bytearray()
    until = time.monotonic() + 4
    with av.open(io.BytesIO(data), format=fmt, options={"protocol_whitelist": "pipe"}) as source:
        if not source.streams.audio:
            raise SongError("This clip has no audio track. Try a version with sound.")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=_RATE)
        for frame in source.decode(audio=0):
            if time.monotonic() > until:
                raise SongError("Please trim the clip to the part where the song plays.")
            for mono in resampler.resample(frame):
                chunk = bytes(mono.planes[0])[:2 * mono.samples]
                if not pcm and not any(chunk):
                    continue
                pcm.extend(chunk)
            if len(pcm) >= 2 * _WINDOW_BYTES:
                break
    if len(pcm) < 2 * _RATE * 2:
        raise SongError("I need a few seconds of clear music. Try a longer clip with sound.")
    first = pcm[:_WINDOW_BYTES]
    clips = [_wav(first)]
    # A spoken intro may hide the song. Use a second window only after a
    # genuine miss and only if there are at least six seconds of new audio.
    if len(pcm) >= _WINDOW_BYTES + 12 * _RATE:
        second = pcm[-_WINDOW_BYTES:]
        if second != first and any(second):
            clips.append(_wav(second))
    return clips


class Songs:
    def __init__(self, usage=None):
        self.usage = usage
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(4, connect=2), follow_redirects=False)
        self.recognizer = Shazam(http_client=self, segment_duration_seconds=_WINDOW_SECONDS)
        self._cooldown = 0
        self._matches = OrderedDict()

    async def close(self):
        await self.http.aclose()

    async def request(self, method, url, *, headers, json, proxy=None):
        """ShazamIO transport. Use one pooled request without its automatic retries."""
        if method != "POST" or not url.startswith("https://amp.shazam.com/discovery/") or proxy:
            raise ValueError("Unsupported recognition request.")
        if self._cooldown > time.monotonic():
            raise SongError(_BUSY)
        if self.usage:
            self.usage.api("Shazam", "song", "identify")
        response = await self.http.post(url, headers=headers, json=json)
        if response.status_code == 429:
            delay = response.headers.get("Retry-After", "")
            seconds = int(delay) if delay.isdecimal() and len(delay) < 10 else 60
            self._cooldown = max(self._cooldown, time.monotonic() + max(seconds, 1))
            raise SongError(_BUSY)
        response.raise_for_status()
        return response.json()

    async def _match(self, clips):
        # Cache the complete lookup so a repeated clip with a spoken intro
        # skips both requests, even when only the second window matched.
        digest = hashlib.sha256()
        for clip in clips:
            digest.update(clip)
        key = digest.digest()
        cached = self._matches.get(key)
        if cached and cached[0] > time.monotonic():
            self._matches.move_to_end(key)
            return cached[1]
        if self._cooldown > time.monotonic():
            raise SongError(_BUSY)
        for clip in clips:
            body = await self.recognizer.recognize(clip)
            if not isinstance(body, dict) or not isinstance(body.get("matches"), list):
                raise ValueError
            if not body["matches"]:
                continue
            track = body["track"]
            title, artist = track["title"], track["subtitle"]
            if any(not isinstance(v, str) or not v.strip() for v in (title, artist)):
                raise ValueError
            title, artist = (html.escape(" ".join(v.split())[:180]) for v in (title, artist))
            result = f"<p><b>{title}</b><br>{artist}</p>"
            self._matches[key] = (time.monotonic() + 300, result)
            self._matches.move_to_end(key)
            if len(self._matches) > 128:
                self._matches.popitem(last=False)
            return result
        raise SongError(_NO_MATCH)

    async def identify(self, data, extension):
        try:
            clips = await asyncio.wait_for(asyncio.to_thread(_samples, data, extension), 5)
        except (av.error.FFmpegError, ValueError, asyncio.TimeoutError):
            raise SongError("I couldn't decode the audio. Try a shorter MP4 or MP3 clip.") from None
        try:
            result = await asyncio.wait_for(self._match(clips), 7)
        except (httpx.HTTPError, asyncio.TimeoutError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
            raise SongError("Song recognition is unavailable right now. Please try again later.") from None
        if self.usage:
            self.usage.totals["songs matched"] += 1
        return result
