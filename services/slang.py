"""Optional conversational cues. No user text or dictionary prose crosses this boundary."""

import asyncio
import json
import logging
import re
import time
from collections import Counter

import httpx

from services.budget import check_input_budget
from services.intent import conversation_cue, lookup_declined


logger = logging.getLogger(__name__)
_ENDPOINT = "https://api.urbandictionary.com/v0/define"

# The keys are the entire outbound vocabulary. Definitions can only select
# related words from the second column, never supply text to the model.
_TERMS = {
    "bruh": ("Check for amused disbelief or genuine frustration.", "disbelief surprise disappointed"),
    "gng": ("A casual way of addressing friends. Keep it familiar.", "friends gang group"),
    "ngl": ("The speaker may be getting candid.", "honest honestly opinion"),
    "lowkey": ("Listen for a deliberately understated admission.", "secretly subtle slightly"),
    "fr fr": ("Read the extra emphasis in context.", "serious genuinely agree"),
    "peak fiction": ("Enthusiasm for a story beat, sometimes ironic.", "anime writing masterpiece"),
    "brainrot": ("Often a joke about getting absorbed in a niche.", "obsession memes internet"),
    "skill issue": ("Often mock blame among players. Avoid piling on.", "gaming joke sarcasm teasing"),
    "copium": ("Look for self aware wishful thinking after a loss.", "cope denial hope losing"),
    "goated": ("Strong praise. Pick up on the feat that earned it.", "greatest best impressive"),
    "nerfed": ("Something feels weaker than before.", "gaming balance weaker reduced"),
    "let him cook": ("Give an idea room to play out.", "trust potential chance"),
    "cooked": ("Check for joking defeat or real exhaustion.", "exhausted tired doomed trouble"),
    "no cap": ("Take the emphasis seriously even if the phrasing is funny.", "truth honest seriously"),
    "rizz": ("Read the social exchange with a light touch.", "charisma flirting charm confidence"),
    "aura points": ("An imaginary score for how a moment landed.", "cool charisma embarrassing presence"),
    "delulu": ("Often a knowing joke about unrealistic hopes.", "fantasy crush expectations"),
    "down bad": ("May be a self aware admission of a crush or a rough patch.", "desperate attraction crush"),
    "rent free": ("Something keeps coming back to mind.", "thinking obsession head"),
    "lore drop": ("Treat a surprising backstory as a reveal.", "story history information"),
    "canon event": ("A formative moment framed like a story beat.", "inevitable character experience"),
    "plot armor": ("An improbable escape with a storytelling wink.", "survival protagonist character"),
    "side quest": ("A playful detour from the original plan.", "game adventure distraction"),
    "touch grass": ("Often a nudge to disconnect. Avoid repeating it as an insult.", "outside online internet"),
}
_TERM = re.compile(r"\b(?:" + "|".join(map(re.escape, _TERMS)) + r")\b")
_SKIP = re.compile(
    r'[@#<>"/\\\x60“”‘\n]|(?<!\w)\x27[^\n]*\x27|\b(?:www\.|https?:|password|token|otp|'
    r'search|google|research|look up|define|meaning|dictionary|translate|rewrite|explain|'
    r'grief|died|passed away|suicid\w*|abuse|panic attack|emergency|self harm|kill myself)\b|'
    r'^(?:what|who|why|when|how|where|write|debug|fix|summari[sz]e)\b'
)


def _associations(data, term):
    entries = data.get("list") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        return ()
    allowed = _TERMS[term][1].split()
    counts = Counter()
    for entry in entries[:10]:
        if not isinstance(entry, dict):
            continue
        word, definition = entry.get("word"), entry.get("definition")
        if not isinstance(word, str) or word.strip().casefold() != term or not isinstance(definition, str):
            continue
        words = set(re.findall(r"[a-z]+", definition[:800].lower()))
        counts.update(label for label in allowed if label in words)
    return tuple(label for label, _ in counts.most_common(2))


class UrbanDictionary:
    """Refresh at most two distinct terms concurrently, without delaying replies."""

    def __init__(self, http_client=None):
        self.http = http_client or httpx.AsyncClient(
            timeout=2, follow_redirects=False, limits=httpx.Limits(max_connections=2),
        )
        self.cache = {}
        self.pending = {}

    async def _read(self, term):
        async with self.http.stream(
            "GET", _ENDPOINT, params={"term": term}, follow_redirects=False,
        ) as response:
            response.raise_for_status()
            body = bytearray()
            async for chunk in response.aiter_bytes():
                if len(body) + len(chunk) > 65536:
                    return ()
                body.extend(chunk)
            return _associations(json.loads(body), term)

    async def _refresh(self, term):
        try:
            labels = await asyncio.wait_for(self._read(term), timeout=2.5)
        except (httpx.HTTPError, asyncio.TimeoutError, ValueError, RecursionError) as error:
            logger.warning("Slang reference unavailable (%s).", type(error).__name__)
            labels = ()
        finally:
            self.pending.pop(term, None)
        self.cache[term] = (time.monotonic() + (86400 if labels else 600), labels)

    def associations(self, term):
        if term not in _TERMS:
            return ()
        expires, labels = self.cache.get(term, (0, ()))
        if expires <= time.monotonic() and term not in self.pending and len(self.pending) < 2:
            self.pending[term] = asyncio.create_task(self._refresh(term))
        return labels

    async def close(self):
        tasks = tuple(self.pending.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self.pending.clear()
        await self.http.aclose()


def add_slang_hint(messages, request, dictionary):
    """Use only the current speaker's typed words, never the assembled prompt."""
    if not request or len(request) > 280:
        return
    text = request.strip().casefold().replace("’", "'")
    # Prefer the specific expression over an opening "bruh" or "ngl".
    term = max(_TERM.findall(text), key=lambda t: (t not in {"bruh", "ngl", "gng"}, len(t)), default=None)
    if not term or _SKIP.search(text) or lookup_declined(text):
        return
    if conversation_cue(text) in {"listening", "editing", "correction", "vocabulary"}:
        return
    if term == "no cap" and "no cap on" in text:
        return
    if term == "cooked" and not re.search(
        r"\b(?:am i|are we|i'm|im|we're|he's|she's|bro is|got) (?:so |absolutely |fully )?cooked\b", text
    ):
        return
    hint = f"Optional tone cue for '{term}': {_TERMS[term][0]}"
    labels = dictionary.associations(term) if dictionary is not None else ()
    if labels:
        hint += " Possible associations from Urban Dictionary: " + ", ".join(labels) + "."
    current = messages[-1]
    candidate = {"role": "user", "content": hint + "\n\n" + current["content"]}
    if check_input_budget([*messages[:-1], candidate])[0]:
        messages[-1] = candidate
