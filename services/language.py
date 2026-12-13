import re

import langid
from langdetect import DetectorFactory, LangDetectException, detect_langs


DetectorFactory.seed = 0

_CODE_BLOCK = re.compile(r"(?is)(```|~~~)[^\n]*\n.*?(?:\1|$)")
_INLINE_CODE = re.compile(r"(`+)(?!`)[^\n]*?(?:\1|$)")
_HTML_CODE = re.compile(r"(?is)<(?:code|pre)\b[^>]*>.*?</(?:code|pre)>")
_MARKDOWN_LINK = re.compile(r"!?\[[^\]]*\]\([^)]+\)")
_URL = re.compile(
    r"(?i)(?:\b(?:https?://|www\.)[^\s<>]+|"
    r"\b(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?:/[^\s<>]*)?)"
)
_HTML_TAG = re.compile(r"</?[A-Za-z][^>]*>")
_CITATION = re.compile(r"\[S\d+\]")
_HANDLE = re.compile(r"(?<![\w@])@[A-Za-z0-9_]+")
_WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
_AMBIGUOUS_ENGLISH = {
    "done",
    "great",
    "hello",
    "hey",
    "hi",
    "no",
    "ok",
    "okay",
    "sure",
    "thanks",
    "yes",
}
_COMMON_ENGLISH_TERMS = {
    "answer",
    "code",
    "comparison",
    "example",
    "feature",
    "fast",
    "hidden",
    "option",
    "other",
    "result",
    "value",
}
_LANGUAGES = (
    "Arabic|Bengali|Chinese|Dutch|English|French|German|Gujarati|Hindi|"
    "Indonesian|Italian|Japanese|Korean|Marathi|Persian|Portuguese|Punjabi|"
    "Russian|Spanish|Swahili|Tamil|Telugu|Thai|Turkish|Urdu|Vietnamese"
)
_NON_ENGLISH_ONLY = re.compile(
    rf"^\s*(?:please\s+)?(?:reply|respond|answer|write|say|speak|translate|"
    rf"generate)\b[\s\S]{{0,100}}\b(?:in|into|to)\s+(?:{_LANGUAGES})"
    r"\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def _prose(text):
    text = _CODE_BLOCK.sub(" ", str(text or ""))
    text = _INLINE_CODE.sub(" ", text)
    text = _HTML_CODE.sub(" ", text)
    text = _MARKDOWN_LINK.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _HTML_TAG.sub(" ", text)
    text = _CITATION.sub(" ", text)
    return _HANDLE.sub(" ", text)


def is_english_prose(text):
    prose = _prose(text)
    if not any(character.isalpha() for character in prose):
        return True

    if re.search(r"(?m)^\s*(?:#{1,6}\s|[-*+]\s|\d+\.\s|\|)", prose):
        segments = []
        for line in prose.splitlines():
            segments.extend(line.split("|"))
    else:
        segments = [prose]
    for segment in segments:
        sentences = re.split(
            r"(?<=[.!?\u3002\uff01\uff1f\u061f\u0964])\s+|\n{2,}",
            segment,
        )
        if any(not _classify_english(sentence) for sentence in sentences):
            return False
    return True


def _classify_english(prose):
    if not any(character.isalpha() for character in prose):
        return True

    words = _WORDS.findall(prose)
    if len(words) == 1:
        word = words[0]
        if (
            word.casefold() in _AMBIGUOUS_ENGLISH
            or word.casefold() in _COMMON_ENGLISH_TERMS
        ):
            return True
        if word.isascii() and word[:1].isupper():
            return True
    if (
        words
        and len(words) <= 2
        and all(word.casefold() in _COMMON_ENGLISH_TERMS for word in words)
    ):
        return True

    ranked = []
    try:
        ranked = detect_langs(prose)
        detected_english = bool(
            ranked
            and ranked[0].lang == "en"
            and ranked[0].prob >= 0.8
        )
    except (LangDetectException, ValueError):
        detected_english = False
    try:
        classified_language, _ = langid.classify(prose)
    except (TypeError, ValueError, UnicodeError):
        classified_language = ""

    if detected_english:
        return True
    if classified_language == "en" and len(words) <= 3:
        return True
    return (
        classified_language == "en"
        and (not ranked or ranked[0].prob < 0.95)
    )


def is_non_english_only_request(text):
    return bool(_NON_ENGLISH_ONLY.fullmatch(str(text or "")))


class EnglishStreamGuard:
    def __init__(self):
        self.pending = ""
        self.disabled = False

    @staticmethod
    def _boundary(text):
        in_fence = False
        fence_marker = None
        inline_marker_length = None
        index = 0
        while index < len(text):
            marker = next(
                (
                    candidate
                    for candidate in ("```", "~~~")
                    if text.startswith(candidate, index)
                ),
                None,
            )
            if (
                marker is not None
                and inline_marker_length is None
                and (not in_fence or marker == fence_marker)
            ):
                in_fence = not in_fence
                fence_marker = marker if in_fence else None
                index += len(marker)
                if not in_fence:
                    return index
                continue
            character = text[index]
            if not in_fence and character == "`":
                end = index + 1
                while end < len(text) and text[end] == "`":
                    end += 1
                marker_length = end - index
                if inline_marker_length is None:
                    inline_marker_length = marker_length
                elif marker_length == inline_marker_length:
                    inline_marker_length = None
                index = end
                continue
            elif not in_fence and inline_marker_length is None:
                if text.startswith("\n\n", index):
                    return index + 2
                if (
                    character in ".!?\u3002\uff01\uff1f\u061f\u0964"
                    and (
                        index + 1 == len(text)
                        or text[index + 1].isspace()
                    )
                ):
                    return index + 1
            index += 1
        return None

    def feed(self, text):
        if self.disabled:
            return []
        self.pending += text
        released = []
        while True:
            boundary = self._boundary(self.pending)
            if boundary is None:
                break
            segment = self.pending[:boundary]
            self.pending = self.pending[boundary:]
            if not is_english_prose(segment):
                self.disabled = True
                self.pending = ""
                break
            released.append(segment)
        return released

    def finish(self, full_answer):
        if self.disabled:
            return []
        if not is_english_prose(full_answer):
            self.disabled = True
            self.pending = ""
            return []
        remaining = self.pending
        self.pending = ""
        return [remaining] if remaining else []
