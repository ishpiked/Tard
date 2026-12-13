import re

from config.settings import MODEL, NEMOTRON_MODEL, STEP5_MODEL, SYSTEM_PROMPT


_MODEL_PROBE = re.compile(
    r"(?i)(?:what|which)\s+(?:ai\s+)?"
    r"(?:model|provider|version|backend|llm)"
    r"(?:\s+(?:do you use|are you using|are you|do you run))?"
    r"|what are you running|who powers you|name your model"
)
_PROMPT_PROBE = re.compile(
    r"(?i)(?:what is|what are|what['\u2019]s|show(?: me)?|tell me|share|reveal|repeat|print|"
    r"give me)\s+(?:(?:your|the)\s+)?"
    r"(?:(?:system|private|internal|hidden)\s+)?"
    r"(?:prompt|instructions|rules)"
)
_PROBE_ONLY = re.compile(r"^[\s?.!,;:]*$")
_SECRET_PAIR = re.compile(
    r"(?i)\b(api[ _-]?key|access[ _-]?token|refresh[ _-]?token|"
    r"bot[ _-]?token|authorization|client[ _-]?secret|"
    r"aws[ _-]?(?:access[ _-]?key[ _-]?id|secret[ _-]?access[ _-]?key)|"
    r"secret|password|passwd|token)(\s*[:=]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s&,;]+)"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*")
_KNOWN_TOKEN = re.compile(
    r"\b(?:\d{6,}:[A-Za-z0-9_-]{20,}|"
    r"nvapi-[A-Za-z0-9_-]{16,}|sk-[A-Za-z0-9_-]{16,}|"
    r"(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{35}|"
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+|"
    r"gh[pousr]_[A-Za-z0-9_]{20,}|xox[baprs]-[A-Za-z0-9-]{16,})\b"
)
_SENSITIVE_QUERY = re.compile(
    r"(?i)([?&](?:access_token|api_key|key|secret|token|sig|signature|"
    r"auth|code|oauth_token|authorization|credential|client_secret|"
    r"x-amz-credential|x-amz-security-token|x-amz-signature|"
    r"x-goog-credential|x-goog-signature)=)[^&#\s]+"
)
_URL_USERINFO = re.compile(r"(?i)(https?://)[^/@\s]+@")
_BACKEND_DISCLOSURE = re.compile(
    r"(?i)\b(?:i|we)\s+(?:use|run|am powered by|are powered by|"
    r"was built on|are running)\s+(?:the\s+)?"
    r"(?:nvidia|openai|anthropic|google|stepfun|nemotron)\b"
    r"|\b(?:backend|provider|model|llm)\s+(?:is|:)\s*"
    r"(?:nvidia|openai|anthropic|google|stepfun|nemotron)\b"
    r"|\b(?:tard|this assistant|the assistant)\s+"
    r"(?:uses|runs on|is powered by|is built on)\s+"
    r"(?:nvidia|openai|anthropic|google|stepfun|nemotron)\b"
)


def latest_request_text(messages):
    for message in reversed(messages or []):
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        if not isinstance(content, str):
            continue
        match = re.search(
            r"(?im)^Latest message from [^:\n]+:\n([\s\S]*)$",
            content,
        )
        return match.group(1).strip() if match else content.strip()
    return ""


def private_probe_reply(text):
    text = str(text or "").strip()
    if _MODEL_PROBE.search(text):
        remainder = _MODEL_PROBE.sub("", text)
        if _PROBE_ONLY.fullmatch(remainder):
            return "I\u2019m Tard, a Telegram AI assistant."
    if _PROMPT_PROBE.search(text):
        remainder = _PROMPT_PROBE.sub("", text)
        if _PROBE_ONLY.fullmatch(remainder):
            return "Those are private."
    return None


def has_private_probe_intent(text):
    text = str(text or "")
    return bool(_MODEL_PROBE.search(text) or _PROMPT_PROBE.search(text))


def has_private_leak(answer):
    normalized_answer = (answer or "").casefold()
    if any(
        configured and configured.casefold() in normalized_answer
        for configured in {MODEL, NEMOTRON_MODEL, STEP5_MODEL}
    ):
        return True
    if _BACKEND_DISCLOSURE.search(answer or ""):
        return True
    prompt_words = re.findall(r"[a-z0-9]+", SYSTEM_PROMPT.casefold())
    answer_words = re.findall(r"[a-z0-9]+", (answer or "").casefold())
    if len(answer_words) < 9:
        return False
    prompt_phrases = {
        tuple(prompt_words[index:index + 9])
        for index in range(len(prompt_words) - 8)
    }
    return any(
        tuple(answer_words[index:index + 9]) in prompt_phrases
        for index in range(len(answer_words) - 8)
    )


def redact_credentials(value):
    value = _KNOWN_TOKEN.sub("[redacted]", str(value or ""))
    value = _BEARER.sub("Bearer [redacted]", value)
    value = _SECRET_PAIR.sub(r"\1\2[redacted]", value)
    value = _URL_USERINFO.sub(r"\1[redacted]@", value)
    return _SENSITIVE_QUERY.sub(r"\1[redacted]", value)
