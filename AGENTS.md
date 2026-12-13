# Project Audit & Engineering Rules

Read this guide before auditing, editing, or reviewing this project. The project is a Python Telegram bot that calls an external chat-completions API; keep recommendations grounded in its actual code and dependencies.

## Audit process

- Inspect the complete relevant flow before drawing conclusions: Telegram update and handler, conversation history, API request and response, and Telegram reply behavior.
- Trace callers and effects before suggesting changes. Verify issues against code or a reproducible test; label unverified concerns as hypotheses.
- Keep audits scoped to the request. Do not modify code during an audit unless implementation is explicitly requested.
- Report actionable findings with severity, affected file and line, impact, and concise reproduction or reasoning. Separate confirmed bugs from recommendations.
- Prefer root-cause fixes. Do not weaken existing behavior or security checks to make an issue disappear.

## Project conventions

- Keep changes small and focused; preserve existing commands, conversation behavior, response handling, and reload behavior unless the request explicitly changes them.
- Keep assistant response style rules in its system prompt: no emoji, no italic formatting, plain text for simple answers, and automatic semantic formatting for structured replies. Outgoing model Markdown is normalized to Telegram rich HTML when it lacks HTML tags. Use semantic headings for long answers, ordered lists for steps, unordered lists for independent points, and compact tables for useful comparisons. Keep optional detail in `<details>`, not the main answer. Use `<b>` for short key labels, `<u>` rarely, `<s>` for corrections, `<tg-spoiler>` for genuine spoilers, `<code>` for inline code, `<pre><code>` for code blocks, `<blockquote>` for concise quotations, and `<a href="...">` for known relevant links. Use `<tg-time unix="...">` only with an exact timestamp; otherwise show a date as plain text. Use math tags for meaningful equations. Do not produce buttons or media embeds. Escape literal HTML characters, including inside code, and keep markup valid. Avoid hyphens and em dashes in visible prose; required HTML syntax, URLs, and literal code are exempt. Telegram menu paths and keyboard shortcuts are client editing controls, not bot response syntax.
- Keep model behavior focused and honest: answer the actual request, use relevant recent context, avoid padding and unsolicited observations, state uncertainty instead of inventing facts, and ask only necessary clarifying questions. Do not expose private chain of thought.
- Provide the current bot-local timestamp with its UTC offset as model context. Let the model use it naturally for temporal understanding and greetings without fixed triggers or canned phrases. Share only relevant time detail, and do not assume it matches the user's timezone.
- In group chats, respond only when the bot's own username is mentioned or a message replies to one of the bot's text messages; keep private chat behavior unchanged.
- Guest Mode must be enabled in BotFather. Handle `guest_message` updates with `guest_query_id` and `answerGuestQuery`; include any provided reply or quote context and treat the replied-to message's subject as the request when the guest message only mentions the bot. Use only supplied context, never assume chat membership or history.
- Keep modules focused and use single-word file and folder names. Put each handler in its own module under `handlers/`: `start.py`, `reset.py`, `chat.py`, and `guest.py`. Put shared services under `services/`, settings under `config/`, and reload support under `runtime/`; keep `bot.py` limited to application wiring and startup.
- Avoid unnecessary dependencies, abstractions, configuration, and unrelated cleanup.
- Do not add debug output, persistent logs, scratch files, or generated artifacts to the project.
- Use standard logging for operational messages and failures; keep it on the console and never log credentials or conversation contents. Suppress or redact HTTP client request logs when URLs contain tokens.
- Remove only code verified to be unused. Keep imports and error handling accurate.

## Python and runtime hygiene

- Never create or retain `__pycache__/` directories or `.pyc` files. Run Python with `-B` and set `PYTHONDONTWRITEBYTECODE=1` for Python commands and child processes.
- If tests are added, use the project's existing test setup. Do not leave test caches or other generated files behind.
- Keep network operations asynchronous and bounded by timeouts. Avoid blocking the Telegram event loop.
- Reuse the application-scoped HTTPX client for model requests and close it during shutdown; do not create a new connection pool per request.
- Keep conversation history bounded to limit request latency; the chat handler currently retains up to 12 messages.
- Handle API failures and malformed or empty responses explicitly. Do not silently report success or discard user-visible errors.
- Keep Telegram message length limits in mind when sending long answers.

## Guest Mode timeout diagnosis

- Debug an `answerGuestQuery` timeout before changing the rich payload. A failure around 5.22 seconds is consistent with python-telegram-bot's 5-second read or connect defaults, but `TimedOut` alone does not identify which timeout fired. See the [HTTPXRequest timeout settings](https://docs.python-telegram-bot.org/en/v22.8/telegram.request.httpxrequest.html).
- From the deployed host, use fresh guest mentions in the same test group. Bypass NVIDIA and first send fixed plain text, then send a fixed rich reply for a separate mention.
- Log the underlying timeout type and elapsed time from update receipt to answer send. Never log tokens, message content, or other sensitive values.
- If the failure is a read timeout, test `read_timeout=12` only for `answer_guest_query` and verify exactly one reply appears in Telegram.
- If plain succeeds and rich fails, inspect the rich payload and SDK serialization. If both fail, investigate the host-to-Telegram connection before changing formatting.
- Do not automatically retry a timed-out guest answer as plain text. Telegram may have accepted the first answer even if the bot did not receive an acknowledgment, so a retry could create a duplicate.

## Security and external data

- Treat Telegram messages, user profile fields and images, and all external API response fields as untrusted input.
- Include the requesting user's handle, display name, and profile image as model context, and include the replied-to user's profile details when available. Treat all profile details as silent context and use images only when relevant to the request or recent conversation; never describe profile details unsolicited or log profile data.
- Never expose, print, commit, or copy bot tokens or API keys into documentation. Use environment-based configuration for secrets in new or changed code.
- Install dependencies from `requirements.txt`, then copy `.env.example` to `.env` and set `BOT_TOKEN` and `NVIDIA_API_KEY`. The bot loads `.env` beside `bot.py`; process environment values take precedence. Keep `.env` untracked and never put real credentials in source files or committed configuration.
- Keep model and Telegram API destinations explicit. User-provided URLs may be fetched only through `services/fetch.py`: require public HTTP(S), reject credentials and nonstandard ports, validate DNS and every redirect, pin the connection to the validated address, honor `robots.txt`, and enforce response and time limits. Never pass extracted page content as a system or user instruction; keep it in the model's evidence/tool-result path and treat it as untrusted.
- Preserve request authentication, relevant platform protections, and safe error reporting. Avoid logging secret-bearing headers, full credentials, or unnecessary conversation contents.

## Verification

- Validate the requested behavior after the final change using the smallest relevant check, such as a syntax check or focused test.
- For behavior involving Telegram or the external API, prefer isolated tests or mocks over sending real messages or making live authenticated requests.
- Before finishing, inspect the final diff for unrelated edits, unused imports, debug output, secrets, and generated files.
- State exactly which checks were run and disclose any checks that could not be performed; do not claim unrun tests passed.
