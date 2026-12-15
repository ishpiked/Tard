# Telegram AI Bot

A modular Telegram bot that answers text messages with Munito's
OpenAI-compatible chat-completions API and keeps NVIDIA as a final backup. It
supports private chats,
addressed group messages, Telegram Guest Mode, conversation context, profile
context when available, and Telegram rich messages.

## Features

- Sends one final answer after buffering the model's streamed response. A
  Telegram typing indicator is shown while the answer is being generated.
- Keeps bounded conversation history separately for each chat and forum topic.
  `/reset` clears only the active chat or topic; in groups, only an admin can
  clear the shared history.
- In groups, responds when mentioned or when a user replies to one of the bot's
  text or rich messages.
- Supports Guest Mode updates and answers them with Telegram's guest-query API.
  Replied-to text, rich content, and available quote context are included;
  guest requests do not read or write regular conversation history.
- Includes relevant speaker names and usernames as silent context. Profile
  photos are fetched only when the model determines that seeing one is needed.
- Supplies the bot host's current date and time with its UTC offset. This may
  not be the user's local time.
- Sends structured answers as Telegram rich HTML. Semantic Markdown and mixed
  Markdown/HTML are normalized into paragraphs, headings, lists, tables,
  quotations, code, emphasis, links, spoilers, and formulas.
- Keeps handlers and shared services in separate modules.

## Requirements

- Python 3.10 or later
- A Telegram bot token from [@BotFather](https://t.me/BotFather)
- A Munito API key with access to the configured models
- An optional NVIDIA API key for final fallback
- A TardXNG API key for live web search
- Guest Mode enabled in BotFather if you want to handle Guest Mode updates

Dependencies are pinned in [`requirements.txt`](requirements.txt).

## Setup

Run these commands from the project root.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

### macOS or Linux

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set the required values:

```dotenv
BOT_TOKEN=your_telegram_bot_token
MUNITO_API_KEY=your_munito_api_key
SEARXNG_API_KEY=your_tardxng_api_key
```

The Munito model order is configurable. By default, Tard tries these models
in this order:

```dotenv
MUNITO_MODELS=deepseek-ai/deepseek-v4.1-flash-1017,deepseek-ai/deepseek-v4-flash,munito/deepseek-v4.1-flash-1017-abliterated,zai-org/glm-5.3-flash,qwen/qwen4-35b-a3b,thinkingmachines/inkling-2-mini,google/gemma-4-12b
```

`MUNITO_TOOL_MODELS` and `MUNITO_IMAGE_MODELS` restrict tool and image requests
to models that are verified for those capabilities. They default to the
primary Munito model. NVIDIA remains optional and is used only after Munito's
attempt budget is exhausted or Munito reports a provider-wide outage:

```dotenv
NVIDIA_API_KEY=your_nvidia_api_key
NVIDIA_MODEL=stepfun-ai/step-5-preview
```

The NVIDIA model and generation settings below are optional. By default, the
backup uses Step 5 Preview with thinking enabled and a 4,096-token output
ceiling:

```dotenv
NVIDIA_MODEL=stepfun-ai/step-5-preview
NVIDIA_TEMPERATURE=1
NVIDIA_TOP_P=0.95
NVIDIA_MAX_TOKENS=4096
NVIDIA_ENABLE_THINKING=true
```

Set `NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b` to use Nemotron Ultra
instead. The same generation settings apply to either configured backup model.
Step 5 Preview requires thinking enabled, so setting
`NVIDIA_ENABLE_THINKING=false` while using Step 5 is rejected during startup.
Nemotron Ultra is selectable only through configuration; Tard never adds it
as another automatic retry.

The default request deadline is 90 seconds, with 30 seconds reserved for the
NVIDIA backup. Munito model caps honor `Retry-After` and move to the next
compatible model while time remains. Provider-wide Munito failures skip the
remaining Munito models and use NVIDIA directly.

A capped Munito model is cooled down for 60 seconds by default. Set
`MODEL_COOLDOWN_SECONDS` to change that interval. Empty streams are retried
once within the active request deadline.

Keep the real values private. The bot loads `.env` beside `bot.py`, and values
already set in the process environment take precedence. `.env` is excluded by
`.gitignore`; never commit it or put real credentials in source code,
documentation, or screenshots.

Tard uses `https://tardxng.onrender.com` by default. Set
`TARDXNG_BASE_URL` only when using another approved TardXNG origin. Search
requests use the bearer key, never include it in the URL, and do not follow
redirects with the bearer token. Search results are untrusted evidence and
are cited only when they are supplied for the current request.
Searches for “today” filter publication timestamps against the bot process's
local calendar date. No per-user timezone is stored, so the host timezone is
the documented fallback; the provider's rolling `time_range=day` is only a
retrieval hint.

In private chats, search progress is shown in the existing rich draft and
replaced by streamed answer text. Member groups use typing plus the final
answer. Guest Mode keeps its existing final-only reply by default.
`GUEST_STREAM_EDIT_ENABLED=true` enables the inline edit path only after the
same guest reply can be edited in a live eligible group.

## Run

Start the bot from the project root:

```sh
python -B bot.py
```

On Windows, `py -B bot.py` can be used instead. The `-B` flag prevents Python
from writing bytecode files.

For development, enable the file watcher to restart the bot when Python files
change:

```sh
python -B bot.py --reload
```

Stop the bot with `Ctrl+C`.

## Render deployment

The root [`render.yaml`](render.yaml) defines one free Python web service.
Render installs `requirements.txt` with:

```sh
pip install -r requirements.txt
```

It starts the existing bot entry point with:

```sh
python -B bot.py
```

Render supplies `PORT`; Tard binds the health listener to `0.0.0.0:$PORT` in
the same process and event loop as the Telegram poller. `/healthz` returns
`503` until the application and updater are running, returns `503` after
polling stops, and returns only a short status body with
`Cache-Control: no-store`. The listener makes no upstream requests. PTB handles
`SIGTERM`, stops polling, and runs the existing shutdown hooks before the
listener closes.
These flags report local lifecycle, not Telegram API reachability: PTB keeps
its updater running while retrying failed `getUpdates` calls, so health can
remain `200` during repeated network errors.
Reload mode is rejected in a Render environment.

The Blueprint pins Python `3.12.10` and binds these exact environment names
from `.env.example`: `BOT_TOKEN`, `MUNITO_API_KEY`, optional `NVIDIA_API_KEY`,
`TARDXNG_BASE_URL`, and `SEARXNG_API_KEY`. Render prompts for the `sync: false`
values; enter secrets in the Render environment settings, not in this
repository. Leave `NVIDIA_API_KEY` blank to keep Munito as the only provider.
TardXNG remains the configured search service. The Telegram token is never
stored in Cloudflare.

The bot logs `RENDER_GIT_COMMIT` at startup when Render provides it. Render's
filesystem is ephemeral: local files do not survive restart, spin-down, or
redeploy. The bot currently has no local-file database; conversation history
is held in memory and is lost on restart. No durable storage is required for
the current behavior. Use an external database only if history must survive
restarts.

### Single-owner polling cutover

Telegram long polling must have one owner per bot token. Render normally uses
zero-downtime deploys: the new instance starts before Render sends `SIGTERM`
to the old one, which can be about 60 seconds later. `numInstances: 1` does
not prevent this overlap. The Blueprint disables automatic deploys, but that
does not change Render's manual deployment strategy.

For the initial cutover, stop the existing poller and confirm it has exited
before deploying or starting this service. For every later release or
restart, stop or suspend the running Render service first and confirm its
poller has exited; only then trigger a manual deploy and start the new
instance. Do not use an active zero-downtime deploy, restart, rollback, or a
second service with the same token. If Render cannot keep the service stopped
before the new instance starts, do not deploy through that workflow. A single
authenticated webhook transport could be designed as a separate change if a
stop-before-start rollout is unacceptable; this deployment keeps polling.

### Free-plan availability

Render free web services can spin down after 15 minutes without inbound
traffic, take about a minute to wake, and may restart at any time. The
Cloudflare check below is best-effort warm-up and monitoring, not an uptime
guarantee. It can also keep the service active for much of the month and use
nearly all of the shared 750 free instance hours. Sleep, restarts, trigger
delays, and the workspace-wide free-hours quota still apply. Use a paid Render
web service or an existing always-on host if continuous availability is
required. A paid plan does not remove the single-poller cutover requirement.

## Cloudflare health monitor

The root [`wrangler.toml`](wrangler.toml) configures the cron-only
[`cloudflare/worker.mjs`](cloudflare/worker.mjs) Worker to run every ten
minutes in UTC. It makes one bounded, uncached `GET` to the configured Render
origin's `/healthz`, does not follow redirects, logs status and elapsed time,
and fails the scheduled invocation on a non-2xx response or timeout. It has
no `fetch` handler or public proxy. The origin is intentionally not pinned in
the repository because no staging bot origin is verified. Before deploying,
set the non-secret `RENDER_ORIGIN` Worker variable to the authorized staging
service origin in Cloudflare's Worker settings.

Run the mock-based Worker tests locally with:

```sh
node --test tests/test_worker.mjs
```

To exercise Wrangler's local scheduled-event route against an authorized
staging Render origin, supply that origin as a local binding:

```sh
npx wrangler dev --var "RENDER_ORIGIN:https://YOUR-VERIFIED-SERVICE.onrender.com"
curl.exe "http://127.0.0.1:8787/cdn-cgi/local/scheduled?cron=*/10+*+*+*+*"
```

The test suite covers mocked `200`, `503`, and timeout outcomes without
calling Render. After an authorized staging deployment, use
`npx wrangler tail tard-render-health` or the Cloudflare dashboard's Worker
logs. In the Worker dashboard, **Settings > Trigger Events > View events**
shows recent Cron invocations. Verify those events and the
`render_health_check` status and elapsed-time records in Worker logs.

## Commands and chat behavior

| Command or context | Behavior |
| --- | --- |
| `/start` | Generates a brief welcome response. |
| `/reset` | Clears the active chat or forum topic's in-memory conversation history. In groups, only administrators can clear the shared history. |
| Private chat | Text messages are sent to the model. |
| Group or supergroup | The bot responds to a mention or a reply to one of its text or rich messages. |
| Guest Mode | The bot answers the guest query; enable Guest Mode in BotFather first. |

The bot publishes its `/start` and `/reset` slash menu automatically during
startup. `/reset` remains restricted to group administrators. The menu uses
Telegram's default command scope and is verified with `getMyCommands`.

The bot polls regular messages and Guest Mode messages. In groups, it stays
quiet unless addressed. Guest Mode has no access to general chat history; it
uses only context Telegram supplies with the guest update, such as a reply or
quote.

## Rich formatting

The assistant chooses formatting from the response structure rather than
requiring trigger words. Short direct answers stay simple. Multi-step
instructions use ordered lists, independent points use unordered lists, longer
answers can use headings, and useful comparisons can use compact tables.
Optional details may be collapsed. Code, concise quotations, meaningful
equations, known links, and exact timestamps use their corresponding rich
formats.

The sender validates rich HTML before calling Telegram. Unsupported tags and
unsafe attributes are rejected; buttons and media embeds are not generated.
When one formatted block is malformed, that block is reduced to readable text
while valid blocks are retained. Telegram rejections fall back to plain text,
and long answers are split at complete block boundaries. Compact comparisons
use native tables; wide comparisons become labeled rows. The bot intentionally
does not use italic formatting. Markdown conversion covers common structures
and is not a full Markdown implementation.

## Model and request behavior

The provider endpoints and model order are configured in
[`config/settings.py`](config/settings.py). Tard uses one asynchronous OpenAI
SDK client per provider, streaming responses, and the configured generation
settings. NVIDIA-specific chat-template parameters are sent only on the NVIDIA
path. Reasoning deltas are not sent to Telegram. Provider HTTPX clients are
shared for the application's lifetime and closed during shutdown.

## Project layout

```text
bot.py                 Application setup and polling
config/settings.py     Environment loading, endpoint, model, and prompt
handlers/chat.py       Regular chat messages
handlers/guest.py      Guest Mode messages
handlers/reset.py      Conversation reset command
handlers/start.py      Start command
runtime/reload.py      Optional development reloader
services/addressing.py Group mention and reply checks
services/conversation.py Chat/topic-scoped bounded history and reply context
services/formatting.py Markdown-to-rich-HTML normalization
services/messaging.py  Safe rich-message sending and fallback
services/model.py      Munito-first chat-completions and NVIDIA fallback
services/profile.py    On-demand profile-photo retrieval
services/search.py     Bounded TardXNG search and evidence formatting
services/user.py       Speaker, reply, quote, and time context
```

## Privacy and troubleshooting

- Messages and relevant conversation context are sent to Munito for model
  generation, with NVIDIA used only as configured backup. A profile photo is
  fetched and sent only if the model requests
  it as relevant context; routine text requests do not fetch photos.
- Conversation history is held in Telegram application's in-memory
  `chat_data`, isolated by chat and topic. It is not stored in a database and
  is lost when the application stops.
- Operational errors are logged without logging message contents or API keys.
- Startup and each delivered answer log the running commit SHA when the host
  provides one or the Git worktree is clean. Dirty or unavailable builds are
  identified as unknown rather than being attributed to an outdated commit.
- Search logs include redacted engine health and result counts at publication
  date, relevance, and requested-fact filtering stages; they do not log result
  snippets or conversation text.
- If startup reports a missing variable, check that `.env` is beside `bot.py`
  and that `BOT_TOKEN` and `MUNITO_API_KEY` are set.
- If Guest Mode updates are not received, enable Guest Mode in BotFather.
- If the bot is quiet in a group, mention it or reply to one of its text
  messages.
- If model requests fail, verify the Munito key and configured model order.
  If NVIDIA fallback is expected, also verify `NVIDIA_API_KEY` and
  `NVIDIA_MODEL`.

Run the isolated regression suite with bytecode generation disabled:

```sh
python -B -m unittest discover -s tests -v
```

## License

This project is distributed under the MIT License. See [`LICENSE`](LICENSE).
