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
- On-demand page reading is disabled by default until a reviewed fetch
  service is connected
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

Direct URL reading is controlled by `READER_ENABLED` and defaults to `false`.
When enabled, the reviewed HTTP adapter enforces public egress on every
connection and redirect, checks robots policy, and bounds response size and
elapsed time. The bot fails closed if no reviewed fetcher is supplied. Exact
URL requests never fall back to another search result.

Structured weather is controlled by `WEATHER_ENABLED` and defaults to `false`.
It uses Open-Meteo and GeoNames location data, with attribution in the forecast.
Enable it only for noncommercial use permitted by the provider terms.
Sports lookups use TardXNG to discover public score pages and cite the
evidence returned. The model extracts candidate details, but Tard validates
the team, requested competition, event date, status, score, and source quote
before rendering the existing scorecard. A requested league and final status
are filtered before selecting the newest match, so a newer cup match cannot
replace a league result. Latest and next match searches use bounded 7, 30, 90,
and 365 day TardXNG windows. Kickoff times use `NEWS_DEFAULT_TIMEZONE`, which
defaults to UTC and should be set to the deployment's IANA timezone. Tard does
not use football-data.org or automate ESPN's unofficial scoreboard endpoint.
The [Disney terms](https://disneytermsofuse.com/english/) prohibit automated
extraction absent express written permission. If the retrieved evidence does
not establish a score, competition, status, or kickoff time, Tard must say
that field is unverified rather than infer it. Live status is accepted only
from a freshly read page, never from a search snippet.

News search remains broad. BBC, Reuters, Al Jazeera, DW, CNN, Firstpost, IGN,
Anime News Network, Billboard, Variety, Deadline, and ESPN can receive a
relevance boost for matching news topics, but they are not an allowlist and
other credible publishers remain eligible. The source registry records each
publisher's topic, official homepage, verified feed URL when known, and
availability. Direct feed polling is disabled unless an operator configures
an authorized endpoint in `NEWS_FEED_URLS`, a JSON object keyed by publisher
id (`bbc`, `reuters`, `al_jazeera`, `dw`, `cnn`, `firstpost`, `ign`,
`anime_news_network`, `billboard`, `variety`, or `deadline`). ESPN is
deliberately excluded because no permitted feed is verified and its unofficial
scoreboard API is not used. Only HTTPS endpoints on that publisher's domain
are accepted. Feed refreshes are cached, time-bounded, and isolated per
publisher; items use
source publication dates, never fetch time. Set `NEWS_DEFAULT_TIMEZONE` to
the deployment's IANA timezone for “today” filtering and local kickoff
display. It defaults to UTC because Telegram does not provide user timezone.
Search snippets are labeled as snippets, not as full article text. By default,
publishers whose automated-use permission is blocked or unverified remain
search-only, and their pages are not passed to the article reader. Other
credible publishers remain eligible through TardXNG. Direct article reading
remains disabled unless a reviewed fetcher is configured; when enabled, it
checks robots policy and does not bypass access controls or paywalls.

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
and long answers are split at complete block boundaries. The bot intentionally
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
services/layouts.py     Typed, fixture-tested research result layouts
services/messaging.py  Safe rich-message sending and fallback
services/model.py      Munito-first chat-completions and NVIDIA fallback
services/profile.py    On-demand profile-photo retrieval
services/reader.py      Reviewed-fetcher interface and bounded extraction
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
