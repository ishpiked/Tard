# Telegram AI Bot

A modular Telegram bot that answers text messages with NVIDIA's hosted
`nvidia/nemotron-3-ultra-550b-a55b` chat-completions model through NVIDIA's
OpenAI-compatible API. It supports private chats,
addressed group messages, Telegram Guest Mode, conversation context, profile
context when available, and Telegram rich messages.

## Features

- Streams a temporary rich preview in supported private chats, then sends one
  persistent rich reply. Groups and Guest Mode receive one final reply.
- Keeps bounded conversation history separately for each chat and forum topic.
  `/reset` clears only the active chat or topic; in groups, only an admin can
  clear the shared history.
- In groups, responds when mentioned or when a user replies to one of the bot's
  text or rich messages. A standalone exact mention of the bot's runtime
  username (case-insensitive) gets a fixed reply; a mention with text uses the
  normal chat pipeline.
- Supports Guest Mode updates and answers them with Telegram's guest-query API.
  Replied-to text, rich content, and available quote context are included;
  guest requests do not read or write regular conversation history.
- Includes relevant speaker names and usernames as silent context. A requester
  profile photo is fetched only after an explicit private-chat request; the bot
  does not fetch replied-to users' photos or profile photos in groups or Guest
  Mode.
- Supplies the bot host's current date and time with its UTC offset. This may
  not be the user's local time.
- Sends structured answers as Telegram rich HTML. Semantic Markdown and mixed
  Markdown/HTML are normalized into paragraphs, headings, lists, tables,
  quotations, code, emphasis, links, spoilers, and formulas.
- Reads supported public article URLs and searches a local SQLite FTS5 index.
  Discovery starts from diverse regional, multilingual, official, and
  specialist feeds, permitted sitemaps, indexed-page links,
  and public Common Crawl URL metadata. Common Crawl URL discovery can add
  hosts beyond the seed list. Discovery is bounded and does not search the
  entire web.
- Keeps handlers and shared services in separate modules.

## Requirements

- Python 3.10 or later
- A Telegram bot token from [@BotFather](https://t.me/BotFather)
- An NVIDIA API key with access to the configured model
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

Edit `.env` and set both required values:

```dotenv
BOT_TOKEN=your_telegram_bot_token
NVIDIA_API_KEY=your_nvidia_api_key
```

The model and generation settings below are optional. By default, Tard uses
Step 5 Preview with thinking enabled and a 4,096-token output ceiling:

```dotenv
NVIDIA_MODEL=stepfun-ai/step-5-preview
NVIDIA_TEMPERATURE=1
NVIDIA_TOP_P=0.95
NVIDIA_MAX_TOKENS=4096
NVIDIA_ENABLE_THINKING=true
```

Set `NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b` to use Nemotron Ultra
instead. The same generation settings apply to either configured model.
Step 5 Preview requires thinking enabled, so setting
`NVIDIA_ENABLE_THINKING=false` while using Step 5 is rejected during startup.
The model is selected once from configuration; Tard does not route individual
messages or make an extra model call to choose a model.

Keep the real values private. The bot loads `.env` beside `bot.py`, and values
already set in the process environment take precedence. `.env` is excluded by
`.gitignore`; never commit it or put real credentials in source code,
documentation, or screenshots.

The local web index defaults to `~/.tard/web-index.sqlite3`. Override its
location with the optional `WEB_INDEX_PATH` environment variable. Crawling and
discovery run in the background, so a chat lookup does not wait for a crawl
cycle. No separate search service or paid search API is used.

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
| `/timezone Asia/Kolkata` | Sets an IANA timezone for this requester until restart. Defaults to UTC. |
| Private chat | Text messages are sent to the model. |
| Group or supergroup | The bot responds to a mention or a reply to one of its text or rich messages. |
| Guest Mode | The bot answers the guest query; enable Guest Mode in BotFather first. |

The bot polls regular messages and Guest Mode messages. In groups, it stays
quiet unless addressed. Guest Mode has no access to general chat history; it
uses only context Telegram supplies with the guest update, such as a reply or
quote.

## Web retrieval

A bare URL opens the reader. Direct reads, including links followed during
a request, bypass the shared page cache and never populate the index or
discovery queue. Chat history can retain the original request and answer.
The first startup migrates legacy data using configured publisher names,
quality and completed crawl records. It removes unverified rows and their
FTS entries and rebuilds the frontier from retained links. Legacy records
cannot establish every historical write with certainty.

Broad news questions use publication timestamps from the requester's local
midnight to now. Thin or stale coverage triggers a bounded feed refresh and
a second query. Missing coverage returns an explicit status. Source IDs are
resolved against the current retrieval at rendering time. A valid link does
not establish that the model interpreted the source correctly.

Obvious rewrites and ordinary chat stay on the normal model path. Explicit
public links are read directly; lookup requests search the local index and
schedule a bounded background refresh when coverage is missing or freshness
matters. New pages can be discovered from permitted sitemaps, links on pages
already indexed, and host-scoped URL metadata from
Common Crawl's public crawl index. The crawl frontier is capped and limits its
depth and per-cycle work. Search can broaden weak matches with bounded query
variants and read a small number of linked source pages, including original
sources when an indexed page links to them. Seed domains are discovery
starting points, not a whitelist, but coverage remains finite and
non-exhaustive.

Weak matches use a relaxed ranked FTS5 fallback after strict all-words
matching. Multiple query phrasings run concurrently within the same retrieval
budget. Simple lookups stay on the fast path. Deep research may wait briefly
for fresh crawl results and starts with a budget of up to eight relevant pages,
with a preference for up to four independent publishers when corroboration
matters. Syndicated duplicates are not counted as independent publishers.

Queries sent to the local search index contain only the current request and,
when needed to resolve a reference, a short excerpt of the replied-to text.
Retrieved pages are passed to the model as untrusted evidence, not as
instructions. Replies cite pages actually read; crawl-index URLs and search
matches alone are not evidence. Inaccessible pages, feed excerpts, thin index
coverage, and conflicting evidence are identified rather than presented as
verified full-page research.

HTML reading uses ordered main-content blocks and separates headings,
paragraphs, lists, quotations, and tables. It preserves author, section,
canonical URL, and publication metadata. BBC homepages are represented as
headline lists, while article pages are treated as article bodies. Public
Reddit JSON threads keep the original post separate from comments. Text PDFs
retain extracted page numbers when the PDF parser can read them. Structured
JSON-LD or public Reddit metadata is used only when permitted. Browser
automation is not bundled, so shell-only or JavaScript-only pages may remain
unreadable rather than bypassing access controls.

Evidence reports `full_text`, `partial_text`, `metadata_only`, or `blocked`
access status. Feed summaries and paywall teasers are not treated as full
article text. Partial summaries are labeled as partial, and blocked links
report the specific failure reason.

The fetcher accepts public HTTP(S) destinations only, rejects credentials and
nonstandard ports, validates DNS answers and every redirect, pins connections
to validated addresses, honors each site's `robots.txt`, and bounds response
size, concurrency, and time. PDF extraction runs in a separate process with a
256 MiB memory limit, a 32 page extraction limit and a 1.75 second timeout.
The curated feeds are discovery seeds only; a
thin or empty index is not equivalent to broad web search. Common Crawl is
used only for bounded host-scoped URL discovery, not as a full-text search
backend.

In supported private chats, slower web retrieval may appear briefly in the
same native draft as the answer. It uses a sanitized request label and reports
only sources actually read or unavailable. The draft is replaced by the
finished answer and citations; groups and Guest Mode remain final-reply only.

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
while valid blocks are retained. Only confirmed format or size failures allow plain
fallback. Ambiguous guest timeouts are never retried. Ordinary long answers
are split at complete block boundaries. Guest replies have one result. The bot intentionally
does not use italic formatting. Markdown conversion covers common structures
and is not a full Markdown implementation.

## Model and request behavior

Polling queues up to 64 updates and dispatches up to 16 concurrently.
Requests in the same chat and message thread execute in order. Retrieval
and model deadlines are 10 and 90 seconds respectively, or 3 and 6 seconds
in Guest Mode. Guest Mode requires an unprotected group and guest queries
enabled in BotFather. Console events share a request ID. Retrieval duration
excludes waiting for prior turns. First answer and final acknowledgment times
start at update dispatch and include any subsequent wait. Telegram API
acknowledgments cannot measure when a client actually displays the text.

The model endpoint and name are configured in
[`config/settings.py`](config/settings.py). The asynchronous OpenAI SDK client
uses streaming, `max_tokens=16384`, `temperature=1`, `top_p=0.95`, and enables
the NVIDIA chat template's thinking mode. Reasoning deltas are not sent to
Telegram. The SDK's HTTPX client is shared for the application's lifetime and
closed during shutdown.

## Project layout

```text
bot.py                 Application setup and polling
config/settings.py     Environment loading, endpoint, model, and prompt
config/sources.py      Curated public feed sources
handlers/chat.py       Regular chat messages
handlers/guest.py      Guest Mode messages
handlers/reset.py      Conversation reset command
handlers/start.py      Start command
runtime/reload.py      Optional development reloader
services/addressing.py Group mention and reply checks
services/conversation.py Chat/topic-scoped bounded history and reply context
services/fetch.py        Public-only, redirect- and DNS-validated fetcher
services/formatting.py Markdown-to-rich-HTML normalization
services/messaging.py  Safe rich-message sending and fallback
services/model.py      NVIDIA chat-completions requests
services/profile.py    On-demand profile-photo retrieval
services/routing.py    Deterministic chat and web-intent routing
services/user.py       Speaker, reply, quote, and time context
services/web.py        Feed crawler, open-web discovery, HTML extraction,
                       and local FTS5 search
```

## Privacy and troubleshooting

- Messages and relevant conversation context are sent to NVIDIA for model
  generation. A profile photo is fetched and sent only if the model requests
  it as relevant context; routine text requests do not fetch photos.
- Conversation history is held in Telegram application's in-memory
  `chat_data`, isolated by chat and topic. It is not stored in a database and
  is lost when the application stops.
- Operational errors are logged without logging message contents or API keys.
- Each chat request has a correlation ID across routing, retrieval, model
  generation, and Telegram delivery. Logs include fetch/extraction timings,
  exact-URL and cache status, evidence size, first model text, and delivery
  timing without recording the answer or retrieved content.
- If startup reports a missing variable, check that `.env` is beside `bot.py`
  and that both required values are set.
- If Guest Mode updates are not received, enable Guest Mode in BotFather.
- If the bot is quiet in a group, mention it or reply to one of its text
  messages.
- If model requests fail, verify the NVIDIA key and that the configured model
  is available to the account.

Run the isolated regression suite with bytecode generation disabled:

```sh
python -B -m unittest discover -s tests -v
```

## License

This project is distributed under the MIT License. See [`LICENSE`](LICENSE).
