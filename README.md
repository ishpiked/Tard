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
  normal chat pipeline. The optional `@tard` alias is disabled unless an
  operator verifies that Telegram resolves it to this bot and sets
  `TARD_USERNAME_ALIAS_VERIFIED=true`.
- Answers in English regardless of the input language. Model and private
  instruction probes use fixed, brief replies; credentials are redacted before
  conversation content is sent to the model.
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

`TARD_USERNAME_ALIAS_VERIFIED` defaults to `false`. Set it to `true` only after
checking that Telegram actually resolves `@tard` to this bot. Code support
cannot make Telegram deliver group or Guest Mode updates for an unassigned
username.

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

### Topic search

Set `SEARCH_PROVIDER` in the untracked `.env` file and restart the bot.
Choose `mwmbl`, `jina`, or `mwmbl,jina` to enable at most two discovery
providers; the default is `off`.

| SEARCH_PROVIDER | Behavior |
| --- | --- |
| `off` (default) | SQLite FTS5 plus background feed and crawl refreshes; no broad search provider. |
| `mwmbl` | [Mwmbl anonymous API](https://developer.mwmbl.org/), no key or automatic billing. One request per second per process. IP quotas apply. |
| `jina` | [Jina Search](https://docs.jina.ai/) with explicit opt in and monthly limits. |
| `mwmbl,jina` | Run both enabled providers concurrently within the same retrieval deadline. Jina remains opt in and quota capped. |

An explicit search uses enabled broad-web providers even when the local index
has a hit. Weak or stale local matches also trigger discovery. Feed and crawl
refreshes run only in the background, never as part of a live request. News
and sports requests use the current local index; feed entries and search
results are leads, never evidence. Tard reads provider results with its safe
reader and cites only relevant, readable pages for that request. Direct URLs,
quoted context, history and detected sensitive queries stay out of external
search. Filtering cannot recognize every personal detail. Only use public
topics with search enabled. No provider request runs for ordinary conversation.
Discovery is bounded to one shared 5.8-second deadline, with a single
cleaner-query retry when evidence is weak. Tard tries query phrasings in
parallel for local index matching, and reads up to four pages for a fast
lookup or eight for deep research, preferring four independent publishers
when corroboration is useful. Guest requests use one query and up to four
pages within 2.2 seconds. Search snippets are discarded. An independent
index has coverage gaps and time-sensitive claims still need supporting
evidence.

`RSS_DISCOVERY_ENABLED=false` disables feed refreshes. Set
`WEB_CRAWLER_ENABLED=false` to disable the background crawler as well. With
`SEARCH_PROVIDER=off` and both settings false, requests use only already
indexed pages and clearly report when they cannot verify relevant evidence.
Failing feeds are persisted in a per-source backoff, starting at two refresh
intervals and growing exponentially up to 24 hours; a successful feed read
clears its backoff.

Jina Search requires `JINA_API_KEY`, positive `JINA_SEARCH_MONTHLY_CALLS`
and a `JINA_SEARCH_MONTHLY_TOKENS` budget of at least 10000. All three are
required in addition to selecting `jina`. Each attempt reserves 10000 tokens
and one call in SQLite before sending. Search requests ask for five results
without page content. Failed attempts consume the reservation.
Counters are per index file and UTC month. Restoring or replacing that file
can reset them. This caps reserved tokens, not currency or other API clients.
Use a separately limited account for provider side billing controls.

Optional anonymous Jina Reader is off unless `JINA_READER_HOSTS` lists exact
trusted public hostnames, separated by commas. Only unredirected public HTTPS
provider leads with boilerplate qualify after a permitted fetch. User links,
query strings and detected restricted pages never qualify. Reader gets no
API key, chat context, cookies or credentials.

### Reddit

Post and comment permalinks use the guarded public reader. Where authorized,
set both `REDDIT_ACCESS_TOKEN` and `REDDIT_USER_AGENT` for the fixed OAuth
[Reddit Data API](https://support.reddithelp.com/hc/en-us/articles/16160319875092-Reddit-Data-API-Wiki).
Use an approved registered client and a descriptive agent. Rotate expiring
tokens outside the bot and restart it. Access failures do not trigger proxy
fallback. The original post needs a readable body. Ask about the discussion
in the next turn to fetch up to five individually cited comments in that
chat and thread. Guest requests must supply the link or reply context again.
A comment permalink targets that comment. Removed or inaccessible content
produces a status instead of a summary.

### Index and evidence

A bare URL opens the reader. Direct reads, including links followed during
a request, bypass the shared page cache and never populate the index or
discovery queue. Chat history can retain the original request and answer.
The first startup migrates legacy data using configured publisher names,
quality and completed crawl records. It removes unverified rows and their
FTS entries and rebuilds the frontier from retained links. Legacy records
cannot establish every historical write with certainty.

Broad news questions use publication timestamps from the requester's local
midnight to now. Headlines are read from the local index only; background
feed and crawl refreshes never delay or extend a live request. Missing
coverage returns an explicit status. Source IDs are resolved against the
current retrieval at rendering time. A valid link does not establish that
the model interpreted the source correctly.

Obvious rewrites and ordinary chat stay on the normal model path. Explicit
public links are read directly; lookup requests search the local index and,
when enabled, the configured broad-web providers. The periodic background
crawler discovers pages from permitted sitemaps, links on pages
already indexed, and host-scoped URL metadata from
Common Crawl's public crawl index. The crawl frontier is capped and limits its
depth and per-cycle work. Search can broaden weak matches with bounded query
variants and read a small number of linked source pages, including original
sources when an indexed page links to them. Seed domains are discovery
starting points, not a whitelist, but coverage remains finite and
non-exhaustive.

Weak matches use a relaxed ranked FTS5 fallback after strict all-words
matching. Multiple query phrasings run concurrently within the same retrieval
budget. Simple lookups stay on the fast path. Deep research starts with a
budget of up to eight relevant pages, with a preference for up to four
independent publishers when corroboration matters. Syndicated duplicates are
not counted as independent publishers.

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
explain what was not readable without exposing raw fetch errors. A `robots`
denial means the reader stopped before requesting the page; a missing robots
file and a temporary policy failure remain distinct. The reader applies the
most-specific matching rule, allows ties, and rechecks policy after redirects.
An exact URL is marked read only when that URL returned extractable content.
An exact previously indexed copy may support a response after a temporary
failure; an explicitly restricted page can use only a matching publisher feed
excerpt, which is labeled and never summarized as the full article. A page
response with status 429 is retried once only when `Retry-After` fits the
active request budget; a rate-limited robots policy remains a temporary failure.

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
in Guest Mode. Ordinary topic searches limit synthesis to 20 seconds outside
Guest Mode. Simple headline synthesis has a separate 5 second deadline
(2.5 for guests), then falls back to cited titles. Startup logs the checkout
SHA and a source fingerprint. The SHA alone excludes uncommitted changes.
Discovery logs report provider attempts, leads and extracted pages. The
request summary separates retrieval, generation and final delivery times.
Direct page reads also log DNS, robots, network and extraction timings.
Headline fallbacks include each story's title, publisher, publication date
and individual citation.
Guest Mode requires an unprotected group and guest queries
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
services/search.py     Topic selection, lead ranking and retry
services/providers.py  External API clients and quota enforcement
services/reddit.py     Thread links, public HTML and authorized API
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
