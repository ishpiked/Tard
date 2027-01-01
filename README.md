# Telegram AI Bot

A modular Telegram bot that answers text messages with Munito's
OpenAI-compatible chat-completions API and keeps NVIDIA as a final backup. It
supports private chats,
addressed group messages, Telegram Guest Mode, conversation context, profile
context when available, and Telegram rich messages.

## Features

- Streams rich drafts in private chats and edits a single guest reply as
  text arrives. Ordinary groups see typing and one final answer.
- Responds to the speaker's mood and interests. Celebrating a win, venting,
  sharing a joke and asking for a fix call for different responses.
- Keeps bounded conversation history separately for each chat and forum topic.
  `/reset` clears only the active chat or topic; in groups, only an admin can
  clear the shared history.
- Processes up to 16 requests concurrently. Requests from one user run in
  order, with at least one second between start times. A reply that takes
  longer than a second adds no further pacing delay before the next request.
- In groups, responds when mentioned (by bot username or the `@tard` alias) or when a user replies to one of the bot's
  text or rich messages.
- Follows recent group discussion by topic and distinguishes members even when
  their names match or change. Searchable history requires `/memory on`.
- Reads photos, image documents, YouTube captions and uploaded subtitles.
- Notices when Tard joins or a person arrives. Arrival replies are generated
  through the normal model and rich-message pipeline. Native user mentions are
  used for new members, and short join bursts are grouped into one reply.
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
- Optional Rasp credentials for search discovery, OpenRouter for public clips and Groq for speech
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
```

Munito, NVIDIA and Groq each accept two independent credentials. Configure these in the
environment of the running service. Leave unused keys blank.

| Provider | Primary | Backup | Used for |
| --- | --- | --- | --- |
| Munito | `MUNITO_API_KEY` | `MUNITO_API_KEY_2` | Chat, images, video and OCR |
| NVIDIA | `NVIDIA_API_KEY` | `NVIDIA_API_KEY_2` | Backup chat completions |
| Groq | `GROQ_API_KEY` | `GROQ_API_KEY_2` | Transcription and English speech |
| OpenRouter | `OPENROUTER_API_KEY` | | Native NVIDIA video for public clips |

One Munito key is required at startup. Groq is needed for speech features.
Identical keys are used only once. A rejected credential, rate limit, connection
failure or transient server error can switch the request to the second key.
Invalid inputs are not retried on a different key. Retry delays apply to the
affected credential or model. The model request deadline and attempt budget
still cover all chat attempts. A timed out generation may have been processed
by the provider before failover.

The Munito model order is configurable. By default, Tard tries these models
in this order:

```dotenv
MUNITO_MODELS=deepseek-ai/deepseek-v4.1-flash-1017,deepseek-ai/deepseek-v4-flash,munito/deepseek-v4.1-flash-1017-abliterated,zai-org/glm-5.3-flash,qwen/qwen4-35b-a3b,thinkingmachines/inkling-2-mini,google/gemma-4-12b
```

`MUNITO_TOOL_MODELS` and `MUNITO_IMAGE_MODELS` restrict tool and image requests
to the specified model lists. Tool calls default to the first Munito model.
Image requests try known vision models from `MUNITO_MODELS` in order. With the
default list these are DeepSeek V4.1 Flash, GLM 5.3 Flash and Inkling 2 Mini.
If none are recognized, the first model is used. An explicit
`MUNITO_IMAGE_MODELS` overrides this selection. Check
[Munito's image support](https://docs.munito.ai/features/vision) when changing models.
NVIDIA remains optional and
is used after Munito fails over or its attempt budget is exhausted:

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

To enable Rasp for web discovery and article retrieval, set `RASP_BASE_URL`
and `RASP_API_KEY` together. With both blank, public providers and the
direct reader can still run. Tard sends the Rasp API key in
the `X-API-Key` header, never in the URL, and does not follow redirects.
For ambiguous turns Tard asks the configured chat provider to classify the
request and choose text or audio independently. This step has a 3.5 second
budget. It can see the current words, whether this is a group, the attachment
type, whether the user replied or selected a quote, and a screened prior
public question from the same conversation. It receives no file payload,
profile, group transcript or
assistant reply. A photo or recording being analyzed supplies evidence only.
Simple greetings, arithmetic, clear personal announcements, straightforward
rewrites, coding requests, literal readings and direct file extraction requests
can skip the extra model call. Links and long messages also bypass
classification. If classification fails, local
routing and the optional search tool remain available. Regular chats show
typing while Tard decides how to respond and processes attachments.
Questions about a group's own decisions or earlier messages stay local to
the chat and topic. When saved memory is enabled, the bot can look up the
topic even if the question doesn't use a standard recall phrase.

Sharing news keeps the conversation going. Asking for world trends requests
a current briefing, and “try again” can repeat a screened public lookup.
“Put those prices in a table” reformats the earlier answer. “Find current
phone prices in a table” asks for new evidence. A follow up like “and tomorrow?”
can reuse the location from the same speaker's previous weather request.
When a reply selects part of a message, unrelated links outside the selection
stay closed. A request to summarize the bot's last answer does not reopen
the articles used for research. Supply a public link to request a page summary.

The classifier can select a verbatim part of the question. Tard supplies the
screened query for both automatic lookups and the optional `search_web` tool.
The model cannot supply arbitrary text, URLs, or chat history to that tool.
An explicit request to stay offline disables both paths.

Tard checks whether the results address the question and come from distinct
publishers. With fallbacks enabled, a single thin result can trigger further
lookups through public feeds, specialist APIs and the configured SearXNG
instance. With crawling enabled, Tard can also send a screened public topic
to Mwmbl for discovery. It must read a matching page before relying on a Mwmbl
result. Supplied URLs go through the separate document reader.

A follow up such as “Who scored the most?” can inherit the competition
from the same speaker's earlier question or a precise reply to a saved
research answer. “Compare their performance” can reuse two named subjects.
The search planner uses the task, time frame, place, relevant entities and
desired format to select sources. Comparisons reserve space for both sides.
The reader checks the opened text against the subject and distinguishes
snippets, excerpts and structured records. When a snippet and an opened
page share a URL, the reader keeps the opened evidence. It ranks passages
at the size shown to the model, shares the available space across sources
and accepts citations only for records included in the request.
It collapses syndicated copies, groups sibling hostnames and flags matching
numerical passages for review.
When initial results miss the subject, the next searches use other terms
and providers. For current officeholders, dated obituaries and player
valuations Tard checks passages on opened pages. A player estimate alone
cannot establish an agreed transfer fee. Public sources can disagree,
restrict access or provide incomplete coverage.

News discovery mixes publisher feeds so one busy feed cannot take every
slot. For a single current headline Tard opens dated articles and favors
stories with similar headlines from different publishers. This is an
editorial selection from available sources. “Today” uses the bot's local
calendar date. When the first articles are blocked or undated, Tard can
try another publisher within the remaining time and page limits.

When pages are blocked or irrelevant, Tard can spend remaining page slots
on other publishers discovered with different searches. Site restrictions,
the deadline and the total page budget still apply. The reader can also
recover a product offer from structured data on a short page.

For scientific scenarios Tard separates questions about a shared subject
and can retain research abstracts when full articles are unavailable.
Abstracts are labelled separately. If retrieval fails for a general science
question, Tard can still explain principles without supplying unverified
figures or citations. Requests for current data or explicit sources still
report a failed check.

For player totals, the bot checks the competition and season before reading
scoring tables. It can answer directly when two sources agree on leaders
and totals. Completed games and future fixtures use different filters.
A simple standings request can finish as soon as a structured table passes
validation, cancelling any outstanding searches.
Coverage depends on competition, date, provider access and available rows.

Direct URLs skip search discovery. Use “follow links” or “research” to explore
an article's related pages, including pagination. Direct page bodies bypass
the shared page and answer caches. The reader checks robots policies on
each origin, stops on denials and reports access, format, timeout and
extraction failures separately. Reddit requires configured OAuth access.
Long articles retain sections from the beginning, middle and end.
For a specific question, the reader can replace the middle excerpt with
a more relevant passage. Shortened documents and partial HTTP responses
are marked incomplete. A partial download stays out of the page cache.
The HTML reader handles embedded JSON, RSS, XML and ordinary markup.
For sites requiring scripts, an optional operator managed isolated renderer
can be enabled with `SEARCH_JS_RENDER_ENABLED=true` and `SEARCH_RENDER_URL`.
The HTTPS endpoint receives a POST with `{"url": "...", "follow_redirects": false}`
and must return HTML. It must enforce public network egress, reject redirects
and avoid retaining requests or sharing browser state. Enabling this sends
permitted thin page URLs to the renderer, including supplied URLs. Leave
it disabled unless you operate or trust that endpoint.

A new question with its own subject takes priority over links in the message
being replied to. A live spot price takes priority over news predictions.
Simple football standings requests use the available ESPN rows directly.
For a record win, the search checks for a record claim and a score near
the named teams. A single match result alone cannot establish the record.

Research runs searches in parallel and reserves time for opening pages.
The default public search budget is 24 seconds and eight page candidates,
including relevant links found on the first pages. Blocked pages count
toward the limit. Set `SEARCH_DEADLINE_SECONDS` and `SEARCH_MAX_CRAWL_PAGES`
to adjust these limits. A slow or failed source does not discard results
from other providers.

For a daily world news briefing, Tard starts opening articles without a
second round of searches when at least eight recent links from three
publishers fill the configured page budget. After reading five dated articles
from at least two publishers, it gives additional links up to 1.8 seconds.

For a club's next match, Tard checks upcoming fixtures across competitions
unless the question names a league. A reply to the bot's result can narrow
the competition using the topic saved for that message in the same chat
and thread. Guest Mode uses only the context supplied with the update.

The model receives untrusted excerpts and available dates for the current
turn only. It answers the original question, qualifies missing details and
cannot treat an undated report as proof of recency. Source IDs stay internal.
Telegram research replies omit citation numbers, links and source lists,
including when audio delivery falls back to text. If writing a daily briefing
fails after retrieval, the bot can still return distinct recent headlines
from dated articles it opened. When retrieval itself fails, the response
explains what could not be checked and suggests a next step.

In private chats, a rich draft shows search progress and streams the answer.
Research previews wait for a complete sentence or line and filter references
and unfinished links. Ordinary drafts flush the last word when generation
pauses. Groups keep the typing indicator during generation and receive the
final answer. When making voice notes, the bot switches to a recording
indicator. Telegram restricts the native thinking animation to private
[rich drafts](https://core.telegram.org/bots/api#sendrichmessagedraft).
Guest Mode edits a single inline message. While waiting, its status dots
cycle every 1.5 seconds. The first answer text replaces that status, and
a failed status edit stops the animation without cancelling the answer. Set `GUEST_STREAM_EDIT_ENABLED=false` for final delivery only. Guest
edits depend on Telegram returning an editable inline ID. Fast responses
may go straight to the final edit. An ambiguous placeholder timeout is
never retried because Telegram may already have accepted the answer.
Oversized guest replies include a shortening notice when plain text is
required.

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
| `/start` | Greets the sender in the current conversation. Group welcomes are off by default. |
| `/reset` | Clears the active chat or forum topic's in-memory conversation history. In groups, only administrators can clear the shared history. |
| `/memory`, `/memory status` | Shows Telegram visibility, recent message count and age, collection and saved history settings. |
| `/memory on`, `/memory off` | Group admins enable saved history or pause both forms of collection. |
| `/memory clear` | Group admins erase saved group messages and in-memory group context. |
| Private chat | Text messages are sent to the model. |
| Group or supergroup | The bot responds to a mention (bot username or `@tard`) or a reply to one of its text or rich messages. |
| Guest Mode | The bot answers the guest query; enable Guest Mode in BotFather first. |

The bot publishes its slash menu automatically during
startup. `/reset` remains restricted to group administrators. The menu uses
Telegram's default command scope and is verified with `getMyCommands`.

The bot polls regular messages, edits and Guest Mode updates. In groups, it stays
quiet unless addressed. To receive ordinary group messages, make the bot an
admin or disable [Privacy Mode](https://core.telegram.org/bots/features#privacy-mode)
with BotFather's `/setprivacy` and add the bot back to existing groups.
Tell members about the change before enabling wider delivery.
Guest Mode has no access to general chat history. It
uses only context Telegram supplies with the guest update, such as a reply or
quote. A bare tag or a question like “What does this mean?” with no visible
subject gets one short clarification without opening a stream or calling the
model.

In private chats, `/start` can pick up an unfinished topic from up to two
completed exchanges with the sender in the same conversation over the past
24 hours. Without useful context, Tard keeps the greeting simple. Start link
parameters stay out of the greeting prompt. Guest greetings use only the
current update.

Automatic group welcomes and group start replies are off by default.
When enabled, an addressed `/start` can use up to three short excerpts from
the current topic's recent discussion. The bot greets the sender without
treating them as a new member. Pausing memory disables discussion excerpts.
Resetting a topic clears its greeting context.
When enabled, group arrival events use `my_chat_member` updates. New people are detected
from Telegram's new-member service messages and membership transitions. The
service message path works when Tard is not an administrator; Telegram only
delivers `chat_member` status updates when the bot is an administrator and
that update type is enabled. Duplicate join signals are suppressed. Recent
discussion is supplied to arrival replies only while group memory is enabled.
Tard uses up to four greetings from the same conversation in the last ten
minutes to vary its openings. It paces event replies per group during bursts.

## Private administration

Set `OWNER_ID` to the owner's positive numeric Telegram user ID and restart.
Leave it empty to disable administration and its contact and usage tables.
The configured owner can manage Tard by typing in a private chat. Telegram
user IDs determine access. Group messages, forwards, messages sent through
another bot and business messages cannot operate the controls. All chat
prompts and panel buttons expire after ten minutes. A new control request
replaces the previous prompt.

Ask “who owns you?” or “am I the owner?” in a private chat. Tard checks
the sender's Telegram account and answers conversationally. Ask “what's my
Telegram ID?” separately to see your own ID. The check works even when
administration is disabled and never grants access.

“Show me your stats”, “how many users do we have?” and “tokens by mode”
get short chat replies using current totals. Tard supplies the model with
verified ownership status and, for the owner, aggregate usage figures as
needed. The report excludes contact lists, blocked IDs and broadcast drafts.
You can follow up with “about yours?”, “and groups?” or “by API?”.
Tard remembers the report topic for up to three minutes in the same private
thread. A change of subject clears it. These questions leave a draft in place.

### Managing Tard in chat

| Ask Tard | What happens |
| --- | --- |
| “Turn off group welcomes” | Tard saves the setting and replies with the new status. |
| “Raise the rate limit by 3” | Answer “per user”, “per chat” or “global” to select the scope. |
| “Set the chat limit to 45” | The receipt shows the previous and current limits. Reply “make it 50” to adjust it again. |
| “Block a group” | Send its negative Telegram ID. A positive ID identifies a user. |
| “Unban @username” | Tard checks its last known contacts, shows the matching ID and asks you to reply “yes”. Use a numeric ID if the handle is missing or ambiguous. |
| “Show blocked users” | Tard lists matching IDs locally. Ask for “blocked users page 2” to continue. |
| “Broadcast status” or “stop broadcast” | Check delivery counts or stop the remaining sends. |

Reply directly to the latest change receipt with “undo that” to reverse
a setting or access change. For less familiar wording Tard can ask the
intent model to suggest a change. It replaces the target handle, ID or
amount with a placeholder. A suggestion requires a direct reply to the
preview before Tard applies it.

Type “broadcast to groups: Maintenance starts at noon.” or
`broadcast "Maintenance starts at noon." in every group`. With the second
form only the quoted text goes to recipients. You can also reply to an
existing message with “broadcast this to groups”. A selected quote takes
precedence. If the audience is missing or unclear, Tard asks you to choose.
Review the text and recipient count.
Say “groups only”, “replace it with Maintenance starts at two.” or “cancel”.
Each edit creates a new preview. **Reply directly to the latest preview
with “send it”** to confirm. A standalone yes cannot start delivery.
Chat confirmations have a five second countdown. Reply “stop” to the
countdown or say “stop broadcast” to cancel pending sends. Once delivery
ends, a stop reply shows the actual counts. Sent messages stay in their chats.

### Optional dashboard

Say “open dashboard” to use the buttons. The same access rules apply.

* **Dashboard** shows known users and groups, broadcast reach, text inputs and replies,
  voice notes, reported tokens, the number of bans and welcome status. It
  includes the update time and a shortcut to any active broadcast. The
  welcome switch controls group arrivals and group start replies.
* **Activity** shows accepted text requests including captions, successful
  text responses, videos, transcripts, generated voice notes, song matches and
  the eligible audience by chat type, with inactive and banned contacts
  accounted for separately. Totals start when tracking is enabled.
  Administrative traffic and broadcasts do not count as AI responses.
* **Token usage** groups calls by API, by mode or by both. The largest totals
  appear first, with each category's share of reported usage across all pages.
  When only some calls report tokens, the panel shows how many.
  Missing counts are excluded. Speech can use several API calls per note.
* **Access** lists blocked IDs in pages of eight. Reply to the panel with a
  positive user ID or negative group ID to ban or unban it. Bans prevent bot
  use and broadcasts. Telegram membership stays unchanged.
* **Rate limits** lets you adjust requests per user, per chat and globally
  for the configured rolling window. Use the step buttons or tap the current
  limit and reply with an integer from 1 to 1,000,000. Changes preserve recent
  usage and are saved immediately.
* **Broadcast** targets known active private chats, groups or both. Reply
  to the panel with up to 3,000 characters of text. The preview escapes
  markup and preserves line breaks. Check the audience, replace the text if
  needed and confirm to send. Refresh to see progress. The final counts
  replace the progress screen or arrive separately if you navigated away.
  New contacts are excluded after preview. Inactive and banned recipients
  are checked again before sending. Stop cancels remaining deliveries.
  The bot paces sends and never retries an ambiguous timeout.

The SQLite file at `GROUP_MEMORY_DB_PATH` stores bot settings, bans, observed
chat IDs, current usernames when available, reachability and aggregate counters.
Counts and contacts flush every 15 seconds and on clean shutdown. Use persistent
storage and one polling instance. Older subscribers cannot be reconstructed.
Broadcast drafts expire in memory. Keep the database private.

## Conversation and privacy

Tard uses the current speaker's wording and relevant conversation to match
their tone. The shared prompt encourages absurd humor and occasional swearing
in banter. Profanity alone is no reason to refuse a request. Serious topics get
direct help, and drafts follow the requested audience and tone.

A short casual message can get one local slang cue immediately.
In the background, the bot can check that expression against Urban Dictionary
for future turns. Only terms from a fixed public list in `services/slang.py`
can be sent. Chat text, identities, conversation history and quotes are never
sent to the dictionary. Research, media requests and offline requests skip it.

Dictionary entries can select up to two approved associations for tone.
Raw entries stay out of the prompt and have no role in factual answers.
Successful associations are cached in memory for 24 hours. Empty results
and failures wait 10 minutes before another attempt. The bot can refresh
two different terms at a time. Replies never wait for these requests.

For native Reply With Quote, Tard sends the current request, Telegram's
selected excerpt and the available parent text as separate fields. The
selection is the default subject unless the user asks about the whole
message. A missing parent stays unknown. Typed blockquotes do not count
as selections. Quote metadata alone cannot trigger a web lookup.

Tard keeps recent eligible messages in process memory. Each group has one
capacity limit across its topics. Ordinary replies share their group's context.
Named forum topics stay separate from each other and from General. Telegram
still receives the original thread ID for delivery.

Questions such as “what did @alice decide?” use usernames attached to messages
in the shared topic. Longer recall requires enabled group memory. Private chat
contacts, unrelated groups and other topics are never a public directory.
Consider message dates because Telegram handles can change hands.

| Setting | Default | Purpose |
| --- | ---: | --- |
| `GROUP_DISCUSSION_MAX_MESSAGES` | 200 | Messages retained per group |
| `GROUP_DISCUSSION_MINUTES` | 60 | Maximum message age in minutes |
| `GROUP_DISCUSSION_MAX_SELECTED` | 40 | Earlier messages selected per answer |
| `GROUP_DISCUSSION_MAX_CHARS` | 8000 | Maximum discussion characters including metadata |

When addressed, Tard ranks earlier messages from the same topic by subject,
participant, reply links, decisions and recency. The model receives the
selected excerpts in chronological order, within the remaining input budget.
Explicit replies and quotes take priority. A passive message alone never
starts a model call, typing indicator, web search or media download.
Edits replace the original excerpt. Use `/memory status` to compare Telegram
permissions with the number and age of messages actually observed in this
topic. A permission check alone cannot prove that all messages arrived.
Names, usernames and a stable group specific reference distinguish participants.
Anonymous administrators posting through the same chat share a single chat
identity because Telegram hides the person behind those messages.

Saving group history to disk is off unless an administrator enables it with `/memory on`.
The notice is posted in the group; enable it only when members are comfortable
with Tard retaining messages. It starts collecting from that point and never
imports earlier chat history. It stores messages Telegram delivers to Tard,
including sender names, usernames when available, reply links, selected quote
text and edit times. Media bytes are not saved; a short placeholder records
that media was sent. Bot messages, commands and protected content are skipped.

Collection is limited to 30 days, 5,000 messages per group and 4,000 characters
per message by default. Change `GROUP_MEMORY_RETENTION_DAYS`,
`GROUP_MEMORY_MAX_MESSAGES`, `GROUP_MEMORY_MAX_MESSAGE_CHARS` or
`GROUP_MEMORY_DB_PATH` to adjust these limits. SQLite FTS5 ranks text matches.
The model can request recent messages or search the current topic by subject
or speaker. If FTS5 is unavailable, bounded text matching is
used instead. Retrieved messages are returned as a small chronological set
with related replies, so unrelated history stays out of the model context.
Retrieved text is untrusted context. The model can request older saved messages
only from the active topic.

For explicit recall such as “What did I say about the telescope?” Tard checks
the current topic before the model answers. It uses the sender's group reference
for personal recall and keeps the request out of web search. If an exact match
fails, a partial keyword match can help locate the conversation. A different
member's reply text is never used as the automatic search topic.

`/memory off` empties recent discussion and pauses both kinds of collection.
Already saved messages remain until they expire or an admin uses `/memory clear`.
Clear also removes in-memory group conversation context. `/reset` clears the
active topic's conversation history and recent discussion. While collection
is on, edits update the saved message.
The Bot API does not deliver ordinary group-message deletion updates, so a
deleted message can stay in memory until it expires or is cleared. Telegram
[Privacy Mode](https://core.telegram.org/bots/faq#what-messages-will-my-bot-get)
determines which messages are available; Tard cannot fetch prior group
history. See Telegram's [update types](https://core.telegram.org/bots/api#update).

Memory is stored in a local SQLite database. On Render Free, the filesystem is
ephemeral, so a restart or redeploy loses this history. Durable memory requires
pointing `GROUP_MEMORY_DB_PATH` at storage that persists across restarts; see
Render's [Free service limits](https://render.com/docs/free) and
[persistent disks](https://render.com/docs/disks). SQLite full-text search is
provided by [FTS5](https://www.sqlite.org/fts5.html).

In private chats, relevant requests about a user's own bio or personal
recommendations can include up to 512 characters of Telegram bio with
the model request. Raw bio and ambient group context are excluded from
stored request history. Generated answers and explicitly selected quotes
may still contain information from the conversation. Bio retrieval is
disabled in groups and Guest Mode. Profile photo lookups use the largest
available size within the configured limit.

## Shared images

Attach a photo or JPEG, PNG or WebP file with a question, or reply to an
image with a question. Group addressing still applies. Guest Mode uses
only media supplied in the update. Tard uses the picture as context and
describes it only on request. A selected quote remains the focus.
If both the current message and parent include an image, the current
attachment takes priority.

A private photo without a caption returns the text Tard can read. For up to
two minutes, the next contextual question in that topic can use its
Telegram file reference. An unrelated next message or /reset clears it.
Groups and guest updates have no pending uploads.

The bot downloads selected images on demand with a 5 MB limit. It validates
the decoded image, applies camera rotation, removes metadata and scales the
longer side to at most 1,600 pixels. It rejects images over 24 million pixels
and tries smaller Telegram photo sizes if the first copy fails. Only the
prepared image goes to the model provider. Image bytes are excluded from
conversation history along with extracted text and media replies.
Automatic searches are suppressed for image
requests. Explicit web searches use the typed request only.

## Documents, voice and video

Use a caption or reply to the file with your request. In a group, address the
bot, for example with “@tard read the text layer only”. Telegram uploads are limited
to 20 MB here. Images use the smaller limit described above.

* Send a PDF or image for automatic text extraction. Ask a question in
  the caption to get an answer instead. PDFs use `munito/ocr-auto` by
  default. “Read the text layer only” selects `munito/ocr-fast` and marks
  pages without text. Images and PDF requests for Markdown use
  `lightonai/lightonocr-3-4b`. Photo questions also use the image itself.
  If the OCR service fails on an image, Tard tries vision.
* Send a Telegram voice note to ask a question by voice. Reply to it with
  “transcribe this” to get the words. Forwarded voice notes and audio files
  without a caption return text. Tard starts with `whisper-large-v3-turbo`.
  “Transcribe in full” tries `whisper-large-v3` first. On an empty
  transcript or temporary failure the bot can try the other model.
* Send a video, a video file, or one public HTTPS link ending in MP4, MOV,
  MKV, WebM or AVI. The reader checks content type, redirects, size and
  actual streams. Uploads and links are limited to 20 MB, ten minutes and
  4K pixel count. Native video is limited to two minutes. For dialogue,
  ask about speech in an MP4 or WebM clip to include a Groq transcript.
* Caption a video or recording with “what's this song?” or reply with
  “name the track”. [ShazamIO](https://github.com/shazamio/ShazamIO)
  runs automatically after installing the requirements. No recognition
  key, trial, or paid fallback is used. The bot computes a fingerprint
  locally from up to 12 seconds and sends that fingerprint to Shazam.
  The recording, video and Telegram details stay out of this lookup.
  For longer clips it tries a second window only if the first has no match.
  Successful matches are cached by a digest in memory for five minutes.
  This unofficial service can change or limit requests. If the music starts
  later in the clip, trim to the section you want to identify.
* For a public clip with no personal data, faces, voices or confidential
  material, use a caption such as `public video: What changes at the end?`.
  If configured, OpenRouter receives only the current question, a generic
  system prompt and a silent video. The bot checks the live model catalog
  before using [Nemotron Super VL](https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free)
  or [Nemotron Nano Omni](https://openrouter.ai/nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free).
  The caption is an explicit declaration by the sender. Tard cannot verify
  that a clip is free of identifying information.
* Ordinary uploads skip the free NVIDIA endpoints. Munito's
  `zai-org/glm-5.3-flash` is eligible for native input until December 29,
  2026 UTC per [Munito's retirement schedule](https://docs.munito.ai/deprecations).
  If native video is unavailable, the bot sends up to four timestamped
  frames to a configured, compatible image model and labels the result.
  Brief events and movement between frames may be missed.
* Try “speak something” or “send a vn” for a short voice note. Reply to a
  message with “read this aloud” or ask “tell me a short story in a girl's
  voice”. The chat model prepares the full narration before synthesis.
  It can rephrase for rhythm, use transitions and add short Orpheus directions
  such as `[warm]`, `[mock sympathy]` and `[deadpan]`. Casual speech can stay
  unmarked. Ask for “word for word” or “verbatim” to keep the wording while
  allowing vocal cues. Voice notes have no source captions.
  “Read out loud the top headline of today” looks up a current article
  before preparing the narration. Quoted scripts and “say this” supply the
  material to perform. Tard skips old citation markers and reads the full message
  independently of the shorter conversation context.
  The default `VOICE_REPLY_MODE=auto` also allows short spoken
  demonstrations such as pronunciation or acting a line. Use `explicit`
  for speech only on request. Set it to `voice_notes` to
  prefer speech for suitable replies to incoming voice notes.
  Explicit text instructions take priority. Code, tables, errors and Guest
  Mode use text.
* “Record a VN for me in Troy's voice” asks for a script. Send the text within two minutes
  in the same chat or topic, or say “cancel”. In groups keep addressing
  the bot. “Say this: Welcome home” and “gimme a voice note saying this”
  as a reply use the supplied words. A selected quote takes priority.
* [Groq Orpheus](https://console.groq.com/docs/text-to-speech/orpheus) uses
  Daniel by default and for a younger man's voice. Ask for Troy or an older
  man's voice, or Diana or a female voice. The choice applies only to that
  recording. “Say it sarcastically” changes the delivery and keeps Daniel.
  Try “female voice: Good morning” or reply to text with “read this as an
  old man”. In a private chat, “female voice instead” or “say it again
  like an old man” can reuse the preceding text recording. Tard keeps the
  source text for this correction in memory for up to two minutes, limited
  to 8,000 characters. The next chat turn or `/reset` clears it. Audio
  files, protected content and forwarded messages are excluded.
  If the editing pass times out or fails validation, Tard uses the cleaned
  original for the affected part. Long scripts share a bounded editing budget.
  Tard automatically continues long scripts in ordered voice notes of up
  to 4,096 characters each. Within each note, it prefers sentence breaks
  and combines clips of up to 200 characters into one Ogg Opus file.
  Longer readings use more API requests and can hit provider quotas.
  If synthesis or delivery fails, Tard returns the remaining text and
  never retries an ambiguous Telegram upload.

Uploads go to the provider handling the requested feature. Groq receives
recordings for transcription, including video files for dialogue requests,
and text for speech synthesis. For narration the editing model receives the
spoken material and delivery settings, including selected replies or extracted
text when requested. This pass has no chat history, profile data or tools.
The chat model can receive extracted text or video frames for questions.
A spoken question in an original voice note
can trigger the same public searches as a typed question. The text in a
document, image, forwarded recording or video cannot initiate a search.
Media processing uses memory only. The bot does not store the extracted text,
generated audio, or answers from these turns in conversation history. The
normal group policy still applies to Telegram captions and media placeholders.
Long extractions are sent as a text file in regular chats. Guest replies
are bounded. Long documents may be excerpted for model questions.

## Reading restricted pages

For a supplied link, Tard labels a publisher's public description as a preview
when it detects a subscription gate. It does not fetch subscriber text or use
the supplied URL as a public search query. Access denials stop the read.
For public topic research the crawler spreads requests across publishers
and looks for accessible sources within the existing time and page budget.

## YouTube captions

Send one YouTube video link for a summary, ask a question about the video,
or ask to transcribe it for timed caption text. You can also reply to the
link with an explicit request. For a section, try `transcribe from 2:15 to 3:00`.
Ask for a specific track with wording such as `transcribe in Hindi`. The bot
prefers manual tracks in the chosen language. By default it tries English,
then Hindi, then another available language.

Only the video ID is used for YouTube requests. Tard uses published captions
and does not download audio or infer visuals. Long summaries disclose when
they use excerpts. Direct transcript replies are limited to about 24,000
characters and are excluded from saved bot turns. If access is restricted or
captions are missing, paste the text or attach a UTF8 `.vtt` or `.srt` file
up to 512 KB. An upload with no caption requests a summary in private chat.

## Rich formatting

Tard keeps short answers conversational. It uses numbered steps for
procedures, tables for comparisons and collapsible sections for extra detail.
In private chats you can stop a reply while the draft is streaming.

| Content | Rendering |
| --- | --- |
| Text | Headings, lists, checklists, quotations, spoilers and inline styles |
| Code and math | Inline code, fenced blocks and equations |
| Links and dates | Links, validated anchors and timestamps |
| Tables | Up to 20 columns, with alignment and merged cells. Cells accept inline content only. |
| Custom emoji | Tard checks IDs with `getCustomEmojiStickers` and uses alternative text for unavailable emoji. |

[`services/formatting.py`](services/formatting.py) converts supported Markdown
and Rich HTML to Telegram Rich HTML. [`services/messaging.py`](services/messaging.py)
validates each reply against the [Bot API 10.5 limits](services/rich.py).
Long replies split at block boundaries. Oversized paragraphs and code blocks
can continue in a new message. If a block can't be repaired, Tard keeps its
readable text and preserves the surrounding formatting.

The renderer reads incoming structured blocks and sends HTML. It filters
unapproved media and maps. The rich format supports URL, copy and disabled
buttons. The owner panel uses a separate inline keyboard for callbacks.
HTML widgets are unsupported.

The regression suite checks outgoing payloads. Appearance on live Telegram
clients remains unverified.

## Model and request behavior

The provider endpoints and model order are configured in
[`config/settings.py`](config/settings.py). Tard uses one asynchronous OpenAI
SDK client per distinct provider credential, streaming responses, and the configured generation
settings. NVIDIA-specific chat-template parameters are sent only on the NVIDIA
path. Reasoning deltas are not sent to Telegram. Provider HTTPX clients are
shared for the application's lifetime and closed during shutdown.

## Project layout

```text
bot.py                 Application setup and polling
config/settings.py     Environment loading, endpoint, model, and prompt
handlers/owner.py      Private owner controls
handlers/chat.py       Regular chat messages
handlers/guest.py      Guest Mode messages
handlers/memory.py     Group memory controls and ingestion
handlers/reset.py      Conversation reset command
handlers/start.py      Start command
runtime/reload.py      Optional development reloader
services/addressing.py Group mention and reply checks
services/admin.py      Owner requests, follow ups and setting proposals
services/broadcast.py  Broadcast recipients, message text and cancellation phrases
services/control.py    Owner settings, access and usage totals
services/greetings.py  Greeting prompts and scoped conversation excerpts
services/reports.py    Conversational ownership and usage answers
services/conversation.py Chat/topic-scoped bounded history and reply context
services/formatting.py Markdown-to-rich-HTML normalization
services/group_memory.py Recent topic discussion and opt-in SQLite history
services/images.py     Image validation, resizing and Telegram file handling
services/media.py      Telegram uploads, OCR and attachment handling
services/narration.py  Voice selection, script editing and vocal directions
services/footage.py    In memory video frame sampling
services/speech.py     Groq transcription, speech generation and Opus encoding
services/messaging.py  Safe rich-message sending and fallback
services/model.py      Munito-first chat-completions and NVIDIA fallback
services/profile.py    On-demand profile-photo retrieval
services/understanding.py Screened query interpretation and follow ups
services/scoring.py    Football statistics and completed match checks
services/research.py   Multi source discovery and linked pages
services/crawler.py    Public page reader and structured providers
services/routing.py    Conversation, research and media intent selection
services/facts.py      Passage checks for fact specific lookups
services/search.py     Bounded search and evidence formatting
services/user.py       Speaker, reply, quote, and time context
services/youtube.py    YouTube captions and subtitle uploads
```

## Privacy and troubleshooting

- Messages and relevant conversation context are sent to Munito for model
  generation. NVIDIA can serve as a chat backup or process public videos
  through the separate OpenRouter route described above. A profile photo is
  fetched and sent only if the model requests
  it as relevant context; routine text requests do not fetch photos.
- Conversation history is held in Telegram application's in-memory
  `chat_data`, isolated by chat and topic. It is not stored in a database and
  is lost when the application stops.
- Opted-in group history is stored separately in SQLite. `/memory off` pauses
  collection; `/memory clear` erases saved group messages and in-memory group
  context. On Render Free the database is lost on restart or redeploy.
- Operational errors are logged without logging message contents or API keys.
- If startup reports a missing variable, check that `.env` is beside `bot.py`
  and that `BOT_TOKEN` and a Munito key are set. A configured Rasp URL
  also requires its matching key.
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

To test retrieval against public pages, set `PYTHONDONTWRITEBYTECODE=1`
and run the optional benchmark. It skips Telegram and chat model calls.

```sh
python -B -m unittest discover -s tests -p benchmark.py
```

Each case starts with a fresh client. `cold_ms` includes retrieval and
answer preparation. `repeat_ms` measures a cached search when available.
Direct links bypass the search cache. Topic checks use patterns and
structured fields, so a match alone cannot establish factual accuracy.

## License

This project is distributed under the MIT License. See [`LICENSE`](LICENSE).
