# Telegram AI Bot

A modular Telegram bot that answers text messages with NVIDIA's hosted
`nvidia/nemotron-3-ultra-550b-a55b` chat-completions model through NVIDIA's
OpenAI-compatible API. It supports private chats,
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

The model and generation settings below are optional. These defaults use
Nemotron Ultra with thinking enabled and a 4,096-token output ceiling:

```dotenv
NVIDIA_MODEL=nvidia/nemotron-3-ultra-550b-a55b
NVIDIA_TEMPERATURE=1
NVIDIA_TOP_P=0.95
NVIDIA_MAX_TOKENS=4096
NVIDIA_ENABLE_THINKING=true
```

`NVIDIA_MODEL` can also be set to `stepfun-ai/step-5-preview`. Step 5 Preview
does not support disabling reasoning; setting `NVIDIA_ENABLE_THINKING=false`
with that model is rejected explicitly. Nemotron supports either value. Increase
`NVIDIA_MAX_TOKENS` if the bot's workload needs longer output, or disable
thinking for a lower-latency Nemotron configuration. These settings apply to
the whole bot process; the bot does not classify messages or make an extra
model call to choose them per request.

Keep the real values private. The bot loads `.env` beside `bot.py`, and values
already set in the process environment take precedence. `.env` is excluded by
`.gitignore`; never commit it or put real credentials in source code,
documentation, or screenshots.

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
handlers/chat.py       Regular chat messages
handlers/guest.py      Guest Mode messages
handlers/reset.py      Conversation reset command
handlers/start.py      Start command
runtime/reload.py      Optional development reloader
services/addressing.py Group mention and reply checks
services/conversation.py Chat/topic-scoped bounded history and reply context
services/formatting.py Markdown-to-rich-HTML normalization
services/messaging.py  Safe rich-message sending and fallback
services/model.py      NVIDIA chat-completions requests
services/profile.py    On-demand profile-photo retrieval
services/user.py       Speaker, reply, quote, and time context
```

## Privacy and troubleshooting

- Messages and relevant conversation context are sent to NVIDIA for model
  generation. A profile photo is fetched and sent only if the model requests
  it as relevant context; routine text requests do not fetch photos.
- Conversation history is held in Telegram application's in-memory
  `chat_data`, isolated by chat and topic. It is not stored in a database and
  is lost when the application stops.
- Operational errors are logged without logging message contents or API keys.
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
