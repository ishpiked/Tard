# Telegram AI Bot

A modular Telegram bot that answers text messages with NVIDIA's hosted
`stepfun-ai/step-5-preview` chat-completions model. It supports private chats,
addressed group messages, Telegram Guest Mode, conversation context, profile
context when available, and Telegram rich messages.

## Features

- Sends one final answer after buffering the model's streamed response. A
  Telegram typing indicator is shown while the answer is being generated.
- Keeps recent conversation turns in application memory and supports `/reset`.
- In groups, responds when mentioned or when a user replies to one of the bot's
  text messages.
- Supports Guest Mode updates and answers them with Telegram's guest-query API.
  Replied-to text and available quote context are included in the request.
- Adds the requester's and, when available, replied-to user's display name,
  username, and profile photo as silent model context.
- Supplies the bot host's current date and time with its UTC offset. This may
  not be the user's local time.
- Sends structured answers as Telegram rich HTML. Common Markdown output is
  normalized into headings, paragraphs, lists, tables, quotations, code,
  emphasis, links, spoilers, and formulas when the model does not return HTML.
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
py -3.10 -m venv .venv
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
| `/reset` | Clears the current user's in-memory conversation history. |
| Private chat | Text messages are sent to the model. |
| Group or supergroup | The bot responds to a mention or a reply to one of its text messages. |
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

The sender validates rich HTML before calling Telegram. Unsupported tags,
unsafe attributes, buttons, and media embeds are rejected; malformed or
rejected formatting falls back to readable plain text. The bot intentionally
does not use italic formatting. Markdown produced by the model is converted
only for the supported common structures; it is not a full Markdown
implementation.

## Model and request behavior

The model endpoint and name are configured in
[`config/settings.py`](config/settings.py). The request uses streaming,
`max_tokens=4096`, `temperature=0.5`, `top_p=1`, and zero frequency and
presence penalties. The HTTPX client is shared for the application's lifetime
and closed during shutdown.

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
services/formatting.py Markdown-to-rich-HTML normalization
services/messaging.py  Safe rich-message sending and fallback
services/model.py      NVIDIA chat-completions requests
services/user.py       User, reply, time, and profile-photo context
```

## Privacy and troubleshooting

- Messages and relevant conversation context are sent to NVIDIA for model
  generation. When Telegram provides profile photos, the bot may also send the
  requester's and replied-to user's photos to NVIDIA as image context.
- Conversation history is held in Telegram application's in-memory
  `user_data`; this project does not configure a database or persistent
  conversation store.
- Operational errors are logged without logging message contents or API keys.
- If startup reports a missing variable, check that `.env` is beside `bot.py`
  and that both required values are set.
- If Guest Mode updates are not received, enable Guest Mode in BotFather.
- If the bot is quiet in a group, mention it or reply to one of its text
  messages.
- If model requests fail, verify the NVIDIA key and that the configured model
  is available to the account.

## License

This project is distributed under the MIT License. See [`LICENSE`](LICENSE).
