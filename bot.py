import argparse
import asyncio
import logging
import os
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
)

from config.settings import required_env
from handlers.chat import chat
from handlers.guest import guest_chat
from handlers.reset import reset
from handlers.start import start
from runtime.reload import run_with_reload
from services.model import create_client
from services.search import create_search_client

logger = logging.getLogger(__name__)


async def _initialize(application):
    application.bot_data["model_client"] = create_client()
    application.bot_data["search_client"] = create_search_client()


async def _shutdown(application):
    client = application.bot_data.pop("model_client", None)
    search_client = application.bot_data.pop("search_client", None)
    await asyncio.gather(*[
        provider.close()
        for provider in (client, search_client)
        if provider is not None
    ])


def build_application(bot_token):
    app = (
        Application.builder()
        .token(bot_token)
        .post_init(_initialize)
        .post_shutdown(_shutdown)
        .build()
    )

    app.add_handler(
        MessageHandler(
            filters.UpdateType.GUEST_MESSAGE,
            guest_chat,
        )
    )
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(
        MessageHandler(filters.TEXT & ~filters.COMMAND, chat)
    )
    return app


def main():
    parser = argparse.ArgumentParser(description="Run the Telegram bot.")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Restart the bot automatically when .py files change.",
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)

    try:
        bot_token = required_env("BOT_TOKEN")
        required_env("MUNITO_API_KEY")
        required_env("SEARXNG_API_KEY")
    except ValueError as error:
        parser.error(str(error))

    if args.reload:
        run_with_reload(__file__, sys.argv[1:])
        return

    app = build_application(bot_token)
    logger.info("Bot is running.")
    app.run_polling(allowed_updates=["message", "guest_message"])


if __name__ == "__main__":
    main()
