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
from telegram import BotCommandScopeDefault

from config.settings import (
    READER_DEADLINE_SECONDS,
    READER_ENABLED,
    WEATHER_ENABLED,
    required_env,
)
from handlers.chat import chat
from handlers.guest import guest_chat
from handlers.reset import reset
from handlers.start import start
from runtime.reload import run_with_reload
from services.model import create_client
from services.fetcher import create_reviewed_fetcher
from services.reader import create_reader_client
from services.search import create_search_client
from services.sports import create_sports_client
from services.weather import create_weather_client

logger = logging.getLogger(__name__)


COMMANDS = (
    ("start", start, "Start a conversation"),
    ("reset", reset, "Clear this chat or topic’s history"),
)


def command_menu():
    return [
        (command, description)
        for command, _, description in COMMANDS
    ]


async def _initialize(application):
    application.bot_data["model_client"] = create_client()
    application.bot_data["search_client"] = create_search_client()
    fetcher = (
        create_reviewed_fetcher(READER_DEADLINE_SECONDS)
        if READER_ENABLED
        else None
    )
    application.bot_data["reader_client"] = create_reader_client(fetcher)
    application.bot_data["weather_client"] = create_weather_client()
    application.bot_data["sports_client"] = create_sports_client()
    if WEATHER_ENABLED:
        logger.info("Structured weather provider enabled.")
    if application.bot_data["sports_client"] is None:
        logger.info(
            "Structured sports provider disabled "
            "(FOOTBALL_DATA_API_KEY is not configured)."
        )
    default_scope = BotCommandScopeDefault()
    menu = command_menu()
    try:
        await application.bot.delete_my_commands(
            scope=default_scope,
            language_code="",
        )
    except Exception as error:
        logger.warning(
            "Could not clear Telegram command override (%s).",
            type(error).__name__,
        )

    try:
        await application.bot.set_my_commands(
            menu,
            scope=default_scope,
            language_code="",
        )
        published = await application.bot.get_my_commands(
            scope=default_scope,
            language_code="",
        )
        expected = menu
        actual = [
            (command.command, command.description)
            for command in published
        ]
        if actual != expected:
            logger.warning(
                "Telegram command menu verification mismatch "
                "(expected=%s, actual=%s).",
                expected,
                actual,
            )
    except Exception as error:
        logger.warning(
            "Could not publish Telegram command menu (%s).",
            type(error).__name__,
        )


async def _shutdown(application):
    client = application.bot_data.pop("model_client", None)
    search_client = application.bot_data.pop("search_client", None)
    reader_client = application.bot_data.pop("reader_client", None)
    weather_client = application.bot_data.pop("weather_client", None)
    sports_client = application.bot_data.pop("sports_client", None)
    await asyncio.gather(*[
        provider.close()
        for provider in (
            client,
            search_client,
            reader_client,
            weather_client,
            sports_client,
        )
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
    for command, handler, _ in COMMANDS:
        app.add_handler(CommandHandler(command, handler))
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
