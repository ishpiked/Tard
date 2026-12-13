import argparse
import asyncio
import logging
import hashlib
from pathlib import Path
import os
import sys
import subprocess

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    filters,
)

from config.settings import WEB_INDEX_PATH, required_env
from handlers.chat import chat
from handlers.guest import guest_chat
from handlers.reset import reset
from handlers.start import start
from handlers.zone import set_zone
from runtime.updates import OrderedUpdates, UpdateQueue
from runtime.reload import run_with_reload
from services.model import create_client
from services.web import WebService

logger = logging.getLogger(__name__)


def _build_id():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    files = [root / "bot.py"]
    for folder in ("config", "handlers", "runtime", "services"):
        files.extend(sorted((root / folder).glob("*.py")))
    for file in files:
        digest.update(file.read_bytes())
    return digest.hexdigest()[:16]


def _commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


async def _initialize(application):
    logger.info("Telegram connected username=@%s sha=%s build=%s", application.bot.username,
                await asyncio.to_thread(_commit), await asyncio.to_thread(_build_id))
    model_client = create_client()
    web_service = WebService.configured(WEB_INDEX_PATH)
    try:
        await web_service.start()
    except Exception:
        await web_service.close()
        await model_client.close()
        raise
    application.bot_data["model_client"] = model_client
    application.bot_data["web_service"] = web_service


async def _shutdown(application):
    web_service = application.bot_data.pop("web_service", None)
    client = application.bot_data.pop("model_client", None)
    try:
        if web_service is not None:
            await web_service.close()
    finally:
        if client is not None:
            await client.close()


def build_application(bot_token):
    app = (
        Application.builder()
        .token(bot_token)
        .update_queue(UpdateQueue())
        .concurrent_updates(OrderedUpdates())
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
    app.add_handler(CommandHandler("timezone", set_zone))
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
        required_env("NVIDIA_API_KEY")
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
