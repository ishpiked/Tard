import argparse
import asyncio
import logging
import os
import re
import signal
import subprocess
import sys

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from telegram.ext import (
    Application,
    ChatMemberHandler,
    CommandHandler,
    MessageHandler,
    TypeHandler,
    filters,
)
from telegram import BotCommandScopeDefault, Update

from config.settings import LOG_CHANNEL_ID, OWNER_ID, required_env
from handlers.channel import log_event
from handlers.chat import chat
from handlers.guest import guest_chat
from handlers.group import bot_added, member_status_changed, new_members
from handlers.memory import ingest_group_message, memory_command
from handlers.owner import Panel, guard
from handlers.reset import reset
from handlers.start import start
from runtime.health import run_polling_with_health
from runtime.reload import run_with_reload
from services.addressing import ContextMedia
from services.budget import RequestBudgets
from services.channel import LogChannel
from services.control import Control
from services.dedupe import UpdateDedupe
from services.model import create_client
from services.queue import USER_REQUEST_INTERVAL_SECONDS, UserRequestQueue
from services.events import GroupEventQueue
from services.group_memory import GroupMemoryStore
from services.messaging import stop_message_generation
from services.search import create_search_client
from services.slang import UrbanDictionary
from services.songs import Songs
from services.research_memory import ResearchMemoryStore

logger = logging.getLogger(__name__)

MAX_CONCURRENT_UPDATES = 64
MAX_CONCURRENT_REQUESTS = 16
MAX_PENDING_REQUESTS_PER_USER = 3
MAX_PENDING_REQUESTS_GLOBAL = 128
MAX_REQUEST_QUEUE_WAIT_SECONDS = 60.0
ALLOWED_UPDATES = [
    "message",
    "edited_message",
    "guest_message",
    "my_chat_member",
    "chat_member",
    "stopped_message_generation",
    *(["callback_query"] if OWNER_ID else []),
]


COMMANDS = (
    ("start", start, "Start a conversation"),
    ("memory", memory_command, "Group memory controls"),
    ("reset", reset, "Clear this chat or topic’s history"),
)


def _is_render_environment():
    return (
        os.environ.get("RENDER", "").strip().lower() == "true"
        or bool(os.environ.get("RENDER_SERVICE_ID"))
    )


def _port_from_environment():
    value = os.environ.get("PORT")
    if value is None:
        return None
    try:
        port = int(value)
    except ValueError as error:
        raise ValueError("PORT must be an integer.") from error
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535.")
    return port


def _running_build_sha():
    for variable in ("RENDER_GIT_COMMIT", "GIT_COMMIT"):
        candidate = os.environ.get(variable, "").strip()
        if re.fullmatch(r"[0-9a-fA-F]{7,64}", candidate):
            return candidate.lower(), variable

    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown", "unavailable"
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown", "unavailable"
    if status.stdout.strip():
        return "unknown", "worktree_dirty"
    candidate = result.stdout.strip()
    if re.fullmatch(r"[0-9a-fA-F]{7,64}", candidate):
        return candidate.lower(), "git"
    return "unknown", "unavailable"


def command_menu():
    return [
        (command, description)
        for command, _, description in COMMANDS
    ]


async def _initialize(application):
    build_sha, build_source = _running_build_sha()
    application.bot_data["build_sha"] = build_sha
    logger.info(
        "Bot startup (build_sha=%s, source=%s).",
        build_sha,
        build_source,
    )
    application.bot_data["user_request_queue"] = UserRequestQueue(
        interval_seconds=USER_REQUEST_INTERVAL_SECONDS,
        max_concurrent=MAX_CONCURRENT_REQUESTS,
        max_pending_per_user=MAX_PENDING_REQUESTS_PER_USER,
        max_pending_global=MAX_PENDING_REQUESTS_GLOBAL,
        max_queue_wait_seconds=MAX_REQUEST_QUEUE_WAIT_SECONDS,
    )
    application.bot_data["group_event_queue"] = GroupEventQueue(
        application.bot_data["user_request_queue"],
    )
    application.bot_data["request_budgets"] = RequestBudgets()
    application.bot_data["update_dedupe"] = UpdateDedupe()
    group_memory_store = GroupMemoryStore()
    try:
        fts_available = await group_memory_store.initialize()
        await group_memory_store.purge_expired()
        if not fts_available:
            logger.info(
                "Group memory search is using text-match fallback because "
                "SQLite FTS5 is unavailable."
            )
    except Exception as error:
        group_memory_store.available = False
        logger.warning("Group memory storage unavailable (%s).", type(error).__name__)
    application.bot_data["group_memory_store"] = group_memory_store
    if LOG_CHANNEL_ID:
        application.bot_data["log_channel"] = LogChannel(LOG_CHANNEL_ID, group_memory_store.path)
    if group_memory_store.available:
        application.bot_data["group_memory_maintenance_task"] = asyncio.create_task(
            _maintain_group_memory(group_memory_store)
        )
    control = None
    if OWNER_ID:
        control = Control(group_memory_store.path, application.bot.id, OWNER_ID,
                          application.bot_data["request_budgets"])
        await control.start()
        application.bot_data.update(control=control, panel=Panel(control))
    application.bot_data["group_welcomes"] = False
    client = create_client()
    if control:
        client.usage = control
    application.bot_data["songs"] = Songs(control)
    application.bot_data["model_client"] = client
    application.bot_data["search_client"] = create_search_client()
    application.bot_data["research_memory"] = ResearchMemoryStore()
    application.bot_data["slang"] = UrbanDictionary()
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
    panel = application.bot_data.pop("panel", None)
    if panel:
        await panel.close()
    memory_task = application.bot_data.pop("group_memory_maintenance_task", None)
    if memory_task is not None:
        memory_task.cancel()
        await asyncio.gather(memory_task, return_exceptions=True)
    group_event_queue = application.bot_data.pop("group_event_queue", None)
    if group_event_queue is not None:
        await group_event_queue.close()
    request_queue = application.bot_data.pop("user_request_queue", None)
    if request_queue is not None:
        await request_queue.close()
    client = application.bot_data.pop("model_client", None)
    search_client = application.bot_data.pop("search_client", None)
    slang = application.bot_data.pop("slang", None)
    await asyncio.gather(*[
        provider.close()
        for provider in (client, search_client, slang, application.bot_data.pop("songs", None))
        if provider is not None
    ])
    control = application.bot_data.pop("control", None)
    if control:
        await control.close()


async def _maintain_group_memory(store):
    while True:
        await asyncio.sleep(3600)
        try:
            await store.purge_expired()
        except Exception as error:
            logger.warning(
                "Group memory expiration cleanup failed (%s).",
                type(error).__name__,
            )


async def _stop_request_queue(application):
    panel = application.bot_data.get("panel")
    if panel:
        await panel.close()
    group_event_queue = application.bot_data.get("group_event_queue")
    if group_event_queue is not None:
        await group_event_queue.close()
    request_queue = application.bot_data.get("user_request_queue")
    if request_queue is not None:
        await request_queue.close()


def build_application(bot_token):
    app = (
        Application.builder()
        .token(bot_token)
        .concurrent_updates(MAX_CONCURRENT_UPDATES)
        .post_init(_initialize)
        .post_stop(_stop_request_queue)
        .post_shutdown(_shutdown)
        .build()
    )

    if OWNER_ID:
        app.add_handler(TypeHandler(Update, guard), group=-4)
    if LOG_CHANNEL_ID:
        # Membership notices remain independent of group welcome settings.
        app.add_handler(CommandHandler(
            "start", log_event, filters=filters.UpdateType.MESSAGE & filters.ChatType.PRIVATE,
            block=False,
        ), group=-5)
        app.add_handler(ChatMemberHandler(
            log_event, chat_member_types=ChatMemberHandler.MY_CHAT_MEMBER, block=False,
        ), group=-5)
    app.add_handler(TypeHandler(Update, stop_message_generation), group=-2)
    app.add_handler(TypeHandler(Update, ingest_group_message), group=-1)
    app.add_handler(
        MessageHandler(
            filters.UpdateType.GUEST_MESSAGE,
            guest_chat,
        )
    )
    app.add_handler(ChatMemberHandler(
        bot_added,
        chat_member_types=ChatMemberHandler.MY_CHAT_MEMBER,
    ))
    app.add_handler(ChatMemberHandler(
        member_status_changed,
        chat_member_types=ChatMemberHandler.CHAT_MEMBER,
    ))
    app.add_handler(MessageHandler(
        filters.StatusUpdate.NEW_CHAT_MEMBERS,
        new_members,
    ))
    for command, handler, _ in COMMANDS:
        app.add_handler(CommandHandler(command, handler))
    app.add_handler(
        MessageHandler((filters.TEXT | ContextMedia()) & ~filters.COMMAND, chat)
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

    if args.reload and _is_render_environment():
        parser.error("Reload mode is disabled on Render.")

    try:
        bot_token = required_env("BOT_TOKEN")
        if not os.environ.get("MUNITO_API_KEY_2", "").strip():
            required_env("MUNITO_API_KEY")
        if os.environ.get("RASP_BASE_URL", "").strip():
            required_env("RASP_API_KEY")
        port = _port_from_environment()
    except ValueError as error:
        parser.error(str(error))

    if args.reload:
        run_with_reload(__file__, sys.argv[1:])
        return

    app = build_application(bot_token)
    logger.info("Starting bot.")
    if port is None:
        app.run_polling(
            allowed_updates=ALLOWED_UPDATES,
            stop_signals=(signal.SIGINT, signal.SIGTERM),
        )
    else:
        run_polling_with_health(
            app,
            port,
            allowed_updates=ALLOWED_UPDATES,
        )


if __name__ == "__main__":
    main()
