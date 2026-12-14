import asyncio
import logging
import secrets
import time
from dataclasses import replace
from datetime import datetime
from zoneinfo import ZoneInfo

from telegram import Update
from telegram.constants import ChatAction, ChatType
from telegram.error import TelegramError
from telegram.ext import ContextTypes

from config.settings import NEWS_DEFAULT_TIMEZONE, SYSTEM_PROMPT
from services.addressing import is_addressed
from services.conversation import (
    conversation_history,
    conversation_lock,
    history_messages,
    record_turn,
)
from services.messaging import (
    RichMessageDraft,
    format_search_progress,
    send_answer,
)
from services.layouts import (
    MatchStatus,
    NewsItem,
    render_news,
    render_weather,
)
from services.model import generate_answer, log_generation_error
from services.news import merge_news_results
from services.profile import (
    execute_profile_photo_tool,
    profile_photo_requested,
)
from services.publishers import can_read_article
from services.search import (
    SearchOutcome,
    SearchResult,
    SearchChunk,
    ResearchKind,
    build_research_plan,
    citation_sources,
    citation_count,
    format_search_evidence,
    make_page_chunks,
    search_failure_message,
    snippets_need_pages,
)
from services.sports import (
    format_unverified_scorecard,
    is_today_premier_league_scores,
    parse_scorecard_response,
    scorecard_messages,
)
from services.user import user_message
from services.weather import WEATHER_SOURCES

logger = logging.getLogger(__name__)

MAX_RESEARCH_PAGE_READS = 2
NEWS_STORY_COUNT = 3


async def _read_research_pages(
    outcome,
    request,
    reader_client,
    on_event,
):
    if (
        outcome.status != "ok"
        or reader_client is None
        or not snippets_need_pages(outcome.results)
    ):
        return outcome

    results = list(outcome.results)
    for index, result in enumerate(results[:MAX_RESEARCH_PAGE_READS]):
        if not can_read_article(result.url):
            continue
        try:
            page = await reader_client.read(
                result.url,
                on_event=on_event,
            )
        except Exception as error:
            logger.warning(
                "Research page read failed (reason=%s).",
                type(error).__name__,
            )
            continue
        if page.status != "ok" or page.result is None:
            continue
        content = page.result.content
        results[index] = replace(
            result,
            url=page.result.url,
            content=content,
            chunks=make_page_chunks(content, request),
            kind=page.result.evidence_kind,
            publisher=page.result.publisher or result.publisher,
            retrieved_at=page.result.retrieved_at,
            published_at=(
                page.result.published_at or result.published_at
            ),
        )
    return replace(outcome, results=tuple(results))


def _render_dated_news(outcome, timezone_name=NEWS_DEFAULT_TIMEZONE):
    dated_results = []
    for index, result in enumerate(outcome.results, 1):
        publication = result.published_at
        if publication is None:
            continue
        if (
            hasattr(publication, "utcoffset")
            and publication.utcoffset() is None
        ):
            continue
        dated_results.append((index, result))
        if len(dated_results) == NEWS_STORY_COUNT:
            break
    if not dated_results:
        return (
            "<p>No news stories with a source supplied publication date "
            "were available.</p>",
            0,
        )

    sources = {}
    items = []
    for index, result in enumerate(outcome.results, 1):
        source_id = result.source_id or str(index)
        sources[source_id] = result.url
    for index, result in dated_results:
        source_id = result.source_id or str(index)
        summary = result.content
        if result.kind == "snippet":
            summary = f"Search snippet: {summary}"
        elif result.kind == "partial":
            summary = f"Partial page text: {summary}"
        elif result.kind == "structured":
            summary = f"Publisher feed snippet: {summary}"
        published_at = result.published_at
        if (
            isinstance(published_at, datetime)
            and published_at.utcoffset() is not None
        ):
            published_at = published_at.astimezone(
                ZoneInfo(timezone_name)
            )
        items.append(
            NewsItem(
                result.title,
                summary,
                published_at,
                source_id,
                result.publisher,
            )
        )
    return (
        render_news(
            tuple(items),
            sources,
            expected_count=NEWS_STORY_COUNT,
        ),
        len(items),
    )


async def _show_typing(context, chat_id):
    try:
        await context.bot.send_chat_action(
            chat_id=chat_id,
            action=ChatAction.TYPING,
        )
    except TelegramError as error:
        logger.debug(
            "Could not show typing indicator (%s).",
            type(error).__name__,
        )


async def _keep_typing(context, chat_id, answer_started):
    while not answer_started.is_set():
        await _show_typing(context, chat_id)
        try:
            await asyncio.wait_for(answer_started.wait(), timeout=4)
        except asyncio.TimeoutError:
            pass


async def chat(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if update.guest_message is not None:
        return
    if not await is_addressed(update, context):
        return
    request_id = secrets.token_hex(6)
    logger.info(
        "Chat request accepted (request_id=%s).",
        request_id,
    )

    chat_started = time.perf_counter()
    lock = conversation_lock(context, update)
    async with lock:
        context_started = time.perf_counter()
        model_timings = {}
        try:
            message_context = await user_message(
                update,
                context,
                update.message.text,
            )
            history = conversation_history(context, update)
            prior_messages = history_messages(history)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                *prior_messages,
                message_context,
            ]
            logger.info(
                "Conversation context built (duration_ms=%.1f, prior_turns=%s).",
                (time.perf_counter() - context_started) * 1000,
                len(prior_messages) // 2,
            )
            answer_started = asyncio.Event()
            answer_visible_started = asyncio.Event()
            generation_started_at = time.perf_counter()
            message = update.effective_message
            preview = None
            if (
                update.guest_message is None
                and update.effective_chat.type == ChatType.PRIVATE
                and message.business_connection_id is None
            ):
                preview = RichMessageDraft(
                    message,
                    context.bot,
                    generation_started_at,
                )
            preview_task = (
                asyncio.create_task(preview.run())
                if preview is not None
                else None
            )
            typing_task = asyncio.create_task(
                _keep_typing(
                    context,
                    update.effective_chat.id,
                    answer_started,
                )
            )

            search_client = context.application.bot_data.get(
                "search_client"
            )
            research_plan = build_research_plan(
                update.message.text,
                prior_messages,
            )
            search_request = research_plan.search_request
            category = (
                search_request.categories
                if search_request is not None
                else (
                    research_plan.kind.value
                    if research_plan.kind
                    in {ResearchKind.WEATHER, ResearchKind.SPORTS}
                    else "none"
                )
            )
            logger.info(
                "Chat search routing "
                "(request_id=%s, route=%s, category=%s).",
                request_id,
                research_plan.kind.value,
                category,
            )
            search_outcome = None
            reader_client = context.application.bot_data.get(
                "reader_client"
            )
            precomputed_answer = False
            answer = ""
            answer_sources = None
            news_feed_results = ()
            if (
                search_request is not None
                and search_request.intent == "news"
            ):
                news_client = context.application.bot_data.get(
                    "news_client"
                )
                if news_client is not None:
                    news_feed_results = await news_client.headlines(
                        search_request
                    )
            if research_plan.kind is ResearchKind.CLARIFY:
                search_outcome = SearchOutcome(
                    "clarify",
                    (),
                    research_plan.clarification or "",
                )
            elif research_plan.kind is ResearchKind.WEATHER:
                weather_client = context.application.bot_data.get(
                    "weather_client"
                )
                if weather_client is None:
                    answer = (
                        "I can’t check the forecast because structured "
                        "weather data is disabled."
                    )
                else:
                    outcome = await weather_client.forecast(
                        search_request.entity
                    )
                    logger.info(
                        "Weather provider result "
                        "(request_id=%s, outcome=%s).",
                        request_id,
                        outcome.status,
                    )
                    if (
                        outcome.status == "ok"
                        and outcome.forecast is not None
                    ):
                        forecast = outcome.forecast
                        answer = render_weather(
                            forecast.location.display_name,
                            forecast.location.timezone,
                            forecast.retrieved_at,
                            forecast.days,
                            "1",
                            WEATHER_SOURCES,
                            location_source_id="2",
                        )
                    elif outcome.status == "ambiguous":
                        choices = ", ".join(
                            location.display_name
                            for location in outcome.locations
                        )
                        answer = (
                            "Which location did you mean? "
                            f"{choices}"
                        )
                    elif outcome.status == "not_found":
                        answer = (
                            "I couldn’t find that city in the weather "
                            "location database."
                        )
                    else:
                        answer = (
                            "I couldn’t retrieve a verified forecast from "
                            "the weather data provider."
                        )
                precomputed_answer = True
            elif (
                research_plan.kind is ResearchKind.READ_URL
                and reader_client is None
            ):
                search_outcome = SearchOutcome(
                    "reader_disabled",
                    (),
                    research_plan.url or "",
                )
            elif (
                research_plan.kind is ResearchKind.READ_URL
                and not can_read_article(research_plan.url)
            ):
                search_outcome = SearchOutcome(
                    "reader_blocked",
                    (),
                    research_plan.url or "",
                )
            elif (
                reader_client is not None
                and research_plan.kind is ResearchKind.READ_URL
            ):
                try:
                    async def on_reader_event(event):
                        if (
                            preview is not None
                            and not answer_visible_started.is_set()
                        ):
                            status = format_search_progress(event)
                            if status:
                                await preview.set_status(status)

                    reader_outcome = await reader_client.read(
                        research_plan.url,
                        on_event=on_reader_event,
                    )
                    if (
                        reader_outcome.status == "ok"
                        and reader_outcome.result is not None
                    ):
                        result = reader_outcome.result
                        search_outcome = SearchOutcome(
                            "ok",
                            (
                                SearchResult(
                                    title=result.title,
                                    url=result.url,
                                    content=result.content,
                                    chunks=(
                                        make_page_chunks(
                                            result.content,
                                            search_request,
                                        )
                                        if search_request is not None
                                        else (SearchChunk(result.content),)
                                    ),
                                    kind=result.evidence_kind,
                                    publisher=result.publisher,
                                    retrieved_at=result.retrieved_at,
                                    published_at=result.published_at,
                                ),
                            ),
                            result.url,
                        )
                    else:
                        search_outcome = SearchOutcome(
                            f"reader_{reader_outcome.status}",
                            (),
                            research_plan.url or "",
                        )
                except Exception as error:
                    logger.warning(
                        "Reader request failed (%s).",
                        type(error).__name__,
                    )
                    search_outcome = SearchOutcome(
                        "reader_unavailable",
                        (),
                        research_plan.url or "",
                    )
            elif search_client is not None and search_request is not None:
                try:
                    async def on_search_event(event):
                        if (
                            preview is not None
                            and not answer_visible_started.is_set()
                        ):
                            status = format_search_progress(event)
                            if status:
                                await preview.set_status(status)

                    search_outcome = await search_client.search(
                        search_request,
                        on_event=on_search_event,
                        request_id=request_id,
                    )
                except Exception as error:
                    logger.warning(
                        "Search request failed (%s).",
                        type(error).__name__,
                    )
                    search_outcome = SearchOutcome(
                        "http",
                        (),
                        search_request.query,
                    )
                if search_outcome.status == "ok":
                    async def on_page_event(event):
                        if (
                            preview is not None
                            and not answer_visible_started.is_set()
                        ):
                            status = format_search_progress(event)
                            if status:
                                await preview.set_status(status)

                    search_outcome = await _read_research_pages(
                        search_outcome,
                        search_request,
                        reader_client,
                        on_page_event,
                    )
            elif search_request is not None:
                search_outcome = SearchOutcome(
                    "http",
                    (),
                    search_request.query,
                )

            if (
                search_outcome is not None
                and search_request is not None
                and search_request.intent == "news"
            ):
                search_outcome = merge_news_results(
                    search_outcome,
                    news_feed_results,
                    search_request,
                    NEWS_DEFAULT_TIMEZONE,
                )

            if search_outcome is not None:
                if search_outcome.status != "ok":
                    answer = (
                        "I couldn’t verify today’s Premier League scores."
                        if is_today_premier_league_scores(
                            update.message.text
                        )
                        else search_failure_message(search_outcome)
                    )
                    precomputed_answer = True
                elif (
                    search_request is not None
                    and search_request.intent == "news"
                ):
                    answer, cited_count = _render_dated_news(
                        search_outcome,
                        NEWS_DEFAULT_TIMEZONE,
                    )
                    precomputed_answer = True
                    logger.info(
                        "Chat citations delivered "
                        "(request_id=%s, cited_count=%s).",
                        request_id,
                        cited_count,
                    )
                elif research_plan.kind is ResearchKind.SPORTS:
                    extraction = await generate_answer(
                        scorecard_messages(
                            search_request.query,
                            search_outcome,
                        ),
                        context.application.bot_data["model_client"],
                    )
                    match = parse_scorecard_response(
                        extraction,
                        search_request.query,
                        search_outcome,
                        NEWS_DEFAULT_TIMEZONE,
                    )
                    if match.status is MatchStatus.UNKNOWN:
                        answer = (
                            "I couldn’t verify today’s Premier League scores."
                            if is_today_premier_league_scores(
                                update.message.text
                            )
                            else (
                                "I couldn’t verify that match from the "
                                "available sources."
                            )
                        )
                    else:
                        answer = format_unverified_scorecard(
                            match,
                            search_outcome,
                            NEWS_DEFAULT_TIMEZONE,
                        )
                    precomputed_answer = True
                else:
                    answer_sources = citation_sources(search_outcome)
                    if preview is not None:
                        await preview.set_sources(answer_sources)
                    messages.append({
                        "role": "user",
                        "content": format_search_evidence(
                            search_outcome
                        ),
                    })

            async def on_text_delta(text):
                if text.strip():
                    answer_started.set()
                    answer_visible_started.set()
                if preview is not None:
                    await preview.add_text(text)

            async def on_text_reset():
                nonlocal typing_task
                had_answer_text = answer_started.is_set()
                answer_started.clear()
                if preview is not None:
                    await preview.reset()
                if had_answer_text:
                    if not typing_task.done():
                        typing_task.cancel()
                        try:
                            await asyncio.wait_for(
                                typing_task,
                                timeout=0.05,
                            )
                        except (
                            asyncio.CancelledError,
                            asyncio.TimeoutError,
                        ):
                            pass
                    typing_task = asyncio.create_task(
                        _keep_typing(
                            context,
                            update.effective_chat.id,
                            answer_started,
                        )
                    )

            if precomputed_answer:
                await on_text_delta(answer)

            try:
                tool_handler = None
                if profile_photo_requested(update.message.text):
                    tool_handler = lambda call: execute_profile_photo_tool(
                        call,
                        update,
                        context,
                    )
                if not precomputed_answer:
                    answer = await generate_answer(
                        messages,
                        context.application.bot_data["model_client"],
                        tool_handler=tool_handler,
                        timings=model_timings,
                        on_text_delta=on_text_delta,
                        on_text_reset=on_text_reset,
                    )
                    logger.info(
                        "Chat model completion "
                        "(request_id=%s, duration_ms=%.1f).",
                        request_id,
                        (
                            time.perf_counter()
                            - generation_started_at
                        ) * 1000,
                    )
                if (
                    not precomputed_answer
                    and search_outcome is not None
                    and search_outcome.status == "ok"
                ):
                    cited_count = citation_count(
                        answer,
                        search_outcome,
                    )
                    logger.info(
                        "Chat citations delivered "
                        "(request_id=%s, cited_count=%s).",
                        request_id,
                        cited_count,
                    )
            finally:
                answer_started.set()
                await typing_task
                if preview_task is not None:
                    preview_task.cancel()
                    try:
                        await asyncio.wait_for(preview_task, timeout=0.05)
                    except asyncio.CancelledError:
                        pass
                    except asyncio.TimeoutError:
                        logger.warning(
                            "Telegram rich draft handoff timed out."
                        )
        except Exception as error:
            logger.error(
                "Chat request failed "
                "(request_id=%s, stage=handler, reason=%s).",
                request_id,
                type(error).__name__,
            )
            log_generation_error(error)
            await update.message.reply_text("Something went wrong. Try again.")
            return

        if not answer.strip():
            await update.message.reply_text("No response received.")
            return

        try:
            delivery_started = time.perf_counter()
            if answer_sources is not None:
                delivered_answer = await send_answer(
                    update.message,
                    answer,
                    context.bot,
                    sources=answer_sources,
                )
            else:
                delivered_answer = await send_answer(
                    update.message,
                    answer,
                    context.bot,
                )
            logger.info(
                "Telegram answer delivery "
                "(request_id=%s, duration_ms=%.1f).",
                request_id,
                (time.perf_counter() - delivery_started) * 1000,
            )
            logger.info(
                "Chat end-to-end (request_id=%s, duration_ms=%.1f, "
                "model_first_answer_text_ms=%s, "
                "telegram_first_preview_sent_ms=%s).",
                request_id,
                (time.perf_counter() - chat_started) * 1000,
                (
                    "%.1f" % model_timings["first_visible_text_ms"]
                    if model_timings.get("first_visible_text_ms") is not None
                    else "unavailable"
                ),
                (
                    "%.1f" % preview.first_preview_sent_ms
                    if preview is not None
                    and preview.first_preview_sent_ms is not None
                    else "unavailable"
                ),
            )
        except Exception as error:
            logger.error(
                "Telegram answer delivery failed "
                "(request_id=%s, reason=%s, duration_ms=%.1f).",
                request_id,
                type(error).__name__,
                (time.perf_counter() - delivery_started) * 1000,
            )
            try:
                await update.message.reply_text(
                    "I could not send the answer. Please try again."
                )
            except Exception as reply_error:
                logger.error(
                    "Telegram concise error delivery failed "
                    "(request_id=%s, reason=%s).",
                    request_id,
                    type(reply_error).__name__,
                )
            return

        history_answer = (
            delivered_answer
            if answer_sources is not None and delivered_answer
            else answer
        )
        record_turn(history, message_context, history_answer)
