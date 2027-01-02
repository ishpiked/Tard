import asyncio
import io
import json
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import httpx
from PIL import Image
from telegram import Bot, Message
from telegram.error import BadRequest, TimedOut

from handlers.chat import chat
from services.crawler import Figure, WebCrawler, extract_page_content, fetch_publisher_rss_fallback
from services.figures import Illustration, illustrate
from services.messaging import is_valid_rich_html, reply_photos, send_answer
from services.model import ModelClients
from services.planner import plan_request
from services.research_memory import ResearchMemoryStore
from services.routing import Decision
from services.search import SearchClient, SearchOutcome, SearchResult, WebLookup, build_search_request


PAGE = "https://museum.example/gallery"
ARTICLE = """<html><title>Pottery exhibit</title><body>
<nav><figure><img src="/logo.jpg"><figcaption>Site logo</figcaption></figure></nav>
<article><h1>Pottery exhibit</h1><p>The first room has a collection of red clay pottery.
The upper room displays cobalt porcelain from the coastal workshops.</p>
<figure><img data-src="/clay.jpg" src="/pixel.gif" alt="fallback">
<figcaption>Red <b>clay</b> &amp; stone &lt;workshop&gt;</figcaption></figure>
<figure><img src="https://cdn.example/blue.jpg"><figcaption>Cobalt porcelain vessels</figcaption></figure>
<figure><img src="https://127.0.0.1/bad.jpg"><figcaption>Should be rejected</figcaption></figure>
<figure><img src="/file?token=private"><figcaption>Should be rejected</figcaption></figure>
<figure hidden><img src="/ad.jpg"><figcaption>Hidden placement</figcaption></figure>
</article></body></html>"""


def message():
    return NS(text=f"Explain both rooms with photos {PAGE}", chat_id=15, message_id=18,
              message_thread_id=6, business_connection_id=None, reply_to_message=None, quote=None,
              external_reply=None, caption=None, reply_text=AsyncMock(), api_kwargs={})


def jpeg(color):
    output = io.BytesIO()
    Image.new("RGB", (360, 240), color=color).save(output, format="JPEG")
    return output.getvalue()


class ArticlePhotoTests(unittest.IsolatedAsyncioTestCase):
    async def test_news_with_pictures_still_downloads_when_both_classifiers_are_unavailable(self):
        text = "news in India with pictures in 3 bullets"
        req = build_search_request(text)
        async with httpx.AsyncClient(transport=httpx.MockTransport(AsyncMock())) as http:
            crawler = WebCrawler(http, verify_dns=False)
            crawler.read_photo = AsyncMock(return_value=jpeg("red"))
            lookup = WebLookup(NS(crawler=crawler), req, None)
            lookup.outcome = SearchOutcome("ok", (SearchResult(
                "India museum opens", PAGE, "Opening day", crawled=True, coverage="full",
                figures=(Figure(PAGE + "/hall.jpg", "Exhibition hall"),)),), req.query)
            lookup.visible_sources = {"1"}
            messages = [{"role": "system", "content": "Respond"}, {"role": "user", "content": text}]
            self.assertFalse(await illustrate(lookup, Decision(), "news in India without pictures", messages, None))
            photos = await illustrate(lookup, Decision(), text, messages, None)
            self.assertEqual([p.caption for p in photos], ["Exhibition hall"])
            crawler.read_photo.assert_awaited_once()

    def test_page_images_from_responsive_sources_and_structured_metadata(self):
        article = """<title>Ancient pottery collection</title>
        <meta property="og:image:secure_url" content="https://museum.example/lead.jpg">
        <meta name="twitter:image:src" content="https://localhost/private.jpg">
        <script type="application/ld+json">{"@graph":[
        {"@type":"Organization","image":"/company.jpg"},
        {"@type":"NewsArticle","image":[{"contentUrl":"/blue.webp","caption":"Blue pottery"},
        "/red.jpg","/avatar.jpg","/file.jpg?signature=hidden"]}]}</script>
        <article><p>The new gallery displays red and blue pottery made in a nearby village.
        Most of the collection was recently recovered.</p>
        <figure><picture><source data-srcset="/sm.jpg 200w, /lg.jpg 1024w, /xx.jpg 4000w">
        <img src="data:image/gif;base64,x"></picture><figcaption>Gallery entrance</figcaption></figure>
        <img data-lazy-srcset="/tiny.jpg 80w, /hall.png 720w" alt="The main hall"></article>"""
        photos = extract_page_content(article, PAGE).figures
        self.assertEqual([f.url.rsplit("/", 1)[1] for f in photos],
                         ["lg.jpg", "hall.png", "blue.webp", "red.jpg", "lead.jpg"])
        self.assertEqual(photos[-1].caption, "From Ancient pottery collection")

    async def test_feed_image_stays_with_its_article_and_requires_readable_evidence(self):
        feed = """<rss xmlns:media="http://search.yahoo.com/mrss/"><channel>
        <item><title>Pottery exhibition opens</title><link>https://museum.example/gallery</link>
        <media:group><media:content url="https://cdn.example/room.jpg" medium="image"/>
        <media:content url="https://cdn.example/trailer.mp4" medium="video"/></media:group>
        <enclosure url="https://127.0.0.1/bad" type="image/png"/></item>
        <item><title>Second exhibition announced</title><link>https://museum.example/next</link></item>
        </channel></rss>"""
        async with httpx.AsyncClient(transport=httpx.MockTransport(
                lambda r: httpx.Response(200, text=feed))) as http:
            with patch("services.crawler._PUBLISHER_RSS_FEEDS", {"world": (("Paper", "https://paper.example/feed"),)}):
                hits = await fetch_publisher_rss_fallback(http, "", asyncio.get_running_loop().time() + 5)
            self.assertFalse(hits[1].figures)
            req = build_search_request("news today")
            service = SearchClient(http_client=http, enable_direct_crawl=True)
            lead = next(r for r in service._hits_to_results(hits, req) if r.url == PAGE)
            self.assertFalse(lead.crawled)
            opened = service._merge_crawled_page(lead, extract_page_content(ARTICLE, PAGE), req)
            self.assertEqual(opened.figures[-1].url, "https://cdn.example/room.jpg")
            store = ResearchMemoryStore()
            for i, (result, visible) in enumerate(((lead, {"1"}), (opened, set()), (opened, {"1"})), 1):
                store.remember(chat_id=1, thread_id=2, message_ids=[i], query="news", results=(result,),
                               visible_sources=visible)
                saved = store.get(chat_id=1, thread_id=2, message_id=i)
                self.assertEqual(bool(saved.sources[0].figures), i == 3)
            self.assertIsNone(store.get(chat_id=1, thread_id=3, message_id=3))

    async def test_news_then_visual_reply_and_standalone_illustrated_briefing(self):
        bulletin = "- **Museum reopens** with a pottery exhibit.\n- **Harbour opens** a new ferry terminal."
        queries = ["what's the news today", "attach sum images",
                   "gimme some news, in bullet points with some visuals attached if possible"]
        routes = [json.dumps(dict(intent=intent, delivery="text", focus="", visual=visual, layout=layout))
                  for intent, visual, layout in [("headlines", False, ""), ("headlines", True, "bullets")]]
        now = datetime.now(timezone.utc)
        records = tuple(SearchResult(title, url, content, published_at=now, crawled=True, coverage="full",
                                     figures=(Figure(url + ".jpg", caption),)) for title, url, content, caption in [
            ("Museum reopens", PAGE, "The pottery exhibit is now open.", "Pottery at the museum"),
            ("Harbour opens", "https://port.example/pier", "The ferry terminal is open.", "Harbour ferry terminal"),
        ])
        ids = iter((20, 22, 24))

        async def send(method, *args, **kwargs):
            return {"message_id": next(ids)} if method == "sendRichMessage" else True

        bot = NS(id=90, username="Tardbot", do_api_request=AsyncMock(side_effect=send))
        store = ResearchMemoryStore()
        async with httpx.AsyncClient(transport=httpx.MockTransport(AsyncMock())) as http:
            crawler = WebCrawler(http, verify_dns=False)
            crawler.read_photo = AsyncMock(side_effect=lambda url: jpeg("blue" if "port" in url else "red"))
            search = NS(crawler=crawler, search=AsyncMock(return_value=SearchOutcome("ok", records, "news")))
            context = NS(bot=bot, chat_data={}, application=NS(bot_data={
                "model_client": ModelClients(), "search_client": search, "research_memory": store}))
            with (patch("handlers.chat._keep_typing", AsyncMock()),
                  patch("services.routing.classify_json", side_effect=routes) as classify,
                  patch("services.figures.classify_json", side_effect=[None, '{"photos":[1,2]}']) as select,
                  patch("handlers.chat.generate_answer", side_effect=[bulletin, bulletin]) as gen):
                for i, text in enumerate(queries):
                    incoming = message()
                    incoming.text, incoming.message_id = text, 19 + 2 * i
                    if i == 1:
                        incoming.reply_to_message = NS(message_id=20, text=bulletin, from_user=NS(id=90, is_bot=True))
                    update = NS(message=incoming, effective_message=incoming, effective_user=NS(
                        id=15, username="user", full_name="User"), effective_chat=NS(id=15, type="private"),
                        guest_message=None)
                    await chat(update, context)
        self.assertEqual(classify.await_count, 2)
        self.assertEqual(gen.await_count, 2)
        self.assertIsNotNone(store.get(chat_id=15, thread_id=6, message_id=24))
        self.assertEqual(search.search.await_count, 2)
        for call in search.search.await_args_list:
            request = call.args[0]
            self.assertEqual((request.intent, request.time_range, request.entity), ("news", "day", ""))
            self.assertNotIn("visuals", request.query)
        self.assertEqual(select.await_count, 2)
        self.assertTrue(select.await_args_list[0].args[2]["continuation"])
        self.assertIn("one Markdown bullet per distinct", gen.await_args.args[0][0]["content"])
        self.assertIn("attaching 2", gen.await_args_list[1].args[0][0]["content"])
        replies = [call.args[1]["rich_message"] for call in bot.do_api_request.await_args_list
                   if call.args[0] == "sendRichMessage"]
        self.assertEqual([len(r.get("media", [])) for r in replies], [0, 2, 2])
        self.assertTrue(replies[1]["html"].startswith("<figure>"))
        self.assertEqual(replies[1]["html"].count("<figcaption>"), 2)
        html = replies[-1]["html"]
        self.assertIn("</ul><figure>", html)
        self.assertIn("<cite>museum.example</cite>", html)
        self.assertLess(html.index("article0"), html.index("Harbour opens"))
        self.assertLess(html.index("Harbour opens"), html.index("article1"))
        self.assertNotIn("base64", str(context.chat_data))
        self.assertNotIn(".jpg", str(context.chat_data))

    async def test_refresh_only_eligible_articles_and_deliver_without_a_chat_model(self):
        paths = []

        def http(request):
            paths.append(request.url.path)
            if request.url.path == "/robots.txt":
                return httpx.Response(404)
            if request.url.path == "/gallery":
                return httpx.Response(200, text=ARTICLE, headers={"Content-Type": "text/html"})
            return httpx.Response(200, content=jpeg("red"), headers={"Content-Type": "image/jpeg"})

        store = ResearchMemoryStore()
        records = (SearchResult("Pottery exhibit", PAGE, "Red clay pottery on display", crawled=True),
                   SearchResult("Hidden story", PAGE + "/hidden", "Private", crawled=True),
                   SearchResult("Preview", PAGE + "/preview", "Preview", crawled=True, coverage="preview"),
                   SearchResult("Snippet", PAGE + "/snippet", "Snippet"))
        store.remember(chat_id=15, thread_id=6, message_ids=[15], query="news", results=records,
                       visible_sources={"1", "3", "4"})
        async with httpx.AsyncClient(transport=httpx.MockTransport(http)) as client:
            bot = NS(id=90, username="Tardbot", do_api_request=AsyncMock(return_value={"message_id": 20}))
            crawler = WebCrawler(client, verify_dns=False)
            search = NS(crawler=crawler, search=AsyncMock())
            context = NS(bot=bot, chat_data={}, application=NS(bot_data={
                "model_client": ModelClients(), "search_client": search, "research_memory": store}))
            incoming = message()
            incoming.text = "attach sum images"
            incoming.reply_to_message = NS(message_id=15, from_user=NS(id=90, is_bot=True), api_kwargs={
                "rich_message": {"blocks": [{"type": "paragraph", "text": "Red clay pottery exhibit."}]}})
            update = NS(message=incoming, effective_message=incoming, effective_user=NS(
                id=15, username="user", full_name="User"), effective_chat=NS(id=15, type="private"), guest_message=None)
            with (patch("handlers.chat._keep_typing", AsyncMock()),
                  patch("handlers.chat.generate_answer") as gen):
                await chat(update, context)
            gen.assert_not_awaited()
            search.search.assert_not_awaited()
        self.assertIn("/gallery", paths)
        self.assertIn("/clay.jpg", paths)
        self.assertFalse(set(paths) & {"/gallery/hidden", "/gallery/preview", "/gallery/snippet"})
        replies = [call.args[1] for call in bot.do_api_request.await_args_list if call.args[0] == "sendRichMessage"]
        self.assertEqual(len(replies), 1)
        self.assertIn("article0", replies[0])
        self.assertEqual(replies[0]["reply_parameters"]["message_id"], incoming.message_id)

    async def test_photo_only_rejection_uses_real_uploads_and_timeout_never_duplicates(self):
        photos = (Illustration("Museum", jpeg("red"), "jpg"), Illustration("Harbour", jpeg("blue"), "jpg"))
        sent = []
        source = {"message_id": 20, "chat": {"type": "private", "id": 15}, "date": 123}

        async def api(url, method, request_data=None, **kwargs):
            action = url.rsplit("/", 1)[-1]
            if action == "getMe":
                item = {"id": 90, "is_bot": True, "first_name": "Tard", "username": "Tardbot"}
            elif action == "sendRichMessage":
                return 400, json.dumps({"ok": False, "error_code": 400, "description": "Bad Request"}).encode()
            else:
                sent.append((action, request_data.json_parameters, request_data.multipart_data))
                item = [source, dict(source, message_id=21)] if action == "sendMediaGroup" else source
            return 200, json.dumps({"ok": True, "result": item}).encode()

        with patch("telegram.request.HTTPXRequest.do_request", side_effect=api):
            async with Bot("90:TEST_TOKEN") as bot:
                incoming = Message.de_json(source, bot)
                await reply_photos(incoming, bot, photos)
                await reply_photos(incoming, bot, photos[:1])
        self.assertEqual([action for action, _, _ in sent], ["sendMediaGroup", "sendPhoto"])
        album, files = sent[0][1], sent[0][2]
        self.assertEqual(len(files), 2)
        names = [item["media"].removeprefix("attach://") for item in json.loads(album["media"])]
        self.assertEqual([files[key][1] for key in names], [p.data for p in photos])
        self.assertEqual(sent[1][2]["photo"][1], photos[0].data)
        for _, params, _ in sent:
            self.assertEqual(json.loads(params["reply_parameters"])["message_id"], 20)
        msg = message()
        msg.reply_photo, msg.reply_media_group = AsyncMock(), AsyncMock()
        bot = NS(do_api_request=AsyncMock(side_effect=TimedOut()))
        with self.assertRaises(TimedOut):
            await reply_photos(msg, bot, photos)
        msg.reply_media_group.assert_not_awaited()
        msg.reply_photo.assert_not_awaited()

    async def test_unavailable_or_duplicate_photos_use_ranked_backups(self):
        text = "Could I see those?"
        req = build_search_request("world news today")
        choice = Decision("illustrate", visual=True)
        self.assertIsNone(plan_request(None, text, decision=choice).search_request)
        self.assertTrue(plan_request(None, "Stay offline, " + text, decision=choice).offline)
        async with httpx.AsyncClient(transport=httpx.MockTransport(AsyncMock())) as http:
            crawler = WebCrawler(http, verify_dns=False)
            crawler.read_photo = AsyncMock(side_effect=[None, jpeg("blue"), jpeg("blue"), jpeg("red")])
            lookup = WebLookup(NS(crawler=crawler), req, None)
            lookup.outcome = SearchOutcome("ok", (SearchResult(
                "Museum exhibit", PAGE, "Museum exhibit opened", crawled=True,
                figures=tuple(Figure(PAGE + str(i), "Room number " + str(i)) for i in range(4))),), req.query)
            lookup.visible_sources = {"1"}
            messages = [{"role": "system", "content": "Respond"}, {"role": "user", "content": text}]
            with patch("services.figures.classify_json", return_value='{"photos":[1,2,3,4]}'):
                with patch("services.figures.check_input_budget", side_effect=[(True,), (False,)]):
                    photos = await illustrate(lookup, choice, text, messages, None)
                self.assertEqual([p.caption for p in photos], ["Room number 1", "Room number 3"])
                self.assertEqual(messages[-1]["content"], text)
                self.assertIn("attaching 2", messages[0]["content"])
                self.assertFalse(await illustrate(lookup, choice, "text only", messages, None))
            with patch("services.figures.classify_json", return_value='{"photos":[]}'):
                self.assertFalse(await illustrate(lookup, choice, text, messages, None))
                self.assertIn("No suitable article photo", messages[0]["content"])
            self.assertEqual(crawler.read_photo.await_count, 4)

    async def test_selected_story_excludes_other_replies_and_requires_a_matching_choice(self):
        store = ResearchMemoryStore()
        records = [SearchResult(title, "https://journal.example/" + slug, title, crawled=True,
                                figures=(Figure(PAGE + "/" + slug + ".jpg", title),))
                   for title, slug in (("Museum exhibition opens", "museum"),
                                       ("Harbour ferry terminal renovation", "pier"),
                                       ("Festival programme announced", "festival"))]
        store.remember(chat_id=15, thread_id=6, message_ids=[11], query="news", results=records[:2])
        store.remember(chat_id=15, thread_id=6, message_ids=[12], query="news", results=records[2:])
        previous = store.get(chat_id=15, thread_id=6, message_id=11)
        choice = Decision("illustrate", visual=True)
        question = "Can I see this one?"
        messages = [{"role": "system", "content": "Respond"}, {"role": "user", "content": question}]
        async with httpx.AsyncClient(transport=httpx.MockTransport(AsyncMock())) as http:
            crawler = WebCrawler(http, verify_dns=False)
            crawler.read_photo = AsyncMock(return_value=jpeg("blue"))
            lookup = WebLookup(NS(crawler=crawler), None, None)
            with patch("services.figures.classify_json", side_effect=[None, '{"photos":[1]}']) as select:
                for expected in (0, 1):
                    photos = await illustrate(lookup, choice, question, messages, None, previous=previous,
                                              excerpt="Harbour ferry terminal")
                    self.assertEqual(len(photos), expected)
                self.assertEqual([p["title"] for p in select.await_args.args[2]["photos"]], [records[1].title])
            crawler.read_photo.assert_awaited_once_with(PAGE + "/pier.jpg")

    async def test_nested_lists_and_ordered_steps_keep_intact_with_photos(self):
        bot = NS(do_api_request=AsyncMock(return_value={"message_id": 42}))
        images = (Illustration("Pottery exhibition", jpeg("red"), "jpg"),)
        for structure in ("<ul><li>Gallery<ul><li>Pottery exhibition</li></ul></li></ul>",
                          "<ol><li>Pottery exhibition</li><li>Exit</li></ol>"):
            await send_answer(message(), structure, bot, photos=images)
            html = bot.do_api_request.await_args.args[1]["rich_message"]["html"]
            self.assertTrue(html.startswith(structure + "<figure>"), html)

    def test_captions_keep_their_own_source_and_respect_restrictions(self):
        result = extract_page_content(ARTICLE, PAGE)
        self.assertEqual([(f.url, f.caption) for f in result.figures], [
            ("https://museum.example/clay.jpg", "Red clay & stone <workshop>"),
            ("https://cdn.example/blue.jpg", "Cobalt porcelain vessels"),
        ])
        gated = '<meta name="isAccessibleForFree" content="false">' + ARTICLE
        self.assertFalse(extract_page_content(gated, PAGE).figures)
        self.assertFalse(is_valid_rich_html('<img src="tg://photo?id=article0"/>'))

    async def test_article_to_vision_and_telegram_multipart(self):
        def http(request):
            if request.url.path == "/robots.txt":
                return httpx.Response(404)
            if request.url.path == "/gallery":
                return httpx.Response(200, text=ARTICLE, headers={"Content-Type": "text/html"})
            return httpx.Response(200, content=jpeg("blue" if "blue" in request.url.path else "red"),
                                  headers={"Content-Type": "image/jpeg"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(http)) as client:
            search = SearchClient(http_client=client, enable_direct_crawl=True,
                                  crawler=WebCrawler(client, verify_dns=False))
            bot = Bot("90:TEST_TOKEN")
            message_in = message()
            update = NS(message=message_in, effective_message=message_in, effective_user=NS(
                id=15, username="user", full_name="User"), effective_chat=NS(id=15, type="private"),
                guest_message=None)
            context = NS(bot=bot, chat_data={}, application=NS(
                bot_data={"model_client": object(), "search_client": search}))
            payloads = []

            async def api(url, method, request_data=None, **kwargs):
                item = {"id": 90, "is_bot": True, "first_name": "Tard", "username": "Tardbot"}
                if url.endswith("/sendRichMessage"):
                    payloads.append((request_data.json_parameters, request_data.multipart_data))
                    item = {"message_id": 20, "chat": {"type": "private", "id": 15}, "date": 123}
                return 200, json.dumps({"ok": True, "result": item}).encode()

            with (patch("telegram.request.HTTPXRequest.do_request", side_effect=api),
                  patch("handlers.chat._keep_typing", AsyncMock()),
                  patch("services.figures.classify_json", return_value='{"photos":[1,2,1,80]}'),
                  patch("handlers.chat.generate_answer", return_value="Red clay downstairs.\n\nCobalt porcelain upstairs.") as generate):
                async with bot:
                    await chat(update, context)
            self.assertEqual(len(payloads), 1, message_in.reply_text.await_args)
            parts = generate.await_args.args[0][-1]["content"]
            self.assertEqual(sum(p["type"] == "image_url" for p in parts), 2)
            self.assertNotIn("blue.jpg", str(parts))
            params, files = payloads[0]
            self.assertEqual(set(files), {"article0", "article1"})
            self.assertEqual(int(params["message_thread_id"]), 6)
            rich = json.loads(params["rich_message"])
            self.assertEqual(rich["media"][0]["media"]["media"], "attach://article0")
            html = rich["html"]
            self.assertIn("Red clay &amp; stone &lt;workshop&gt;", html)
            self.assertLess(html.index("article0"), html.index("upstairs"))
            self.assertLess(html.index("upstairs"), html.index("article1"))
            self.assertNotIn("https://", html)
            self.assertNotIn("base64", str(context.chat_data))

    async def test_photo_rejections_do_not_repeat_an_uncertain_delivery(self):
        images = (Illustration("Red clay vessel", jpeg("red"), "jpg"),)
        pair = images + (Illustration("Blue porcelain", jpeg("blue"), "jpg"),)
        bot = NS(do_api_request=AsyncMock(side_effect=[BadRequest("Media unavailable"), {"message_id": 9}]))
        self.assertEqual(await send_answer(message(), "Red pottery", bot, photos=pair), [9])
        self.assertEqual(len(bot.do_api_request.await_args.args[1]["rich_message"]["media"]), 1)
        bot = NS(do_api_request=AsyncMock(side_effect=[BadRequest("Media unavailable"), {"message_id": 10}]))
        self.assertEqual(await send_answer(message(), "Red pottery", bot, photos=images), [10])
        self.assertNotIn("media", bot.do_api_request.await_args.args[1]["rich_message"])
        bot.do_api_request = AsyncMock(side_effect=TimedOut())
        with self.assertRaises(TimedOut):
            await send_answer(message(), "Red pottery", bot, photos=images)
        self.assertEqual(bot.do_api_request.await_count, 1)

    async def test_photo_policy_redirects_limits_and_content_types(self):
        seen = []

        def http(request):
            path = request.url.path
            seen.append((request.url.host, path))
            if path == "/robots.txt":
                return httpx.Response(200, text="User-agent: *\nDisallow: /restricted")
            if path == "/redirect":
                return httpx.Response(302, headers={"Location": "https://127.0.0.1/private"})
            if path == "/bad":
                return httpx.Response(200, text="not an image")
            return httpx.Response(200, content=b"x" * 101, headers={"Content-Type": "image/png"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(http)) as client:
            crawler = WebCrawler(client, verify_dns=False)
            self.assertFalse(any(await asyncio.gather(*(crawler.read_photo("https://museum.example/" + path, limit=100)
                                                       for path in ("bad", "redirect", "restricted", "large")))))
        self.assertNotIn(("127.0.0.1", "/private"), seen)
        self.assertNotIn(("museum.example", "/restricted"), seen)
