import asyncio
import io
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, patch

import httpx
from PIL import Image
from telegram import Bot
from telegram.error import BadRequest, TimedOut

from handlers.chat import chat
from services.crawler import WebCrawler, extract_page_content
from services.figures import Illustration
from services.messaging import is_valid_rich_html, send_answer
from services.search import SearchClient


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
