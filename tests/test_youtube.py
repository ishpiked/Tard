import asyncio
import json
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import requests
from telegram import Bot, Update

from bot import build_application
from handlers.chat import chat
from services.budget import check_input_budget
from services.formatting import format_answer
from services.youtube import Captions, fetch_transcript, parse_youtube_video_id, video_lookup


VIDEO = "AbCdEfG1234"
URL = "https://youtu.be/" + VIDEO


class VideoTests(unittest.IsolatedAsyncioTestCase):
    def test_exact_urls_and_reply_routing(self):
        for url in (URL + "?si=ignored", "youtube.com/watch?v=" + VIDEO,
                    "https://m.youtube.com/shorts/" + VIDEO,
                    "https://www.youtube-nocookie.com/embed/" + VIDEO,
                    "https://www.youtube.com/live/" + VIDEO):
            self.assertEqual(parse_youtube_video_id(url), VIDEO)
        for url in ("https://youtu.be.example/" + VIDEO, "https://youtu.be@invalid.test/" + VIDEO,
                    "https://youtube.com/watch?v=" + VIDEO + "&v=" + VIDEO, URL + "/extra",
                    "https://youtube.com:9000/watch?v=" + VIDEO, "file://youtu.be/" + VIDEO):
            self.assertIsNone(parse_youtube_video_id(url))
        parent = SimpleNamespace(text=URL)
        message = SimpleNamespace(text="hello", reply_to_message=parent)
        self.assertIsNone(video_lookup(message, "hello"))
        self.assertIsNone(video_lookup(message, "stay offline and summarize"))
        self.assertEqual(video_lookup(message, "transcribe this").video_id, VIDEO)
        message.quote = SimpleNamespace(text="different subject")
        self.assertIsNone(video_lookup(message, "transcribe this"))
        message.quote.entities = [SimpleNamespace(type="text_link", url=URL)]
        self.assertEqual(video_lookup(message, "summarize").video_id, VIDEO)

    async def test_live_library_against_isolated_http_responses(self):
        def response(data):
            item = requests.Response()
            item.status_code = 200
            item._content = data.encode("utf-8")
            return item

        def track(code, kind):
            return {
                "languageCode": code, "kind": kind,
                "name": {"runs": [{"text": code}], "simpleText": code},
                "baseUrl": f"https://www.youtube.com/api/timedtext?v={VIDEO}&lang={code}&kind={kind}",
            }

        player = {
            "playabilityStatus": {"status": "OK"},
            "captions": {"playerCaptionsTracklistRenderer": {
                "captionTracks": [track("hi", "asr"), track("en", ""), track("hi", "")],
            }},
        }
        with patch("requests.adapters.HTTPAdapter.send", side_effect=[
            response('{"INNERTUBE_API_KEY":"fixture"}'),
            response(json.dumps(player)),
            response('<transcript><text start="2.2" dur="1">A sample</text></transcript>'),
        ]) as send:
            result = await fetch_transcript(VIDEO, "hi")
        self.assertEqual(result, Captions(((2, "A sample"),), "hi", False))
        self.assertIn("lang=hi", send.call_args.args[0].url)
        for call in send.call_args_list:
            self.assertTrue(call.args[0].url.startswith("https://www.youtube.com/"))
            self.assertEqual(call.kwargs["timeout"], (3, 6))

    async def test_challenge_is_not_followed(self):
        redirect = requests.Response()
        redirect.status_code = 302
        redirect.request = requests.Request("GET", "https://www.youtube.com/watch?v=" + VIDEO).prepare()
        redirect.url = redirect.request.url
        redirect._content = b""
        redirect.headers["Location"] = "https://www.google.com/sorry/index"
        with patch("requests.adapters.HTTPAdapter.send", return_value=redirect) as send:
            result = await fetch_transcript(VIDEO)
        self.assertEqual(result, "restricted")
        send.assert_called_once()

    async def test_timeout_keeps_slot_until_worker_exits(self):
        gate = threading.Event()
        finished = threading.Event()
        def blocked(_):
            gate.wait(1)
            finished.set()
            return []

        with patch("services.youtube._SLOTS", threading.BoundedSemaphore(1)), \
                patch("services.youtube.yt.YouTubeTranscriptApi") as client:
            client.return_value.list.side_effect = blocked
            try:
                self.assertEqual(await fetch_transcript(VIDEO, timeout=0.03), "timeout")
                self.assertEqual(await fetch_transcript(VIDEO), "busy")
            finally:
                gate.set()
                await asyncio.to_thread(finished.wait, 1)
                await asyncio.get_running_loop().shutdown_default_executor()

    async def test_long_video_includes_end_and_relevant_late_passages(self):
        rows = [(i * 60, str(i) + " word" * 90) for i in range(200)]
        rows[165] = (165 * 60, "Telescope discussion")
        transcript = Captions(tuple(rows), "en", False)
        for request, expected in (("summarize", "199 word"), ("What about the telescope?", "Telescope discussion")):
            lookup = video_lookup(SimpleNamespace(text=URL), request)
            messages = [
                {"role": "system", "content": "a" * 13000},
                {"role": "user", "content": "x" * 5000},
                {"role": "assistant", "content": "y" * 5000},
                {"role": "user", "content": request},
            ]
            with patch("services.youtube.fetch_transcript", AsyncMock(return_value=transcript)):
                self.assertIsNone(await lookup.prefetch(messages))
            self.assertTrue(check_input_budget(messages)[0])
            self.assertIn(expected, messages[-1]["content"])
            self.assertTrue(messages[-1]["content"].endswith(request))
            self.assertIn("selected caption excerpts", lookup.resolve("Result"))

    async def test_subtitle_upload_is_escaped_and_never_uses_youtube(self):
        for name, data in (
            ("subtitles.srt", b"1\r\n00:00:06,210 --> 00:00:09,000\r\n<i>A & B</i>"),
            ("subtitles.vtt", b"WEBVTT\n\n00:06.210 --> 00:09.000\nA & B"),
        ):
            doc = SimpleNamespace(file_name=name, file_id="captions")
            bot = SimpleNamespace(get_file=AsyncMock(return_value=SimpleNamespace(
                download_as_bytearray=AsyncMock(return_value=data),
            )))
            lookup = video_lookup(SimpleNamespace(document=doc), "transcribe", bot=bot)
            with patch("services.youtube.fetch_transcript", AsyncMock()) as fetch:
                answer = await lookup.prefetch([])
            fetch.assert_not_awaited()
            self.assertIn("0:06  A &amp; B", format_answer(answer))
            doc.file_size = 600_000
            self.assertIn("512 KB", await lookup.prefetch([]))
            bot.get_file.assert_awaited_once()

    async def test_attachment_without_caption_reaches_private_chat(self):
        update = Update.de_json({"update_id": 1, "message": {
            "message_id": 10, "date": 1, "chat": {"id": 18, "type": "private"},
            "from": {"id": 18, "is_bot": False, "first_name": "Alex"},
            "document": {"file_id": "vtt", "file_unique_id": "id", "file_name": "sample.vtt"},
        }}, Bot("99:TEST_TOKEN"))
        app = build_application("99:TEST_TOKEN")
        route = next(h for h in app.handlers[0] if h.check_update(update))
        self.assertIs(route.callback, chat)
