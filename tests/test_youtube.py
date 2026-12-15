import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from services.formatting import render_answer
from services.youtube import (
    Transcript,
    TranscriptOutcome,
    TranscriptSegment,
    VideoRequest,
    _fetch_transcript_sync,
    _select_track,
    build_video_prompt,
    fetch_transcript,
    find_video_request,
    finalize_video_answer,
    parse_youtube_video_id,
    video_failure_message,
)


VIDEO_ID = "Abcdef_123-"
WATCH_URL = f"https://www.youtube.com/watch?v={VIDEO_ID}"


class YouTubeLinkTests(unittest.TestCase):
    def test_supported_video_url_shapes(self):
        urls = (
            WATCH_URL,
            f"https://youtu.be/{VIDEO_ID}",
            f"https://youtube.com/shorts/{VIDEO_ID}",
            f"https://www.youtube.com/embed/{VIDEO_ID}",
            f"https://m.youtube.com/live/{VIDEO_ID}",
        )
        for url in urls:
            with self.subTest(url=url):
                self.assertEqual(parse_youtube_video_id(url), VIDEO_ID)

    def test_rejects_lookalikes_non_video_urls_and_bad_ids(self):
        urls = (
            f"https://youtube.com.evil.example/watch?v={VIDEO_ID}",
            f"https://evil.youtube.com/watch?v={VIDEO_ID}",
            f"https://youtu.be.evil.example/{VIDEO_ID}",
            f"https://youtube.com@evil.example/watch?v={VIDEO_ID}",
            f"https://youtube.com/watch?v={VIDEO_ID[:-1]}",
            "https://youtube.com/watch?v=short&list=PL123",
            "https://youtube.com/playlist?list=PL123",
            "https://youtube.com/@channel",
            f"ftp://youtube.com/watch?v={VIDEO_ID}",
            f"https://youtube.com:444/watch?v={VIDEO_ID}",
        )
        for url in urls:
            with self.subTest(url=url):
                self.assertIsNone(parse_youtube_video_id(url))

    def test_finds_hidden_current_link_and_exact_quoted_link(self):
        current = SimpleNamespace(
            text="summarize this",
            entities=[
                SimpleNamespace(
                    type="text_link",
                    url=WATCH_URL,
                )
            ],
            quote=None,
            reply_to_message=None,
        )
        result = find_video_request(current, current.text)
        self.assertEqual(result.video_id, VIDEO_ID)
        self.assertIsNone(result.question)

        quote_text = "see the clip"
        quoted = SimpleNamespace(
            text=quote_text,
            entities=[
                SimpleNamespace(
                    type="text_link",
                    url=WATCH_URL,
                )
            ],
            rich_texts=None,
        )
        current = SimpleNamespace(
            text="what did they say about X?",
            entities=None,
            quote=quoted,
            reply_to_message=None,
        )
        result = find_video_request(current, current.text)
        self.assertEqual(result.video_id, VIDEO_ID)
        self.assertEqual(result.question, current.text)

    def test_finds_parent_url_entity_and_handles_utf16_offsets(self):
        parent_text = "🎬 " + WATCH_URL
        url_offset = len("🎬 ".encode("utf-16-le")) // 2
        parent = SimpleNamespace(
            text=parent_text,
            entities=[
                SimpleNamespace(
                    type="url",
                    offset=url_offset,
                    length=len(WATCH_URL),
                )
            ],
        )
        current = SimpleNamespace(
            text="what did they say about X?",
            entities=None,
            quote=None,
            reply_to_message=parent,
        )
        result = find_video_request(current, current.text)
        self.assertEqual(result.video_id, VIDEO_ID)
        self.assertEqual(result.question, current.text)

    def test_invalid_youtube_link_is_a_route_without_a_transcript_id(self):
        current = SimpleNamespace(
            text=f"https://youtube.com.evil.example/watch?v={VIDEO_ID}",
            entities=None,
            quote=None,
            reply_to_message=None,
        )
        result = find_video_request(current, current.text)
        self.assertEqual(result.status, "invalid_link")
        self.assertIsNone(result.video_id)

    def test_explicit_caption_language_is_extracted(self):
        current = SimpleNamespace(
            text=WATCH_URL,
            entities=None,
            quote=None,
            reply_to_message=None,
        )
        result = find_video_request(
            current,
            "summarize this using Hindi captions",
        )
        self.assertEqual(result.language, "hi")


class TranscriptTests(unittest.TestCase):
    class FakeSession:
        def __init__(self):
            self.calls = []
            self.closed = False

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.closed = True

        def request(self, method, url, **kwargs):
            self.calls.append((method, url, kwargs))

    class FakeTrack:
        def __init__(self, language, code, generated, text):
            self.language = language
            self.language_code = code
            self.is_generated = generated
            self.text = text

        def fetch(self):
            text = self.text

            class FakeFetched:
                language = self.language
                language_code = self.language_code

                def __iter__(self):
                    return iter([
                        SimpleNamespace(
                            text=text,
                            start=12.5,
                            duration=2.0,
                        ),
                        SimpleNamespace(
                            text="second caption",
                            start=15,
                            duration=3,
                        ),
                    ])

            return FakeFetched()

    def make_dependencies(self, tracks, error_name=None, error=None):
        session_class = self.FakeSession
        api_ids = []
        sessions = []

        class FakeAPI:
            def __init__(self, http_client):
                self.http_client = http_client
                sessions.append(http_client)

            def list(self, video_id):
                api_ids.append(video_id)
                self.http_client.request("GET", "https://captions.invalid")
                if error_name is not None:
                    raise getattr(library, error_name)("failure")
                if error is not None:
                    raise error
                return tracks

        class ApiError(Exception):
            pass

        class TranscriptError(ApiError):
            pass

        classes = {
            name: type(name, (TranscriptError,), {})
            for name in (
                "TranscriptsDisabled",
                "NoTranscriptFound",
                "RequestBlocked",
                "IpBlocked",
                "VideoUnavailable",
                "VideoUnplayable",
                "AgeRestricted",
                "YouTubeRequestFailed",
            )
        }
        library = SimpleNamespace(
            YouTubeTranscriptApi=FakeAPI,
            YouTubeTranscriptApiException=TranscriptError,
            **classes,
        )
        requests = SimpleNamespace(
            Session=session_class,
            exceptions=SimpleNamespace(
                Timeout=TimeoutError,
                RequestException=OSError,
            ),
        )
        return requests, library, api_ids, sessions

    def test_track_selection_prefers_english_then_hindi_then_first(self):
        english = SimpleNamespace(language_code="en", language="English")
        hindi = SimpleNamespace(language_code="hi", language="Hindi")
        spanish = SimpleNamespace(language_code="es", language="Spanish")
        self.assertIs(_select_track([spanish, hindi, english], None), english)
        self.assertIs(_select_track([spanish, hindi], None), hindi)
        self.assertIs(
            _select_track([english, hindi, spanish], "es"),
            spanish,
        )

    def test_fetch_preserves_caption_data_and_sets_http_timeout(self):
        hindi = self.FakeTrack(
            "Hindi",
            "hi",
            True,
            "नमस्ते",
        )
        dependencies = self.make_dependencies([hindi])
        with patch(
            "services.youtube._load_transcript_dependencies",
            return_value=dependencies[:2],
        ):
            outcome = _fetch_transcript_sync(VIDEO_ID, None)

        self.assertEqual(dependencies[2], [VIDEO_ID])
        self.assertEqual(
            dependencies[3][0].calls[0][2]["timeout"],
            (4.0, 8.0),
        )
        self.assertEqual(outcome.status, "ok")
        self.assertEqual(outcome.transcript.language, "Hindi")
        self.assertEqual(outcome.transcript.language_code, "hi")
        self.assertTrue(outcome.transcript.is_generated)
        self.assertEqual(
            outcome.transcript.segments,
            (
                TranscriptSegment("नमस्ते", 12.5, 2.0),
                TranscriptSegment("second caption", 15.0, 3.0),
            ),
        )

    def test_specific_library_errors_map_to_distinct_outcomes(self):
        cases = (
            ("TranscriptsDisabled", "no_captions"),
            ("NoTranscriptFound", "no_captions"),
            ("RequestBlocked", "blocked"),
            ("IpBlocked", "blocked"),
            ("VideoUnavailable", "unavailable"),
            ("VideoUnplayable", "unavailable"),
        )
        for error_name, expected_status in cases:
            with self.subTest(error=error_name):
                dependencies = self.make_dependencies(
                    [],
                    error_name=error_name,
                )
                with patch(
                    "services.youtube._load_transcript_dependencies",
                    return_value=dependencies[:2],
                ):
                    outcome = _fetch_transcript_sync(VIDEO_ID, None)
                self.assertEqual(outcome.status, expected_status)

        dependencies = self.make_dependencies([], error=TimeoutError())
        with patch(
            "services.youtube._load_transcript_dependencies",
            return_value=dependencies[:2],
        ):
            self.assertEqual(
                _fetch_transcript_sync(VIDEO_ID, None).status,
                "timeout",
            )
        with patch(
            "services.youtube._load_transcript_dependencies",
            side_effect=ImportError,
        ):
            self.assertEqual(
                _fetch_transcript_sync(VIDEO_ID, None).status,
                "dependency_unavailable",
            )

    def test_summary_and_question_citations_use_actual_caption_offsets(self):
        request = VideoRequest(
            video_id=VIDEO_ID,
            status="ok",
            question=None,
            language=None,
        )
        transcript = Transcript(
            segments=(
                TranscriptSegment("Opening point", 2.8, 4),
                TranscriptSegment("Second point", 62.9, 3),
            ),
            language="Hindi",
            language_code="hi",
            is_generated=True,
        )
        prompt = build_video_prompt(request, transcript)
        self.assertIn("Hindi (hi); auto-generated", prompt.content)
        self.assertIn("English", prompt.system_hint)
        answer = finalize_video_answer(
            "Opening [V0001]\n- Next point [V0002]",
            request,
            prompt,
        )
        self.assertIn("[0:02](https://youtu.be/Abcdef_123-?t=2)", answer)
        self.assertIn("[1:02](https://youtu.be/Abcdef_123-?t=62)", answer)
        self.assertIn("\n- Next point", answer)
        rendered = render_answer(answer)
        self.assertIn("<a href=", rendered.rich)
        self.assertEqual(
            finalize_video_answer("[V9999]", request, prompt),
            "",
        )

    def test_question_prompt_retrieves_relevant_chunks_and_links_them(self):
        request = VideoRequest(
            video_id=VIDEO_ID,
            status="ok",
            question="What did they say about launch?",
            language=None,
        )
        transcript = Transcript(
            segments=tuple(
                TranscriptSegment(
                    text=(
                        "The launch plan changed."
                        if index == 4
                        else f"Unrelated discussion {index}."
                    ),
                    start=float(index * 60),
                    duration=10.0,
                )
                for index in range(8)
            ),
            language="English",
            language_code="en",
            is_generated=False,
        )
        prompt = build_video_prompt(request, transcript)

        self.assertIn("[V0005] 4:00 The launch plan changed.", prompt.content)
        self.assertNotIn("[V0001] 0:00", prompt.content)
        self.assertTrue(prompt.partial)
        answer = finalize_video_answer(
            "They changed the plan.",
            request,
            prompt,
        )
        self.assertIn(
            "[4:00](https://youtu.be/Abcdef_123-?t=240)",
            answer,
        )
        self.assertIn("not the full transcript", answer)

    def test_long_summary_is_labeled_partial_with_real_timestamp_links(self):
        request = VideoRequest(
            video_id=VIDEO_ID,
            status="ok",
            question=None,
            language=None,
        )
        transcript = Transcript(
            segments=tuple(
                TranscriptSegment(
                    text=f"Caption segment {index} " + ("detail " * 24),
                    start=float(index * 60),
                    duration=10.0,
                )
                for index in range(200)
            ),
            language="English",
            language_code="en",
            is_generated=False,
        )
        prompt = build_video_prompt(request, transcript)
        answer = finalize_video_answer(
            "A short overview.",
            request,
            prompt,
        )

        self.assertTrue(prompt.partial)
        self.assertIn("Partial coverage:", answer)
        self.assertIn(
            "[0:00](https://youtu.be/Abcdef_123-?t=0)",
            answer,
        )
        self.assertIn(
            "[1:00](https://youtu.be/Abcdef_123-?t=60)",
            answer,
        )

    def test_failure_messages_offer_pasted_caption_fallback(self):
        for status in (
            "no_captions",
            "blocked",
            "unavailable",
            "timeout",
            "upstream_error",
            "dependency_unavailable",
        ):
            with self.subTest(status=status):
                message = video_failure_message(status)
                self.assertIn("transcript or caption file", message)
                self.assertNotIn("Error:", message)


class AsyncTranscriptTests(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_returns_without_waiting_for_worker_to_finish(self):
        finished = asyncio.Event()

        def slow_worker(*_):
            import time

            time.sleep(0.08)
            finished.set()
            return TranscriptOutcome("no_captions")

        with patch(
            "services.youtube._fetch_transcript_sync",
            side_effect=slow_worker,
        ):
            outcome = await fetch_transcript(
                VIDEO_ID,
                timeout_seconds=0.01,
            )
        self.assertEqual(outcome.status, "timeout")
        await asyncio.sleep(0.12)
        self.assertTrue(finished.is_set())
