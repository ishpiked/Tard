import asyncio
import os
import signal
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import runtime.health as health
from bot import ALLOWED_UPDATES


async def _request_health(port):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(
        b"GET /healthz HTTP/1.1\r\n"
        b"Host: localhost\r\n"
        b"Connection: close\r\n"
        b"\r\n"
    )
    await writer.drain()
    response = await reader.read()
    writer.close()
    await writer.wait_closed()
    headers, body = response.split(b"\r\n\r\n", 1)
    status = int(headers.split(b"\r\n", 1)[0].split()[1])
    return status, headers, body


async def _raw_exchange(port, payload, read_response=True):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(payload)
    await writer.drain()
    data = b""
    if read_response:
        try:
            data = await asyncio.wait_for(reader.read(), timeout=1)
        except Exception:
            data = b""
    writer.close()
    try:
        await writer.wait_closed()
    except Exception:
        pass
    return data


class HealthTests(unittest.TestCase):
    def test_listener_tracks_polling_and_closes_after_shutdown(self):
        application = SimpleNamespace(
            running=False,
            updater=SimpleNamespace(running=False),
        )
        server_details = {}
        start_health_server = health.start_health_server

        async def start_on_ephemeral_port(application, host, port):
            server = await start_health_server(
                application,
                "127.0.0.1",
                0,
            )
            server_details["server"] = server
            server_details["port"] = server.sockets[0].getsockname()[1]
            return server

        def fake_run_polling(
            allowed_updates,
            close_loop,
            stop_signals,
        ):
            self.assertEqual(allowed_updates, ALLOWED_UPDATES)
            self.assertFalse(close_loop)
            self.assertEqual(
                stop_signals,
                (signal.SIGINT, signal.SIGTERM),
            )
            loop = asyncio.get_event_loop()
            status, headers, body = loop.run_until_complete(
                _request_health(server_details["port"])
            )
            self.assertEqual(status, 503)
            self.assertEqual(body, b"not ready\n")
            self.assertIn(b"Cache-Control: no-store", headers)

            application.updater.running = True
            application.running = True
            status, headers, body = loop.run_until_complete(
                _request_health(server_details["port"])
            )
            self.assertEqual(status, 200)
            self.assertEqual(body, b"ok\n")
            self.assertIn(b"Cache-Control: no-store", headers)

            application.updater.running = False
            status, _, body = loop.run_until_complete(
                _request_health(server_details["port"])
            )
            self.assertEqual(status, 503)
            self.assertEqual(body, b"not ready\n")
            application.running = False

        application.run_polling = fake_run_polling
        with patch(
            "runtime.health.start_health_server",
            side_effect=start_on_ephemeral_port,
        ):
            health.run_polling_with_health(
                application,
                0,
                ALLOWED_UPDATES,
            )

        self.assertFalse(server_details["server"].is_serving())

    def test_render_port_validation_and_reload_detection(self):
        from bot import _is_render_environment, _port_from_environment

        with patch.dict(os.environ, {"PORT": "10000"}, clear=True):
            self.assertEqual(_port_from_environment(), 10000)
            self.assertFalse(_is_render_environment())
        with patch.dict(
            os.environ,
            {"PORT": "invalid", "RENDER": "true"},
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "PORT must be an integer"):
                _port_from_environment()
            self.assertTrue(_is_render_environment())


class HealthServerSecurityTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.application = SimpleNamespace(
            running=False,
            updater=SimpleNamespace(running=False),
        )
        self.server = None

    async def asyncTearDown(self):
        if self.server is not None:
            self.server.close()
            await self.server.wait_closed()

    async def start(self, **kwargs):
        self.server = await health.start_health_server(
            self.application,
            "127.0.0.1",
            0,
            **kwargs,
        )
        return self.server.sockets[0].getsockname()[1]

    async def test_oversized_request_line_is_rejected_safely(self):
        port = await self.start(max_connections=4)
        payload = b"GET /" + (b"a" * 9000) + b" HTTP/1.1\r\nHost: x\r\n\r\n"
        response = await _raw_exchange(port, payload)
        self.assertTrue(response.startswith(b"HTTP/1.1 400 "))

        status, _, body = await _request_health(port)
        self.assertEqual((status, body), (503, b"not ready\n"))

    async def test_oversized_headers_are_rejected_safely(self):
        port = await self.start(max_connections=4)
        payload = b"GET /healthz HTTP/1.1\r\n" + (b"X-A: b\r\n" * 200) + b"\r\n"
        response = await _raw_exchange(port, payload)
        self.assertTrue(response.startswith(b"HTTP/1.1 431 "))

        status, _, body = await _request_health(port)
        self.assertEqual((status, body), (503, b"not ready\n"))

    async def test_malformed_header_line_is_rejected(self):
        port = await self.start(max_connections=4)
        payload = b"GET /healthz HTTP/1.1\r\nHost localhost\r\n\r\n"
        response = await _raw_exchange(port, payload)
        self.assertTrue(response.startswith(b"HTTP/1.1 400 "))

    async def test_slow_client_times_out_and_releases_slot(self):
        port = await self.start(max_connections=1)
        with patch.object(health, "_REQUEST_TIMEOUT_SECONDS", 0.05):
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(b"GET /healthz HTTP/1.1\r\n")
            await writer.drain()
            response = await asyncio.wait_for(reader.read(), timeout=1)
            writer.close()
            await writer.wait_closed()
        self.assertTrue(response.startswith(b"HTTP/1.1 408 "))

        status, _, body = await _request_health(port)
        self.assertEqual((status, body), (503, b"not ready\n"))
        self.assertEqual(self.server._tard_health_permit._value, 1)

    async def test_excess_connections_are_rejected_immediately(self):
        port = await self.start(max_connections=1)
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow_handler(reader, writer, application):
            started.set()
            await release.wait()

        with patch("runtime.health._handle_health_request", side_effect=slow_handler):
            blocker_reader, blocker_writer = await asyncio.open_connection("127.0.0.1", port)
            blocker_writer.write(b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n")
            await blocker_writer.drain()
            await asyncio.wait_for(started.wait(), timeout=1)

            began = asyncio.get_running_loop().time()
            rejected = await _raw_exchange(port, b"GET /healthz HTTP/1.1\r\nHost: x\r\n\r\n")
            elapsed = asyncio.get_running_loop().time() - began

            self.assertLess(elapsed, 0.5)
            self.assertEqual(rejected, b"")

            release.set()
            blocker_writer.close()
            try:
                await blocker_writer.wait_closed()
            except Exception:
                pass

        await asyncio.sleep(0)
        status, _, body = await _request_health(port)
        self.assertEqual((status, body), (503, b"not ready\n"))
        self.assertEqual(self.server._tard_health_permit._value, 1)

    async def test_disconnect_during_request_does_not_leak_slot(self):
        port = await self.start(max_connections=1)
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"GET /hea")
        await writer.drain()
        writer.close()
        await writer.wait_closed()
        await asyncio.sleep(0.05)

        status, _, body = await _request_health(port)
        self.assertEqual((status, body), (503, b"not ready\n"))
        self.assertEqual(self.server._tard_health_permit._value, 1)

    async def test_malformed_requests_do_not_leak_slots(self):
        port = await self.start(max_connections=1)
        bad_requests = [
            b"\xff\xfe\x00\r\n\r\n",
            b"BAD\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nBad Header\r\n\r\n",
            b"GET /healthz HTTP/1.1\r\nHost: x\r\n" + b"A" * 9000,
        ]
        for payload in bad_requests:
            await _raw_exchange(port, payload)

        status, _, body = await _request_health(port)
        self.assertEqual((status, body), (503, b"not ready\n"))
        self.assertEqual(self.server._tard_health_permit._value, 1)

    async def test_normal_request_still_fast_and_minimal(self):
        port = await self.start(max_connections=4)
        self.application.running = True
        self.application.updater.running = True
        started = asyncio.get_running_loop().time()
        status, headers, body = await _request_health(port)
        elapsed = asyncio.get_running_loop().time() - started
        self.assertEqual((status, body), (200, b"ok\n"))
        self.assertIn(b"Cache-Control: no-store", headers)
        self.assertIn(b"Connection: close", headers)
        self.assertLess(elapsed, 1.0)
        self.assertNotIn(b"Traceback", headers + body)

    async def test_connection_limit_configuration(self):
        with patch.dict(os.environ, {"HEALTH_MAX_CONCURRENT_CONNECTIONS": "2"}):
            port = await self.start()
        self.assertEqual(self.server._tard_health_max_connections, 2)
        self.assertEqual(self.server._tard_health_permit._value, 2)