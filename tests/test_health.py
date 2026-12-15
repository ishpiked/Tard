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
