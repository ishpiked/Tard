import asyncio
import logging
import signal

logger = logging.getLogger(__name__)

_REQUEST_TIMEOUT_SECONDS = 2
_MAX_HEADER_BYTES = 8192
_MAX_HEADER_LINES = 32


async def _handle_health_request(reader, writer, application):
    status = 400
    reason = "Bad Request"
    body = b"bad request\n"
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _REQUEST_TIMEOUT_SECONDS

    try:
        request_line = await asyncio.wait_for(
            reader.readline(),
            timeout=max(0, deadline - loop.time()),
        )
        parts = request_line.decode("ascii").strip().split()
        if len(parts) != 3 or parts[2] not in {"HTTP/1.0", "HTTP/1.1"}:
            raise ValueError("Malformed HTTP request line.")

        header_bytes = 0
        headers_complete = False
        for _ in range(_MAX_HEADER_LINES):
            line = await asyncio.wait_for(
                reader.readline(),
                timeout=max(0, deadline - loop.time()),
            )
            header_bytes += len(line)
            if header_bytes > _MAX_HEADER_BYTES:
                status, reason, body = 431, "Request Header Fields Too Large", b""
                break
            if line in {b"\r\n", b"\n"}:
                headers_complete = True
                break
            if not line:
                break
        else:
            status, reason, body = 431, "Request Header Fields Too Large", b""

        if status == 400 and headers_complete:
            method, target, _ = parts
            if method != "GET":
                status, reason, body = 405, "Method Not Allowed", b""
            elif target.split("?", 1)[0] != "/healthz":
                status, reason, body = 404, "Not Found", b""
            elif _is_ready(application):
                status, reason, body = 200, "OK", b"ok\n"
            else:
                status, reason, body = 503, "Service Unavailable", b"not ready\n"
    except asyncio.TimeoutError:
        status, reason, body = 408, "Request Timeout", b""
    except (UnicodeDecodeError, ValueError):
        status, reason, body = 400, "Bad Request", b""

    response = (
        f"HTTP/1.1 {status} {reason}\r\n"
        "Cache-Control: no-store\r\n"
        "Content-Type: text/plain; charset=utf-8\r\n"
        "Connection: close\r\n"
        f"Content-Length: {len(body)}\r\n"
        "\r\n"
    ).encode("ascii") + body
    writer.write(response)
    try:
        await asyncio.wait_for(writer.drain(), timeout=_REQUEST_TIMEOUT_SECONDS)
    except (ConnectionError, asyncio.TimeoutError):
        pass
    finally:
        writer.close()
        try:
            await asyncio.wait_for(
                writer.wait_closed(),
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
        except (ConnectionError, asyncio.TimeoutError):
            pass


def _is_ready(application):
    updater = getattr(application, "updater", None)
    # PTB marks the application running only after initialization and start.
    return bool(
        getattr(application, "running", False)
        and updater is not None
        and getattr(updater, "running", False)
    )


async def start_health_server(application, host, port):
    async def handle(reader, writer):
        await _handle_health_request(reader, writer, application)

    server = await asyncio.start_server(
        handle,
        host=host,
        port=port,
        limit=_MAX_HEADER_BYTES,
    )
    bound_port = server.sockets[0].getsockname()[1]
    logger.info("Health listener started (host=%s, port=%s).", host, bound_port)
    return server


async def stop_health_server(server):
    server.close()
    await server.wait_closed()


def run_polling_with_health(application, port, allowed_updates):
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    server = None
    try:
        server = loop.run_until_complete(
            start_health_server(application, "0.0.0.0", port)
        )
        application.run_polling(
            allowed_updates=allowed_updates,
            close_loop=False,
            stop_signals=(signal.SIGINT, signal.SIGTERM),
        )
    finally:
        try:
            if server is not None:
                loop.run_until_complete(stop_health_server(server))
        finally:
            loop.close()
            asyncio.set_event_loop(None)
