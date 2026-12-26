import asyncio
import logging
import os
import signal

logger = logging.getLogger(__name__)

_REQUEST_TIMEOUT_SECONDS = 2
_MAX_HEADER_BYTES = 8192
_MAX_REQUEST_LINE_BYTES = 8192
_MAX_HEADER_LINES = 32
_DEFAULT_MAX_CONCURRENT_CONNECTIONS = 32


def _max_concurrent_connections():
    value = os.environ.get("HEALTH_MAX_CONCURRENT_CONNECTIONS")
    if value is None:
        return _DEFAULT_MAX_CONCURRENT_CONNECTIONS
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(
            "HEALTH_MAX_CONCURRENT_CONNECTIONS must be an integer."
        ) from error
    if parsed < 1:
        raise ValueError(
            "HEALTH_MAX_CONCURRENT_CONNECTIONS must be at least 1."
        )
    return parsed


def _try_acquire(permit):
    if permit.locked():
        return False
    # No await between the check and decrement, so this is atomic on the
    # event loop and rejects excess connections immediately.
    permit._value -= 1
    return True


async def _close_writer(writer):
    try:
        writer.close()
    except Exception:
        return
    try:
        await writer.wait_closed()
    except Exception:
        return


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
        if not request_line:
            return
        if len(request_line) > _MAX_REQUEST_LINE_BYTES or not request_line.endswith(b"\n"):
            status, reason, body = 400, "Bad Request", b""
        else:
            parts = request_line.decode("ascii", errors="strict").strip().split()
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
                if b":" not in line:
                    raise ValueError("Malformed HTTP header line.")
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
    except (asyncio.TimeoutError, TimeoutError):
        status, reason, body = 408, "Request Timeout", b""
    except (asyncio.LimitOverrunError, asyncio.IncompleteReadError, UnicodeDecodeError, ValueError):
        status, reason, body = 400, "Bad Request", b""
    except (ConnectionError, EOFError):
        return

    response = (
        f"HTTP/1.1 {status} {reason}\r\n"
        "Cache-Control: no-store\r\n"
        "Content-Type: text/plain; charset=utf-8\r\n"
        "Connection: close\r\n"
        f"Content-Length: {len(body)}\r\n"
        "\r\n"
    ).encode("ascii") + body
    try:
        writer.write(response)
        await asyncio.wait_for(writer.drain(), timeout=_REQUEST_TIMEOUT_SECONDS)
    except Exception:
        return
    finally:
        # The outer handler closes the writer.
        pass


def _is_ready(application):
    updater = getattr(application, "updater", None)
    # PTB marks the application running only after initialization and start.
    return bool(
        getattr(application, "running", False)
        and updater is not None
        and getattr(updater, "running", False)
    )


async def start_health_server(application, host, port, *, max_connections=None):
    if max_connections is None:
        max_connections = _max_concurrent_connections()
    if not isinstance(max_connections, int) or max_connections < 1:
        raise ValueError("max_connections must be at least 1.")
    permit = asyncio.Semaphore(max_connections)

    async def handle(reader, writer):
        if not _try_acquire(permit):
            await _close_writer(writer)
            return
        try:
            await _handle_health_request(reader, writer, application)
        except asyncio.CancelledError:
            raise
        except Exception:
            # Keep the health listener alive and never leak internal details.
            logger.warning("Health request handling failed.")
        finally:
            try:
                await _close_writer(writer)
            finally:
                permit.release()

    server = await asyncio.start_server(
        handle,
        host=host,
        port=port,
        limit=max(_MAX_REQUEST_LINE_BYTES, _MAX_HEADER_BYTES),
    )
    bound_port = server.sockets[0].getsockname()[1]
    server._tard_health_permit = permit
    server._tard_health_max_connections = max_connections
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