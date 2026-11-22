"""SwingSim server: one port serves the static ground-control station (HTTP GET) and the live
link (WebSocket at ``/ws``). Built on ``websockets`` (asyncio): no other web framework.

Messages (JSON; full schema in docs/telemetry_schema.md):
  server -> client  ``hello`` once on connect, ``telemetry`` at 50 Hz, ``reply`` per command
  client -> server  ``{"cmd": ..., "id": ...}`` (see ``SimSession.cmd_*``)
"""

from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
from http import HTTPStatus
from pathlib import Path

from websockets.asyncio.server import broadcast, serve
from websockets.datastructures import Headers
from websockets.http11 import Response

from .session import CommandError, SimSession

STATIC = Path(__file__).resolve().parent / "static"
log = logging.getLogger("swingsim")

CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
                 ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png",
                 ".ico": "image/x-icon", ".txt": "text/plain; charset=utf-8",
                 ".md": "text/plain; charset=utf-8"}


def _response(status: HTTPStatus, body: bytes, ctype: str) -> Response:
    headers = Headers([("Content-Type", ctype), ("Content-Length", str(len(body))),
                       ("Cache-Control", "no-cache"), ("Connection", "close")])
    return Response(status.value, status.phrase, headers, body)


def static_response(path: str) -> Response:
    """GET handler for the front-end files (no directory listing, no path traversal)."""
    rel = path.split("?", 1)[0].split("#", 1)[0].lstrip("/") or "index.html"
    target = (STATIC / rel).resolve()
    if not target.is_relative_to(STATIC) or not target.is_file():
        return _response(HTTPStatus.NOT_FOUND, b"not found\n", "text/plain; charset=utf-8")
    ctype = CONTENT_TYPES.get(target.suffix) or mimetypes.guess_type(target.name)[0] \
        or "application/octet-stream"
    return _response(HTTPStatus.OK, target.read_bytes(), ctype)


class SwingSimServer:
    def __init__(self, session: SimSession, host: str = "127.0.0.1", port: int = 8765):
        self.session, self.host, self.port = session, host, port
        self.clients: set = set()
        self._server = None

    async def _process_request(self, connection, request):
        if request.path.split("?", 1)[0] == "/ws":
            return None  # proceed with the WebSocket handshake
        return static_response(request.path)

    async def _handler(self, ws):
        self.clients.add(ws)
        try:
            await ws.send(json.dumps(self.session.hello()))
            async for raw in ws:
                await ws.send(json.dumps(await self._reply(raw)))
        finally:
            self.clients.discard(ws)

    async def _reply(self, raw) -> dict:
        try:
            msg = json.loads(raw)
            if not isinstance(msg, dict):
                raise CommandError("a command is a JSON object")
        except (json.JSONDecodeError, CommandError) as e:
            return {"type": "reply", "id": None, "ok": False, "error": f"bad message: {e}"}
        reply = {"type": "reply", "id": msg.get("id"), "cmd": msg.get("cmd")}
        try:
            # commands touch the simulator lock (and recording writes files): off the event loop
            result = await asyncio.to_thread(self.session.handle, msg)
            reply.update(ok=True, result=result)
        except CommandError as e:
            reply.update(ok=False, error=str(e))
        except Exception as e:  # never kill the link on a bug; report it
            log.exception("command failed")
            reply.update(ok=False, error=f"{type(e).__name__}: {e}")
        return reply

    async def run(self, ready: asyncio.Event | None = None) -> None:
        loop = asyncio.get_running_loop()
        # telemetry is built by the session's runner thread at 50 Hz and broadcast from here
        self.session.publish = lambda text: loop.call_soon_threadsafe(
            broadcast, self.clients, text)
        self.session.has_clients = lambda: bool(self.clients)
        self.session.start()
        try:
            async with serve(self._handler, self.host, self.port,
                             process_request=self._process_request, max_size=2**20) as server:
                self._server = server
                self.port = server.sockets[0].getsockname()[1]
                if ready is not None:
                    ready.set()
                await server.serve_forever()
        finally:
            self.session.publish = None
            self.session.stop()
