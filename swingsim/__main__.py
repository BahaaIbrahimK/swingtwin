"""Run SwingSim:  .venv/Scripts/python -m swingsim   then open http://localhost:8765"""

from __future__ import annotations

import argparse
import asyncio
import logging
import webbrowser
from pathlib import Path

from .server import SwingSimServer
from .session import SPEEDS, SimSession

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m swingsim", description=__doc__)
    ap.add_argument("--host", default="127.0.0.1",
                    help="interface to serve on (0.0.0.0 to reach it from other lab PCs)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--config", default=str(REPO / "configs" / "cf21bl_swingtwin.yaml"))
    ap.add_argument("--data-dir", default=str(REPO / "data" / "sim" / "swingsim"),
                    help="where recorded sessions are stored")
    ap.add_argument("--speed", type=float, default=1.0, choices=SPEEDS)
    ap.add_argument("--noise", default="none", help="initial noise preset")
    ap.add_argument("--volume", type=float, nargs=3, default=(4.0, 4.0, 2.5),
                    metavar=("X", "Y", "Z"), help="flight volume (m): x, y extent and height")
    ap.add_argument("--open", action="store_true", help="open the browser")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    # websockets logs every plain HTTP (static file) response as "connection rejected (200 OK)"
    logging.getLogger("websockets.server").setLevel(logging.WARNING)

    session = SimSession(args.config, args.data_dir, args.speed, args.noise, args.volume)
    try:
        from .twin import attach as attach_twin  # part C: identification worker

        attach_twin(session)
    except ImportError:
        pass
    server = SwingSimServer(session, args.host, args.port)
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"SwingSim running: {url}   (Ctrl-C to quit)", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        asyncio.run(server.run())
    except KeyboardInterrupt:
        print("SwingSim stopped.")
    finally:
        if hasattr(session, "twin"):
            session.twin.close()  # the identification worker process


if __name__ == "__main__":
    main()
