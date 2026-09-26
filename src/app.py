"""Entry point for the local review application.

    python src/app.py --data data_hydro
"""

from __future__ import annotations

import argparse
from pathlib import Path

from webapp.server import serve
from webapp.state import STATE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data_hydro", help="dataset directory")
    ap.add_argument("--knowledge", default="knowledge_hydro", help="memory directory")
    ap.add_argument("--reviewer", default="analyst", help="name recorded against decisions")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    STATE.data_dir = Path(args.data)
    STATE.knowledge_dir = Path(args.knowledge)
    STATE.reviewer = args.reviewer
    serve(args.host, args.port)


if __name__ == "__main__":
    main()
