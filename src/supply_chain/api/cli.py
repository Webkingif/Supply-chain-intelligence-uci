"""Start the API: ``python -m supply_chain.api.cli``, then open http://127.0.0.1:8000/docs."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from supply_chain.api.app import create_app
from supply_chain.core.exceptions import SupplyChainError
from supply_chain.service import DEFAULT_DEMAND, load_planner


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve forecasts and plans over HTTP.")
    parser.add_argument("path", type=Path, nargs="?", default=DEFAULT_DEMAND)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    try:
        planner = load_planner(args.path)
    except SupplyChainError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    # 127.0.0.1 means only this computer can reach it. It has no login, so keep it that way.
    uvicorn.run(create_app(planner), host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
