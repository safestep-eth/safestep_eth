"""Command-line interface for DeScam."""

from __future__ import annotations

import argparse
import json
import sys

import uvicorn

from descam.config import DetectorConfig
from descam.detector import ScamDetector
from descam.exceptions import DeScamError
from descam.models import Channel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="descam",
        description="LLM-powered scam detector CLI and HTTP API server.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check_cmd = sub.add_parser("check", help="Analyze a message from the terminal.")
    check_cmd.add_argument("text", help="Message text to analyze.")
    check_cmd.add_argument(
        "--channel",
        default="other",
        choices=[c.value for c in Channel],
        help="Message channel.",
    )
    check_cmd.add_argument("--context", default=None, help="Optional context string.")
    check_cmd.add_argument("--model", default=None, help="Override NIM/OpenAI model ID.")

    serve_cmd = sub.add_parser("serve", help="Run the FastAPI HTTP server.")
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host.")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind port.")
    serve_cmd.add_argument("--reload", action="store_true", help="Enable auto-reload.")

    args = parser.parse_args(argv)

    if args.command == "serve":
        uvicorn.run(
            "descam.api:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
        )
        return 0

    if args.command == "check":
        cfg = DetectorConfig()
        detector = ScamDetector(config=cfg, model=args.model)
        try:
            result = detector.analyze_sync(
                args.text, channel=args.channel, context=args.context
            )
        except DeScamError as exc:
            print(json.dumps({"code": exc.code, "error": str(exc)}, indent=2), file=sys.stderr)
            return 1
        print(result.model_dump_json(indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
