#!/usr/bin/env python3
"""Project LUMEN — Quick Cartridge Evaluation CLI (`quick_eval.py`).

Evaluate an arbitrary state string, instructions, and options against a LUMEN
domain cartridge and print structured JSON output.

Usage:
  python quick_eval.py <cartridge_id_or_path> --state "State text..." --instructions "Instructions..." --options "A=Opt1;B=Opt2"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lumen.core.cartridge import LumenCartridge

DEFAULT_CARTRIDGES_DIR = PROJECT_ROOT / "cartridges"


def parse_options_arg(raw: str) -> dict[str, str]:
    """Parse 'A=Action A;B=Action B' into {'A': 'Action A', 'B': 'Action B'}."""
    out: dict[str, str] = {}
    parts = raw.split(";")
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            out[k.strip()] = v.strip()
        else:
            k = chr(65 + len(out))
            out[k] = p.strip()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick test query against a LUMEN cartridge")
    parser.add_argument("cartridge", help="Cartridge ID (in /cartridges/) or directory path")
    parser.add_argument("--state", default="", help="Telemetry or problem state text")
    parser.add_argument("--instructions", default="", help="Question or decision instructions")
    parser.add_argument("--options", default="A=Option 1;B=Option 2", help="Options in format 'A=Text;B=Text'")
    parser.add_argument("--raw-json", default=None, help="Optional raw JSON state payload")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Inference device")

    args = parser.parse_args()

    c_path = Path(args.cartridge)
    if not c_path.exists() or not c_path.is_dir():
        c_path = DEFAULT_CARTRIDGES_DIR / args.cartridge

    if not c_path.exists():
        print(f"Error: Cartridge not found at {c_path}", file=sys.stderr)
        sys.exit(1)

    cart = LumenCartridge.load(c_path, device=args.device)
    raw_state = json.loads(args.raw_json) if args.raw_json else None
    options = parse_options_arg(args.options)

    res = cart.evaluate(
        raw_state=raw_state,
        state_str=args.state,
        instructions=args.instructions,
        options=options,
    )

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
