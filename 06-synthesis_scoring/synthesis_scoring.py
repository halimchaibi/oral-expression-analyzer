#!/usr/bin/env python3
"""
Block 6 — Synthesis & scoring (Azure OpenAI).
PoC stub: validates env, writes a placeholder artifact; extend with real LLM calls.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main() -> None:
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/data/out")
    required = (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_DEPLOYMENT",
    )
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        print(
            f"Block 6: optional env missing {missing} — continuing with stub output",
            file=sys.stderr,
        )

    out_dir = data_dir / "06-synthesis_scoring"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "synthesis_placeholder.json"
    payload = {
        "status": "stub",
        "note": "Replace with Azure OpenAI synthesis using openai package + AZURE_OPENAI_* env.",
        "endpoint_set": bool(os.environ.get("AZURE_OPENAI_ENDPOINT")),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
