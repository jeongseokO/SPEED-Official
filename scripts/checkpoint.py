"""Resolve a released checkpoint at the revision used by the paper recipes."""

import argparse
import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / "configs" / "checkpoints.json"


def main():
    checkpoints = json.loads(MANIFEST.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", choices=checkpoints)
    parser.add_argument("--tokenizer-only", action="store_true", help="Download only the configuration and tokenizer")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    entry = checkpoints[args.preset]
    patterns = ["config.json", "tokenizer*", "special_tokens_map.json", "*.jinja"] if args.tokenizer_only else None
    print(snapshot_download(entry["repo"], revision=entry["revision"], allow_patterns=patterns))


if __name__ == "__main__":
    main()
