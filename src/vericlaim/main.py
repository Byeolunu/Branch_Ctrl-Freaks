"""Command-line entry point for the VeriClaim claim workflow."""
from __future__ import annotations

import argparse
import json

from .core.orchestrator import Orchestrator


def main() -> None:
    parser = argparse.ArgumentParser(description="VeriClaim multimodal claim pipeline")
    parser.add_argument("--claim", required=True, help="Claim JSON file (one claim or a list)")
    parser.add_argument("--contract", help="Contract markdown (defaults to the synthetic auto policy)")
    parser.add_argument("--question", help="Coverage question for the contract reasoner")
    parser.add_argument("--out", default="outputs/demo", help="Workflow output directory")
    parser.add_argument("--image-results", help="Image agent JSON file or result directory")
    parser.add_argument("--audio-results", help="Voice agent JSON file or result directory")
    parser.add_argument("--no-llm", action="store_true", help="Disable local LLM contract reasoning")
    args = parser.parse_args()
    result = Orchestrator().run(
        args.claim, args.contract, args.question, args.out,
        image_results=args.image_results,
        audio_results=args.audio_results,
        use_llm=not args.no_llm,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
