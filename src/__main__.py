"""Main entry point for Call Me Maybe constrained function calling."""

import argparse
import json
import os
import sys
import traceback
from typing import Any, Dict, List

from pydantic import ValidationError

from src.decoder import ConstrainedDecoder


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Call Me Maybe - Constrained Function Calling"
    )
    parser.add_argument(
        "--functions_definition",
        type=str,
        default="data/input/functions_definition.json",
        help="Path to functions definition JSON file",
    )
    parser.add_argument(
        "--input",
        type=str,
        default="data/input/function_calling_tests.json",
        help="Path to input test prompts JSON file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/output/function_calls.json",
        help="Path to output JSON file",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print full traceback on error",
    )
    return parser.parse_args()


def load_test_prompts(input_path: str) -> List[Dict[str, Any]]:
    """Load and validate input test prompts JSON file."""
    with open(input_path, "r", encoding="utf-8") as f:
        data: Any = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Input file must contain a JSON array of prompts.")

    valid_items: List[Dict[str, Any]] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict) or "prompt" not in item:
            raise ValueError(
                f"Invalid prompt entry at index {idx}: missing 'prompt' key."
            )
        if not isinstance(item["prompt"], str):
            raise ValueError(
                f"Invalid prompt at index {idx}: 'prompt' must be a string."
            )
        valid_items.append(item)

    return valid_items


def main() -> None:
    """Run constrained decoding pipeline over input test prompts."""
    args = parse_args()

    try:
        test_prompts = load_test_prompts(args.input)
        decoder = ConstrainedDecoder(args.functions_definition)

        results: List[Dict[str, Any]] = []
        for item in test_prompts:
            prompt = item["prompt"]
            prediction = decoder.predict(prompt)
            results.append(prediction.model_dump())

        output_dir = os.path.dirname(args.output)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        print(f"Success: {len(results)} calls saved to '{args.output}'.")

    except (
        FileNotFoundError,
        json.JSONDecodeError,
        KeyError,
        OSError,
        ValidationError,
        ValueError,
        TypeError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        sys.exit(1)
    except Exception as exc:
        print(f"Unexpected error: {exc}", file=sys.stderr)
        if args.debug:
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

