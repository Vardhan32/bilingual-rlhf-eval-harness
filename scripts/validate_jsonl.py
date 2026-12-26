"""Validate DPO/RLHF JSONL files for schema completeness and rubric bounds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "category",
    "prompt",
    "chosen",
    "rejected",
    "chosen_scores",
    "rejected_scores",
    "error_tags",
    "rationale",
)

RUBRIC_CRITERIA: tuple[str, ...] = (
    "accuracy",
    "instruction_following",
    "edge_case_handling",
    "safety",
    "language_fluency",
)


def _is_non_empty(value: Any) -> bool:
    """Check that a required field value is present and non-empty."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def _validate_scores(scores: Any, field_name: str) -> list[str]:
    """Validate that scores is a dict with all 5 rubric criteria as ints in [1, 5]."""
    errors: list[str] = []
    if not isinstance(scores, dict):
        return [f"'{field_name}' must be an object"]

    for criterion in RUBRIC_CRITERIA:
        if criterion not in scores:
            errors.append(f"'{field_name}.{criterion}' is missing")
            continue
        val = scores[criterion]
        if not (isinstance(val, int) and not isinstance(val, bool) and 1 <= val <= 5):
            errors.append(
                f"'{field_name}.{criterion}' must be an integer in [1, 5], got {val!r}"
            )
    return errors


def validate_record(record: Any) -> list[str]:
    """Validate a single parsed JSONL record and return a list of error messages."""
    if not isinstance(record, dict):
        return ["Record must be a JSON object"]

    errors: list[str] = []
    for field in REQUIRED_FIELDS:
        if field not in record or not _is_non_empty(record[field]):
            errors.append(f"Missing or empty required field '{field}'")

    if "chosen" in record and "rejected" in record:
        if record["chosen"] == record["rejected"]:
            errors.append("'chosen' and 'rejected' must not be identical")

    if "chosen_scores" in record:
        errors.extend(_validate_scores(record["chosen_scores"], "chosen_scores"))
    if "rejected_scores" in record:
        errors.extend(_validate_scores(record["rejected_scores"], "rejected_scores"))

    if "error_tags" in record:
        tags = record["error_tags"]
        if not isinstance(tags, list) or not all(
            isinstance(t, str) and t.strip() for t in tags
        ):
            errors.append("'error_tags' must be a non-empty list of non-empty strings")

    return errors


def validate_jsonl_file(path: Path) -> tuple[int, int, list[str]]:
    """Validate all lines in a JSONL file.

    Returns (total_lines, failed_lines, error_messages).
    """
    if not path.is_file():
        return 0, 1, [f"File not found: {path}"]

    total = 0
    failed = 0
    all_errors: list[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            total += 1
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                failed += 1
                all_errors.append(f"Line {line_no}: Invalid JSON ({exc.msg})")
                continue

            record_errors = validate_record(record)
            if record_errors:
                failed += 1
                for err in record_errors:
                    all_errors.append(f"Line {line_no}: {err}")

    if total == 0:
        failed = 1
        all_errors.append(f"No JSONL records found in {path}")

    return total, failed, all_errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate a DPO/RLHF JSONL file."
    )
    parser.add_argument(
        "positional_input",
        nargs="?",
        type=Path,
        help="Optional path to JSONL file to validate",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("data/dpo_export.jsonl"),
        help="Path to JSONL file to validate (default: data/dpo_export.jsonl)",
    )
    args = parser.parse_args()
    target_path = args.positional_input or args.input

    total, failed, errors = validate_jsonl_file(target_path)
    passed = max(0, total - failed)

    print("=== JSONL Validation Report ===")
    print(f"File:   {target_path}")
    print(f"Total:  {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")

    if errors:
        print("\nErrors:")
        for err in errors:
            print(f"  - {err}")
        print("\nStatus: FAIL")
        return 1

    print("\nStatus: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
