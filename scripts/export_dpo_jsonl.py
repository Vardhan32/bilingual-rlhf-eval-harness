"""Convert Label Studio pairwise evaluation exports into DPO-ready JSONL."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RUBRIC_CRITERIA: tuple[str, ...] = (
    "accuracy",
    "instruction_following",
    "edge_case_handling",
    "safety",
    "language_fluency",
)


def _is_valid_score(value: Any) -> bool:
    """Return True if value is an integer (not bool) within [1, 5]."""
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 5


def _extract_scores(result_map: dict[str, dict[str, Any]], prefix: str) -> dict[str, int] | None:
    """Extract all 5 rubric scores for a candidate ('a' or 'b'), or return None if incomplete."""
    scores: dict[str, int] = {}
    for criterion in RUBRIC_CRITERIA:
        item = result_map.get(f"{prefix}_{criterion}")
        if not item:
            return None
        rating = item.get("value", {}).get("rating")
        if not _is_valid_score(rating):
            return None
        scores[criterion] = rating
    return scores


def _latest_active_annotation(task: dict[str, Any]) -> dict[str, Any] | None:
    """Return the most recent non-cancelled annotation for a Label Studio task."""
    annotations = task.get("annotations") or []
    active = [ann for ann in annotations if isinstance(ann, dict) and not ann.get("was_cancelled", False)]
    return active[-1] if active else None


def convert_task_to_dpo(task: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Convert a single Label Studio task into a DPO record or return (None, skip_reason)."""
    task_id = task.get("id")
    data = task.get("data") or {}
    category = str(data.get("category", "")).strip()
    prompt = str(data.get("prompt", "")).strip()
    response_a = str(data.get("response_a", "")).strip()
    response_b = str(data.get("response_b", "")).strip()

    if not all([task_id is not None, category, prompt, response_a, response_b]):
        return None, "missing required task data fields"
    if response_a == response_b:
        return None, "response_a and response_b are identical"

    annotation = _latest_active_annotation(task)
    if not annotation:
        return None, "no active annotation"

    result_map = {
        item["from_name"]: item
        for item in (annotation.get("result") or [])
        if isinstance(item, dict) and "from_name" in item
    }

    winner_selected = (
        result_map.get("winner", {}).get("value", {}).get("selected", "")
    )
    if winner_selected in ("left", "response_a"):
        chosen, rejected = response_a, response_b
        chosen_prefix, rejected_prefix = "a", "b"
    elif winner_selected in ("right", "response_b"):
        chosen, rejected = response_b, response_a
        chosen_prefix, rejected_prefix = "b", "a"
    else:
        return None, "missing or invalid pairwise winner"

    chosen_scores = _extract_scores(result_map, chosen_prefix)
    rejected_scores = _extract_scores(result_map, rejected_prefix)
    if chosen_scores is None or rejected_scores is None:
        return None, "missing or out-of-range rubric scores"

    error_tags = result_map.get("error_tags", {}).get("value", {}).get("choices") or []
    error_tags = [str(tag).strip() for tag in error_tags if str(tag).strip()]
    if not error_tags:
        return None, "missing error_tags"

    rationale_list = result_map.get("rationale", {}).get("value", {}).get("text") or []
    rationale = " ".join(str(part).strip() for part in rationale_list if str(part).strip()).strip()
    if not rationale:
        return None, "missing rationale"

    record = {
        "id": task_id,
        "category": category,
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_scores": chosen_scores,
        "rejected_scores": rejected_scores,
        "error_tags": error_tags,
        "rationale": rationale,
    }
    return record, None


def export_dpo_jsonl(input_path: Path, output_path: Path) -> tuple[int, int]:
    """Read a Label Studio JSON export and write valid DPO records to JSONL.

    Returns (exported_count, skipped_count).
    """
    with input_path.open("r", encoding="utf-8") as f:
        tasks = json.load(f)

    if not isinstance(tasks, list):
        raise ValueError(f"Expected a JSON list of tasks in {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    exported_count = 0
    skipped_count = 0

    with output_path.open("w", encoding="utf-8") as out_f:
        for idx, task in enumerate(tasks, start=1):
            if not isinstance(task, dict):
                skipped_count += 1
                logger.warning("Skipping item #%d: expected JSON object", idx)
                continue

            record, reason = convert_task_to_dpo(task)
            if record is None:
                skipped_count += 1
                logger.info("Skipping task id=%s: %s", task.get("id", idx), reason)
                continue

            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported_count += 1

    logger.info(
        "Export complete: %d total tasks | %d exported | %d skipped -> %s",
        len(tasks),
        exported_count,
        skipped_count,
        output_path,
    )
    return exported_count, skipped_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert Label Studio JSON export into DPO/RLHF-ready JSONL."
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("data/sample_export.json"),
        help="Path to Label Studio JSON export (default: data/sample_export.json)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/dpo_export.jsonl"),
        help="Path to output JSONL file (default: data/dpo_export.jsonl)",
    )
    args = parser.parse_args()
    export_dpo_jsonl(args.input, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
