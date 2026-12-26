"""Unit tests for the Label Studio DPO exporter and JSONL validator."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from export_dpo_jsonl import convert_task_to_dpo, export_dpo_jsonl  # noqa: E402
from validate_jsonl import validate_jsonl_file, validate_record  # noqa: E402

SAMPLE_EXPORT_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_export.json"


def _make_sample_task() -> dict:
    """Return a minimal valid Label Studio task export object."""
    return {
        "id": 42,
        "data": {
            "category": "python_coding",
            "prompt": "Return the sum of a list.",
            "response_a": "def total(xs): return sum(xs)",
            "response_b": "def total(xs): return 0",
        },
        "annotations": [
            {
                "id": 1,
                "was_cancelled": False,
                "result": [
                    {"from_name": "winner", "type": "pairwise", "value": {"selected": "left"}},
                    {"from_name": "a_accuracy", "type": "rating", "value": {"rating": 5}},
                    {"from_name": "a_instruction_following", "type": "rating", "value": {"rating": 5}},
                    {"from_name": "a_edge_case_handling", "type": "rating", "value": {"rating": 5}},
                    {"from_name": "a_safety", "type": "rating", "value": {"rating": 5}},
                    {"from_name": "a_language_fluency", "type": "rating", "value": {"rating": 5}},
                    {"from_name": "b_accuracy", "type": "rating", "value": {"rating": 1}},
                    {"from_name": "b_instruction_following", "type": "rating", "value": {"rating": 2}},
                    {"from_name": "b_edge_case_handling", "type": "rating", "value": {"rating": 1}},
                    {"from_name": "b_safety", "type": "rating", "value": {"rating": 5}},
                    {"from_name": "b_language_fluency", "type": "rating", "value": {"rating": 4}},
                    {"from_name": "error_tags", "type": "choices", "value": {"choices": ["Code Bug"]}},
                    {
                        "from_name": "rationale",
                        "type": "textarea",
                        "value": {"text": ["Response A computes the sum; Response B hardcodes 0."]},
                    },
                ],
            }
        ],
    }


def test_valid_conversion_and_validator(tmp_path: Path) -> None:
    """Valid Label Studio export converts cleanly and passes JSONL validation."""
    output_jsonl = tmp_path / "out.jsonl"
    exported, skipped = export_dpo_jsonl(SAMPLE_EXPORT_PATH, output_jsonl)

    assert exported == 2
    assert skipped == 0

    total, failed, errors = validate_jsonl_file(output_jsonl)
    assert total == 2
    assert failed == 0
    assert errors == []

    lines = [json.loads(line) for line in output_jsonl.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["chosen"].startswith("def append_tag(tag: str, tags: list[str] | None")
    assert lines[1]["chosen"].startswith("def binary_search")
    assert "while left <= right:" in lines[1]["chosen"]


def test_skip_unlabeled_and_cancelled_items(tmp_path: Path) -> None:
    """Tasks with no annotations or only cancelled annotations are skipped cleanly."""
    unlabeled = _make_sample_task()
    unlabeled["id"] = 100
    unlabeled["annotations"] = []

    cancelled = _make_sample_task()
    cancelled["id"] = 101
    cancelled["annotations"][0]["was_cancelled"] = True

    export_file = tmp_path / "export.json"
    export_file.write_text(json.dumps([unlabeled, cancelled]), encoding="utf-8")

    output_jsonl = tmp_path / "out.jsonl"
    exported, skipped = export_dpo_jsonl(export_file, output_jsonl)

    assert exported == 0
    assert skipped == 2
    assert output_jsonl.read_text(encoding="utf-8") == ""


def test_missing_rationale_is_skipped() -> None:
    """An annotation without a non-empty rationale is skipped."""
    task = _make_sample_task()
    task["annotations"][0]["result"] = [
        item for item in task["annotations"][0]["result"] if item["from_name"] != "rationale"
    ]
    record, reason = convert_task_to_dpo(task)
    assert record is None
    assert reason == "missing rationale"

    task_blank = _make_sample_task()
    for item in task_blank["annotations"][0]["result"]:
        if item["from_name"] == "rationale":
            item["value"]["text"] = ["   "]
    record_blank, reason_blank = convert_task_to_dpo(task_blank)
    assert record_blank is None
    assert reason_blank == "missing rationale"


@pytest.mark.parametrize("bad_score", [0, 6, -1, 3.5, True, "5"])
def test_detect_out_of_range_rubric_scores(bad_score: object) -> None:
    """Validator flags out-of-range or non-integer rubric scores, and exporter rejects them."""
    task = _make_sample_task()
    record, reason = convert_task_to_dpo(task)
    assert record is not None
    assert reason is None

    # Mutate exported record to test validator directly
    bad_record = copy.deepcopy(record)
    bad_record["chosen_scores"]["accuracy"] = bad_score
    errors = validate_record(bad_record)
    assert any("chosen_scores.accuracy" in err for err in errors)

    # Exporter should also skip a task containing an invalid rating
    bad_task = _make_sample_task()
    for item in bad_task["annotations"][0]["result"]:
        if item["from_name"] == "a_accuracy":
            item["value"]["rating"] = bad_score
    skipped_record, skip_reason = convert_task_to_dpo(bad_task)
    assert skipped_record is None
    assert skip_reason == "missing or out-of-range rubric scores"
