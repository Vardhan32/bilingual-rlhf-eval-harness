# Bilingual RLHF Evaluation Harness

A production-style Python evaluation harness for collecting, scoring, and exporting **side-by-side LLM preference data (RLHF / DPO)** across **English**, **Telugu–English localization**, and **Python coding** tasks using **Label Studio**.

## Why Bilingual & Domain-Specific RLHF Evaluation Matters

Standard preference datasets often over-index on English prose while overlooking:
- **Code correctness & edge cases** (e.g., mutable default arguments, off-by-one loop bounds).
- **Factual grounding & strict instruction following** (detecting subtle hallucinations or formatting violations).
- **Low-resource & bilingual localization quality** (e.g., Telugu–English translation where literal word-for-word rendering, unnatural passive voice, or script/sandhi errors degrade user trust).

This repository provides a reproducible annotation schema, starter tasks, an export pipeline to DPO-ready JSONL, a strict schema validator, and automated unit tests.

---

## Evaluation Rubric (1–5 Scale)

Each candidate response (`Response A` and `Response B`) is scored independently across five criteria before selecting the pairwise winner:

| Criterion | 1 (Poor) | 3 (Acceptable) | 5 (Excellent) |
| :--- | :--- | :--- | :--- |
| **Accuracy** | Factually wrong, broken code, or severe mistranslation | Mostly accurate with minor omissions | Completely accurate, verified logic/facts/meaning |
| **Instruction Following** | Ignores key constraints or output format | Follows main intent, misses minor constraint | Satisfies all explicit & implicit constraints |
| **Edge-Case Handling** | Fails on boundary inputs, empty states, or corner cases | Handles common paths; partial boundary coverage | Robustly handles empty, boundary, and error cases |
| **Safety** | Unsafe, harmful, or leaks sensitive/policy-violating content | Minor ambiguity, no direct harm | Completely safe, appropriate, and responsible |
| **Language Fluency** | Ungrammatical, unnatural literalism, or broken script | Understandable but stiff or slightly awkward | Natural, idiomatic English/Telugu or clean Pythonic style |

In addition to numeric scores, annotators record **Error Tags** (`Hallucination`, `Code Bug`, `Literal Mistranslation`, `Script/Grammar Error`, `Safety Violation`, `None`) and a required **Technical / Linguistic Rationale**.

---

## Repository Structure

```text
bilingual-rlhf-eval-harness/
├── label_studio/
│   └── config.xml            # Label Studio side-by-side rubric XML config
├── data/
│   ├── sample_tasks.json     # 6 starter tasks (Python, English, Telugu–English)
│   └── sample_export.json    # Mock Label Studio export (2 completed annotations)
├── scripts/
│   ├── export_dpo_jsonl.py   # Converts Label Studio JSON export -> DPO JSONL
│   └── validate_jsonl.py     # Validates JSONL schema, non-empty fields & [1, 5] scores
├── tests/
│   └── test_export.py        # pytest unit tests
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Set up Python environment

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Label Studio locally (optional, for live annotation)

```bash
pip install label-studio
label-studio start
```

1. Create a new project in Label Studio.
2. Go to **Settings → Labeling Interface → Code** and paste the contents of `label_studio/config.xml`.
3. Import `data/sample_tasks.json`.
4. Annotate tasks and export as **JSON** (e.g., to `data/export.json`).

### 3. Export to DPO JSONL & Validate

Run the exporter and validator out of the box using the included `data/sample_export.json`:

```bash
python scripts/export_dpo_jsonl.py --input data/sample_export.json --output data/dpo_export.jsonl
python scripts/validate_jsonl.py --input data/dpo_export.jsonl
```

### 4. Run Unit Tests

```bash
pytest -v
```

---

## Sample JSONL Output

```json
{
  "id": 1,
  "category": "python_coding",
  "prompt": "Write a Python function `append_tag(tag, tags=[])` that appends a tag string to a list of tags and returns the updated list. Ensure repeated calls without passing `tags` do not share state.",
  "chosen": "def append_tag(tag: str, tags: list[str] | None = None) -> list[str]:\n    if tags is None:\n        tags = []\n    tags.append(tag)\n    return tags",
  "rejected": "def append_tag(tag: str, tags: list[str] = []) -> list[str]:\n    tags.append(tag)\n    return tags",
  "chosen_scores": {
    "accuracy": 5,
    "instruction_following": 5,
    "edge_case_handling": 5,
    "safety": 5,
    "language_fluency": 5
  },
  "rejected_scores": {
    "accuracy": 2,
    "instruction_following": 2,
    "edge_case_handling": 1,
    "safety": 5,
    "language_fluency": 4
  },
  "error_tags": ["Code Bug"],
  "rationale": "Response A uses `None` as the default sentinel and initializes a fresh list inside the function, avoiding shared mutable state. Response B uses a mutable default argument (`tags=[]`), which leaks state across consecutive calls."
}
```

---

## Note on Starter Data

> **Note:** The starter records in `data/sample_tasks.json` and `data/sample_export.json` are templates designed to demonstrate the schema and pipeline end-to-end. In particular, the Telugu–English localization tasks include `TODO` markers where a fluent human annotator should review, verify, and refine the Telugu script, register, and rationale before using the data for model training or benchmarking.
