#!/usr/bin/env python3
"""Build deterministic runtime views and bounded SFT admission selections."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.sft_data import load_selected_examples, tokenize_with_assistant_mask
from training.sft_runtime_contract import (
    DATASET_COUNT, DATASET_SHA256, DATASET_VERSION, PREPROCESSING_IDENTITY,
    SANITIZER_VERSION, TOTAL_SUPERVISED_TOKENS, candidate_for_cap, canonical_hash,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(rows: list[dict], *, count: int = 32) -> list[dict]:
    """Select fixed length strata using the production model-input metric."""
    if len(rows) < count:
        raise ValueError("SFT view has fewer than 32 examples")
    if any("model_input_tokens" not in row for row in rows):
        raise ValueError("selection requires model_input_tokens")
    ordered = sorted(rows, key=lambda row: (int(row["model_input_tokens"]), row["accepted_id"]))
    chosen: dict[str, dict] = {}

    def add(row: dict, role: str) -> None:
        chosen.setdefault(row["accepted_id"], {**row, "selection_roles": []})
        if role not in chosen[row["accepted_id"]]["selection_roles"]:
            chosen[row["accepted_id"]]["selection_roles"].append(role)

    add(ordered[-1], "longest")
    for target, label in ((0.50, "p50"), (0.90, "p90"), (0.99, "p99")):
        add(ordered[round((len(ordered) - 1) * target)], label)
    for index in range(1, count):
        if len(chosen) >= count:
            break
        add(ordered[round((len(ordered) - 1) * (index / count))], "stratified")
    for row in ordered:
        if len(chosen) >= count:
            break
        add(row, "stratified")
    if len(chosen) != count:
        raise AssertionError(f"selection produced {len(chosen)} rows, expected {count}")
    result = list(chosen.values())
    result.sort(key=lambda row: (row["selection_roles"][0], int(row["model_input_tokens"]),
                                 row["accepted_id"]))
    return result


def _write_immutable(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != rendered:
            raise FileExistsError(f"refusing to overwrite immutable artifact: {path}")
        return
    path.write_text(rendered, encoding="utf-8")


def build_artifacts(dataset: Path, model_path: Path, context_cap: int) -> tuple[dict, dict]:
    candidate = candidate_for_cap(context_cap)
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("dataset_version"), manifest.get("frozen_count"),
            manifest.get("dataset_content_sha256"), manifest.get("persona_sanitizer_version")) != (
                DATASET_VERSION, DATASET_COUNT, DATASET_SHA256, SANITIZER_VERSION):
        raise SystemExit("FROZEN_DATASET_IDENTITY_MISMATCH")
    if _sha256(dataset / "train.jsonl") != DATASET_SHA256:
        raise SystemExit("FROZEN_DATASET_CONTENT_HASH_MISMATCH")

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, local_files_only=True)
    accepted_root = (ROOT / "data/teacher_raw/single_persona" /
                     str(manifest["source_run_id"]) / "accepted")
    examples = load_selected_examples(dataset / "selection_manifest.json",
                                      accepted_root=accepted_root, scenario="single_persona")
    source_manifest = json.loads((dataset / "selection_manifest.json").read_text(encoding="utf-8"))
    source_by_id = {row["accepted_id"]: row for row in source_manifest["artifacts"]}
    rows = []
    for example in examples:
        encoded = tokenize_with_assistant_mask(tokenizer, example.messages, max_length=32768)
        rendered_tokens = len(tokenizer.apply_chat_template(
            example.messages, tokenize=True, add_generation_prompt=False))
        source = source_by_id[example.accepted_id]
        record = json.loads((accepted_root / source["path"]).read_text(encoding="utf-8"))
        rows.append({
            "accepted_id": example.accepted_id, "task_id": example.task_id,
            "path": source["path"], "source_path": source["path"],
            "sha256": source["sha256"], "source_sha256": source["sha256"],
            "model_input_tokens": len(encoded["input_ids"]),
            "rendered_tokens": rendered_tokens,
            "supervised_tokens": sum(label != -100 for label in encoded["labels"]),
            "action_steps": len(record.get("actions", [])),
        })
    eligible = sorted((row for row in rows if row["model_input_tokens"] <= context_cap),
                      key=lambda row: row["accepted_id"])
    excluded = sorted((row for row in rows if row["model_input_tokens"] > context_cap),
                      key=lambda row: row["accepted_id"])
    longest = max(eligible, key=lambda row: (row["model_input_tokens"], row["accepted_id"]))
    retained = sum(row["supervised_tokens"] for row in eligible)
    actual = (len(eligible), len(excluded), retained, longest["model_input_tokens"],
              longest["accepted_id"], longest["task_id"], longest["supervised_tokens"])
    expected = (candidate["eligible_count"], candidate["excluded_count"],
                candidate["retained_supervised_tokens"], candidate["max_model_input_tokens"],
                candidate["phase_a_accepted_id"], candidate["phase_a_task_id"],
                candidate["phase_a_supervised_tokens"])
    if actual != expected:
        raise SystemExit(f"APPROVED_VIEW_REGENERATION_MISMATCH:{actual!r}")

    view = {
        "artifact_type": "sft_runtime_eligibility_view", "candidate_status": "pending_gpu_admission",
        "parent_dataset_version": DATASET_VERSION, "parent_dataset_sha256": DATASET_SHA256,
        "parent_frozen_count": DATASET_COUNT, "persona_sanitizer_version": SANITIZER_VERSION,
        "context_cap": context_cap, "eligibility_metric": "model_input_tokens",
        "exclusion_policy": "whole_example", "trajectory_truncation": False,
        "eligible_count": len(eligible), "excluded_count": len(excluded),
        "eligible_accepted_ids": [row["accepted_id"] for row in eligible],
        "excluded_accepted_ids": [row["accepted_id"] for row in excluded],
        "eligible_examples": eligible, "excluded_examples": excluded,
        "max_model_input_tokens": longest["model_input_tokens"],
        "supervised_token_accounting": {
            "parent_total": TOTAL_SUPERVISED_TOKENS, "retained": retained,
            "excluded": TOTAL_SUPERVISED_TOKENS - retained,
            "retained_fraction": retained / TOTAL_SUPERVISED_TOKENS,
        },
        "formal_contract": {"epochs": 4, "microbatch": 1, "gradient_accumulation": 32,
                            "effective_batch": 32},
        "formal_total_updates": candidate["formal_total_updates"],
        "production_preprocessing": {
            "identity": PREPROCESSING_IDENTITY,
            "pipeline": ["load_selected_examples", "project_messages",
                         "tokenize_with_assistant_mask", "len(input_ids)"],
            "tokenizer_config_sha256": _sha256(model_path / "tokenizer_config.json"),
            "tokenizer_json_sha256": _sha256(model_path / "tokenizer.json"),
            "transformers_version": "4.57.6",
        },
    }
    view["view_sha256"] = canonical_hash(view)
    selected = select(eligible)
    selection = {
        "artifact_type": "sft_gpu_admission_selection", "dataset_version": DATASET_VERSION,
        "parent_dataset_sha256": DATASET_SHA256, "scenario": "single_persona",
        "persona_sanitizer_version": SANITIZER_VERSION, "context_cap": context_cap,
        "eligibility_metric": "model_input_tokens", "view_sha256": view["view_sha256"],
        "eligible_count": len(eligible), "formal_total_updates": candidate["formal_total_updates"],
        "count": len(selected), "examples": selected,
    }
    selection["selection_sha256"] = canonical_hash(selection)
    return view, selection


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--context-cap", required=True, type=int, choices=(16384, 12288))
    parser.add_argument("--dataset", default=str(ROOT / "data/sft_frozen" / DATASET_VERSION))
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--view-output")
    parser.add_argument("--selection-output")
    args = parser.parse_args(argv)
    label = candidate_for_cap(args.context_cap)["label"]
    view_output = Path(args.view_output or ROOT / "configs/sft_views" /
                       f"single_persona_budgeted_v1_{label}.json").resolve()
    selection_output = Path(args.selection_output or ROOT / "configs/admission" /
                            f"single_persona_sft_gpu_admission_selection_{label}.json").resolve()
    view, selection = build_artifacts(Path(args.dataset).resolve(), Path(args.model_path).resolve(),
                                      args.context_cap)
    _write_immutable(view_output, view)
    _write_immutable(selection_output, selection)
    longest = max(selection["examples"], key=lambda row: row["model_input_tokens"])
    print(json.dumps({"context_cap": args.context_cap, "view_sha256": view["view_sha256"],
                      "selection_sha256": selection["selection_sha256"],
                      "eligible_count": view["eligible_count"], "longest": longest},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
