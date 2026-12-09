"""Independent Phase II evaluation dataset loader & in-memory runtime overlay adapter.

Provides a zero-conflict integration layer between the Stage 0B data workstream
(`Dev-SP-256 v1`, `Dev-Smoke-32 v1`, `Hard-Slice-100 v1`, `Pilot-30`) and the parallel
Stage 1 Harness V2 / evaluation runner workstream:
- Never mutates frozen Phase I `catalog-fine-runtime.json`.
- Supports loading official manifest subsets (e.g. `Hard-Slice-100`) and synthesized
  `single -> single_persona` JSONL datasets (e.g. `Dev-SP-256 v1`, `Dev-Smoke-32 v1`).
- Verifies ground-truth SHA-256 integrity and policy-visible persona sanitization on load.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from data.task_synthesis import ground_truth_fingerprint
from rollout.prompt import sanitize_persona


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dataset_identity(
    dataset_path: Path,
    *,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Compute distinct dataset hashes separating task ID order, full file bytes,
    policy-visible content, and per-task ground-truth fingerprints.
    """
    records = load_phase2_dataset(dataset_path)
    ordered_ids = [str(r["task_id"]) for r in records]
    task_ids_sha256 = hashlib.sha256("\n".join(ordered_ids).encode("utf-8")).hexdigest()
    dataset_file_sha256 = _sha256_file(dataset_path)

    visible_payload = [
        {
            "task_id": str(r["task_id"]),
            "instruction_simple": str(r.get("instruction_simple") or "").strip(),
            "user_persona": sanitize_persona(r["user_persona"]) if isinstance(r.get("user_persona"), Mapping) else None,
        }
        for r in records
    ]
    policy_visible_content_sha256 = hashlib.sha256(
        json.dumps(visible_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    gt_fps = [str(r.get("ground_truth_sha256") or "") for r in records]
    gt_fingerprints_sha256 = (
        hashlib.sha256("\n".join(gt_fps).encode("utf-8")).hexdigest()
        if all(gt_fps)
        else None
    )

    out: dict[str, Any] = {
        "dataset_path": str(dataset_path),
        "task_count": len(records),
        "task_ids_sha256": task_ids_sha256,
        "dataset_file_sha256": dataset_file_sha256,
        "policy_visible_content_sha256": policy_visible_content_sha256,
        "gt_fingerprints_sha256": gt_fingerprints_sha256,
    }
    if manifest_path is not None and manifest_path.is_file():
        out["manifest_path"] = str(manifest_path)
        out["manifest_file_sha256"] = _sha256_file(manifest_path)
    return out


def load_phase2_dataset(
    path: Path,
    *,
    subset_task_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Load a Phase II JSONL or manifest JSON evaluation dataset.

    Returns a list of normalized task dicts, each guaranteed to have `task_id`,
    and for synthesized datasets, `instruction_simple`, `user_persona` (sanitized),
    and `ground_truth_sha256`.
    """
    raw = path.read_text(encoding="utf-8").strip()
    if path.suffix == ".jsonl":
        entries = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        entries = parsed["tasks"] if isinstance(parsed, Mapping) and "tasks" in parsed else parsed

    out: list[dict[str, Any]] = []
    for entry in entries:
        tid = str(entry["task_id"])
        if subset_task_ids is not None and tid not in subset_task_ids:
            continue
        rec = dict(entry)
        rec["task_id"] = tid
        if isinstance(rec.get("user_persona"), Mapping):
            rec["user_persona"] = sanitize_persona(rec["user_persona"])
        out.append(rec)
    return out


def load_smoke_subset(
    dev_jsonl_path: Path,
    smoke_manifest_path: Path,
) -> list[dict[str, Any]]:
    """Load `Dev-Smoke-32` tasks in exact manifest order from the versioned `Dev-SP-256` JSONL."""
    manifest = json.loads(smoke_manifest_path.read_text(encoding="utf-8"))
    ordered_ids = [str(t["task_id"]) for t in manifest["tasks"]]
    by_id = {
        rec["task_id"]: rec
        for rec in load_phase2_dataset(dev_jsonl_path, subset_task_ids=set(ordered_ids))
    }
    missing = [tid for tid in ordered_ids if tid not in by_id]
    if missing:
        raise ValueError(f"Smoke manifest references task_ids absent from {dev_jsonl_path}: {missing[:5]}")
    return [by_id[tid] for tid in ordered_ids]


def apply_synthesized_overlay_to_product(
    product: dict[str, Any],
    overlay: Mapping[str, Any],
    *,
    verify_gt_sha256: bool = True,
) -> dict[str, Any]:
    """Return a shallow-patched copy of a runtime catalog product with synthesized SP fields.

    Does NOT mutate `product` in place, and optionally verifies `ground_truth_sha256`
    when the source product carries full Catalog-Fine GT fields.
    """
    patched = dict(product)
    orig_ins = product.get("instructions") or [{}]
    first_ins = dict(orig_ins[0])
    first_ins["instruction_simple"] = str(overlay["instruction_simple"]).strip()
    patched["instructions"] = [first_ins, *orig_ins[1:]]
    patched["user_persona"] = sanitize_persona(overlay["user_persona"])

    expected_fp = overlay.get("ground_truth_sha256")
    if verify_gt_sha256 and expected_fp and "title" in product and "category" in product:
        actual_fp = ground_truth_fingerprint(patched)
        if actual_fp != expected_fp:
            raise ValueError(
                f"Ground-truth SHA-256 mismatch for task_id={product.get('asin')}: "
                f"expected={expected_fp}, actual={actual_fp}"
            )
    return patched
