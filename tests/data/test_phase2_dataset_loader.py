"""Unit tests for Phase II independent evaluation dataset loader & in-memory overlay adapter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data.phase2_dataset_loader import (
    apply_synthesized_overlay_to_product,
    compute_dataset_identity,
    load_phase2_dataset,
    load_smoke_subset,
)
from data.task_synthesis import assemble_persona, ground_truth_fingerprint


def _sample_product() -> dict:
    return {
        "asin": "777000111222",
        "tag": "train",
        "domain_zh": "家居家装",
        "category": "家居›杯具›保温杯",
        "title": "316不锈钢保温杯便携弹盖直饮杯500ml",
        "shop_name": "某某生活馆",
        "pricing": [89.0],
        "attribute": ["316不锈钢", "便携", "直饮"],
        "customization_options": {
            "颜色分类": [{"value": "奶白色", "price": 89.0}, {"value": "雾霾蓝", "price": 89.0}],
        },
        "instructions": [
            {
                "instruction": "想买个500ml的316不锈钢奶白色保温杯，便携弹盖直饮的，预算100元以内。",
                "attributes": ["316不锈钢", "便携", "直饮"],
                "instruction_options": ["奶白色"],
            }
        ],
    }


def test_load_phase2_dataset_and_smoke_subset_and_overlay(tmp_path: Path):
    prod = _sample_product()
    gt_fp = ground_truth_fingerprint(prod)
    persona = assemble_persona(
        prod,
        {
            "性别": "女",
            "年龄段": "25-34",
            "最近14天搜索关键词": ["316不锈钢保温杯", "便携弹盖直饮杯"],
            "类目偏好": {"家居生活": "高"},
            "品牌偏好": [{"品牌名称": "富光", "偏好程度": "中"}],
            "价格区间": {"最小值": 50, "最大值": 150},
            "风格": ["简约"],
            "颜色": ["奶白色"],
            "材质": ["316不锈钢"],
            "功能": ["保温", "直饮"],
            "尺码偏好": {},
            "用户标签": ["上班族", "中端消费群体"],
        },
    )
    # Inject a forbidden 用户ID to ensure loader sanitizes on read
    dirty_persona = {"用户ID": "U777000111222", **persona}

    dev_jsonl = tmp_path / "dev.jsonl"
    dev_jsonl.write_text(
        json.dumps(
            {
                "dev_seq": "D001",
                "task_id": "777000111222",
                "instruction_simple": "想买个500ml的保温杯，预算100元以内。",
                "user_persona": dirty_persona,
                "ground_truth_sha256": gt_fp,
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    smoke_manifest = tmp_path / "smoke.json"
    smoke_manifest.write_text(
        json.dumps({"tasks": [{"task_id": "777000111222"}]}, ensure_ascii=False),
        encoding="utf-8",
    )

    loaded = load_phase2_dataset(dev_jsonl)
    assert len(loaded) == 1
    assert "用户ID" not in loaded[0]["user_persona"]

    smoke = load_smoke_subset(dev_jsonl, smoke_manifest)
    assert [s["task_id"] for s in smoke] == ["777000111222"]

    patched = apply_synthesized_overlay_to_product(prod, smoke[0], verify_gt_sha256=True)
    assert patched["instructions"][0]["instruction_simple"] == "想买个500ml的保温杯，预算100元以内。"
    assert "user_persona" not in prod  # original catalog product untouched

    # Verify GT tampering is caught
    bad_overlay = dict(smoke[0], ground_truth_sha256="0" * 64)
    with pytest.raises(ValueError, match="Ground-truth SHA-256 mismatch"):
        apply_synthesized_overlay_to_product(prod, bad_overlay, verify_gt_sha256=True)

    # Verify dataset identity separates task_ids_sha256 from dataset_file_sha256 and visible content
    ident = compute_dataset_identity(dev_jsonl, manifest_path=smoke_manifest)
    assert ident["task_count"] == 1
    assert ident["task_ids_sha256"] != ident["dataset_file_sha256"]
    assert ident["policy_visible_content_sha256"] != ident["task_ids_sha256"]
    assert ident["gt_fingerprints_sha256"] is not None
    assert ident["manifest_file_sha256"] is not None
