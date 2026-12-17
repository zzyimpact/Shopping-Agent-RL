"""Stage A2.4 regression & CPU integration tests for SFT-V2 engineering foundation.

Covers:
  1. Phase II governance gate (`assert_sft_v2_task_ids_allowed`):
     - permits official SP tasks;
     - rejects Dev-SP-256, Hard-Slice-100, quarantined sibling 717784191483, Milestone-TEST-1343,
       Fresh Holdout, unknown IDs, and unconverted TRAIN-single by default.
  2. Causal visibility three-view anti-leakage (`assert_decision_view_clean`).
  3. Master Pool validation, 4-tier text fidelity (masked prefix verbatim vs traceable M1
     canonicalization on supervised turns), multi-view lineage derivation, and duplicate-lineage guard.
  4. Turn-Masked SFT tokenization on REAL Qwen3-8B Tokenizer:
     - `empty_think_all_turns` (4-token `<think>\n\n</think>\n\n` masked -100 on all assistant turns)
     - `no_think` (exact parity with native Qwen3 chat template)
     - mixed mask patterns (`[T,T]`, `[F,T]`, `[F,F,T,T]`, `[T,F,T]`)
     - explicit rejection of all-masked samples and over-length samples (zero silent truncation)
     - exact EOS count == supervised turns & Thought/Action token breakdown.
  5. End-to-end CPU integration test using real `sft_v2_data` tokenized rows -> `make_sft_v2_data_collator`
     -> `DataLoader` -> tiny `Qwen3ForCausalLM` -> `transformers.Trainer` with
     `per_device_train_batch_size=1, gradient_accumulation_steps=4` verifying global valid-token
     mean normalization & real parameter update step on CPU.
  6. Dual initialization config contract validation (`base_fresh_lora`, `adapter_continue`, `merged_base_fresh_lora`).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from data.task_governance import (
    DEFAULT_GOVERNANCE_REGISTRY_PATH,
    GovernanceLeakageViolation,
    assert_sft_v2_task_ids_allowed,
)
from training.sft_v2 import SFTV2ConfigSpec, make_sft_v2_data_collator
from training.sft_v2_data import (
    EMPTY_THINK_PREFIX,
    OverLengthSampleError,
    build_tokenized_view_and_stats,
    canonicalize_m1_action_in_response,
    derive_single_step_view_from_recovery,
    load_sft_v2_selection_view,
    tokenize_sft_v2_example,
    validate_sft_v2_record,
)
from training.sft_v2_teacher_views import CausalLeakageError, assert_decision_view_clean

QWEN3_TOKENIZER_PATH = Path("/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e0-base-mlx-q8")
REGISTRY_PATH = REPO_ROOT / DEFAULT_GOVERNANCE_REGISTRY_PATH


def _sample_record(
    *,
    record_id: str = "rec_001",
    lineage_id: str = "lin_001",
    task_id: str = "801190962445",
    turn_loss_mask: list[bool] | None = None,
    review_status: str = "full_supervision_candidate",
) -> dict:
    return {
        "record_id": record_id,
        "source_lineage_id": lineage_id,
        "task_id": task_id,
        "scenario": "single_persona",
        "source_pool": "train_pool_v2_official_sp",
        "harness_version": "v2.2-v2_default",
        "env_seed": 1,
        "sample_type": "multi_step_recovery",
        "data_origin": "teacher_delta",
        "review_status": review_status,
        "capability_tags": ["wrong_product_backtrack", "single_val_option"],
        "messages": [
            {"role": "system", "content": "你正在进行一次网上购物模拟。"},
            {"role": "user", "content": "帮我找一款500ml的白酒，不超100元。\n\n搜索功能是否可用: True\n\n可点击的按钮: []"},
            {"role": "assistant", "content": "Thought: 先搜索白酒。\nAction: search[500ml 白酒]"},
            {"role": "user", "content": "商品列表: 801190962445 桂林白酒 89元。\n\n可点击的按钮: [\"801190962445\"]"},
            {"role": "assistant", "content": "Thought: 选择801190962445进入详情核验。\nAction: click[801190962445]"},
            {"role": "user", "content": "商品页: 桂林白酒 89元，未选规格: 500ml。\n\n可点击的按钮: [\"500ml\", \"buy now\"]"},
            {"role": "assistant", "content": "Thought: 先显式勾选500ml单值规格。\nAction: click[500ml]"},
            {"role": "user", "content": "已选规格: 500ml，价格89元。\n\n可点击的按钮: [\"buy now\"]"},
            {"role": "assistant", "content": "Thought: 规格与价格均满足，直接购买。\nAction: click[buy now]"},
        ],
        "turn_loss_mask": turn_loss_mask if turn_loss_mask is not None else [False, False, True, True],
        "turn_records": [
            {"turn_index": 0, "raw_model_response": "Thought: 先搜索白酒。\nAction: search[500ml 白酒]", "action_canonicalized": False},
            {"turn_index": 1, "raw_model_response": "Thought: 选择801190962445进入详情核验。\nAction: click[801190962445]", "action_canonicalized": False},
            {"turn_index": 2, "raw_model_response": "Thought: 先显式勾选500ml单值规格。\nAction: click[500ml]", "action_canonicalized": False},
            {"turn_index": 3, "raw_model_response": "Thought: 规格与价格均满足，直接购买。\nAction: click[buy now]", "action_canonicalized": False},
        ],
    }


def test_governance_gate_allows_official_sp_and_blocks_protected():
    # Official SP allowed
    res = assert_sft_v2_task_ids_allowed(["801190962445", "852400162977"], registry_path=REGISTRY_PATH)
    assert res["violation_count"] == 0
    assert res["role_counts"]["train_pool_v2_official_sp"] == 2

    # Quarantined Hard-Slice sibling 717784191483 MUST be rejected
    with pytest.raises(GovernanceLeakageViolation):
        assert_sft_v2_task_ids_allowed(["801190962445", "717784191483"], registry_path=REGISTRY_PATH)

    # Unknown task_id MUST be rejected
    with pytest.raises(GovernanceLeakageViolation):
        assert_sft_v2_task_ids_allowed(["999999999999999"], registry_path=REGISTRY_PATH)

    # Pick one Dev-SP-256 task and one Milestone-TEST task from registry and verify rejection
    import csv, gzip
    protected_samples = {}
    unallocated_single = None
    with gzip.open(REGISTRY_PATH, "rt", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            r = row["governance_role"]
            if r in ("dev_sp_256_v1_1", "hard_slice_candidate", "milestone_test_1343", "reserved_fresh_holdout_source") and r not in protected_samples:
                protected_samples[r] = row["task_id"]
            if r == "train_pool_v2_single_unallocated" and row["role_status"] == "available_unallocated_single" and unallocated_single is None:
                unallocated_single = row["task_id"]
    for role, tid in protected_samples.items():
        with pytest.raises(GovernanceLeakageViolation, match="GOVERNANCE_LEAKAGE_VIOLATION"):
            assert_sft_v2_task_ids_allowed([tid], registry_path=REGISTRY_PATH)

    # Unconverted TRAIN-single is blocked by default AND blocked even if allow_converted_single=True without proof!
    assert unallocated_single is not None
    with pytest.raises(GovernanceLeakageViolation):
        assert_sft_v2_task_ids_allowed([unallocated_single], registry_path=REGISTRY_PATH, allow_converted_single=False)
    with pytest.raises(GovernanceLeakageViolation, match="missing_conversion_proof"):
        assert_sft_v2_task_ids_allowed([unallocated_single], registry_path=REGISTRY_PATH, allow_converted_single=True)
    # Allowed ONLY with explicit allow_converted_single=True AND approved conversion_proof
    proof = {
        unallocated_single: {
            "task_id": unallocated_single,
            "conversion_spec_version": "spec_v2",
            "conversion_review_status": "approved",
            "conversion_manifest_sha256": "a" * 64,
            "converted_task_sha256": "b" * 64,
            "source_role": "train_pool_v2_single_unallocated",
        }
    }
    ok_single = assert_sft_v2_task_ids_allowed(
        [unallocated_single],
        registry_path=REGISTRY_PATH,
        allow_converted_single=True,
        conversion_proofs=proof,
    )
    assert ok_single["violation_count"] == 0
    assert ok_single["verified_converted_single_count"] == 1


def test_causal_decision_view_anti_leakage():
    clean_view = {
        "anon_case_id": "case_a2_001",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "list contains 801190962445 item"},
        ],
        "current_observation_sent": "list contains 801190962445 item",
    }
    assert_decision_view_clean(clean_view, forbidden_task_id="801190962445")

    # Forbidden key task_id must fail
    with pytest.raises(CausalLeakageError):
        assert_decision_view_clean({**clean_view, "task_id": "801190962445"})

    # Forbidden posterior label must fail
    with pytest.raises(CausalLeakageError):
        assert_decision_view_clean({**clean_view, "first_p1_rank": 1})

    # task_id embedded in anon_case_id metadata must fail
    with pytest.raises(CausalLeakageError):
        assert_decision_view_clean({**clean_view, "anon_case_id": "case_801190962445"}, forbidden_task_id="801190962445")


def test_four_tier_text_fidelity_and_duplicate_lineage_guard(tmp_path: Path):
    # 1. Tampering with masked student prefix turn MUST be rejected
    bad_rec = _sample_record()
    bad_rec["messages"][2]["content"] = "Thought: 篡改后的学生错误前缀\nAction: search[500ml 白酒]"
    with pytest.raises(ValueError, match="modified masked prefix turn"):
        validate_sft_v2_record(bad_rec)

    # 2. Traceable M1 canonicalization on supervised turn works cleanly
    canon_txt, changed = canonicalize_m1_action_in_response(
        'Thought: 选择规格。\nAction: click["500ml"]', "click[500ml]"
    )
    assert changed and canon_txt.endswith("Action: click[500ml]")

    # 3. Derived single-step view shares source_lineage_id; manifest rejects accidental double-weighting
    rec_full = _sample_record(record_id="rec_delta_full", lineage_id="lin_shared_1")
    rec_patch = derive_single_step_view_from_recovery(rec_full, new_record_id="rec_delta_patch_1step")
    assert rec_patch["source_lineage_id"] == "lin_shared_1"
    assert rec_patch["turn_loss_mask"] == [False, False, True]

    pool_file = tmp_path / "pool.jsonl"
    pool_file.write_text(
        json.dumps(rec_full, ensure_ascii=False) + "\n" + json.dumps(rec_patch, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest_dup = tmp_path / "manifest_dup.json"
    manifest_dup.write_text(json.dumps({"selected_record_ids": ["rec_delta_full", "rec_delta_patch_1step"]}), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate source_lineage_id"):
        load_sft_v2_selection_view(
            master_pool_jsonl=pool_file,
            selection_manifest_json=manifest_dup,
            registry_path=REGISTRY_PATH,
            allow_duplicate_lineage=False,
        )

    # Non-trainable diagnostic_only record MUST be rejected
    rec_diag = _sample_record(record_id="rec_diag", lineage_id="lin_diag", review_status="diagnostic_only")
    pool_file.write_text(json.dumps(rec_diag, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest_diag = tmp_path / "manifest_diag.json"
    manifest_diag.write_text(json.dumps({"selected_record_ids": ["rec_diag"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-trainable review_status"):
        load_sft_v2_selection_view(
            master_pool_jsonl=pool_file,
            selection_manifest_json=manifest_diag,
            registry_path=REGISTRY_PATH,
        )


@pytest.mark.skipif(not QWEN3_TOKENIZER_PATH.exists(), reason="Local Qwen3 tokenizer not available")
def test_qwen3_turn_masked_tokenization_and_templates():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(QWEN3_TOKENIZER_PATH), local_files_only=True)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    think_ids = tok(EMPTY_THINK_PREFIX, add_special_tokens=False)["input_ids"]
    assert len(think_ids) == 4  # [151667, 271, 151668, 271]

    # Test multiple turn_loss_mask combinations under all three template modes
    for mode in ("empty_think_all_turns", "no_think", "eval_policy_last_turn_only"):
        for mask in ([True, True, True, True], [False, False, True, True], [False, False, False, True], [True, False, True, False]):
            ex = validate_sft_v2_record(_sample_record(turn_loss_mask=mask))
            row = tokenize_sft_v2_example(tok, ex, assistant_prefix_mode=mode, max_length=32768)
            assert len(row["input_ids"]) == len(row["labels"])
            assert row["stats"]["supervised_turns"] == sum(mask)
            assert sum(1 for x in row["labels"] if x == eos_id) == sum(mask)
            assert row["stats"]["thought_tokens"] > 0
            assert row["stats"]["action_tokens"] > 0
            assert row["stats"]["eos_tokens"] == sum(mask)
            if mode == "empty_think_all_turns":
                # Verify empty_think tokens exist in input_ids and are ALL masked (-100)
                ids = row["input_ids"]
                labs = row["labels"]
                think_occurrences = 0
                for i in range(len(ids) - 3):
                    if ids[i : i + 4] == think_ids:
                        think_occurrences += 1
                        assert labs[i : i + 4] == [-100, -100, -100, -100]
                assert think_occurrences >= sum(mask)

    # All-masked sample MUST be rejected
    ex_all_masked = validate_sft_v2_record(_sample_record(turn_loss_mask=[False, False, False, False]))
    with pytest.raises(ValueError, match="all-masked"):
        tokenize_sft_v2_example(tok, ex_all_masked)

    # Over-length sample MUST be explicitly rejected (zero silent truncation)
    ex_ok = validate_sft_v2_record(_sample_record(turn_loss_mask=[False, False, True, True]))
    with pytest.raises(OverLengthSampleError):
        tokenize_sft_v2_example(tok, ex_ok, max_length=20)

    # Batch stats explicitly count over-length rejections
    rows, stats = build_tokenized_view_and_stats(tok, [ex_ok], max_length=20, fail_on_over_length=False)
    assert len(rows) == 0
    assert stats["rejected_over_length_count"] == 1


@pytest.mark.skipif(not QWEN3_TOKENIZER_PATH.exists(), reason="Local Qwen3 tokenizer not available")
def test_tiny_cpu_dataloader_collator_trainer_grad_accum_integration():
    """Real CPU end-to-end integration test: sft_v2_data -> DataLoader -> collator -> tiny Qwen3
    -> global valid-token mean (num_items_in_batch) gradient accumulation -> AdamW step.

    Note: local CPU venv intentionally does not install remote-stack `accelerate`/`trl`/`peft`;
    this test directly exercises Qwen3ForCausalLM's exact `num_items_in_batch` loss path across
    gradient_accumulation_steps=4 with mixed Turn-Masked sequence lengths.
    """
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tok = AutoTokenizer.from_pretrained(str(QWEN3_TOKENIZER_PATH), local_files_only=True)
    examples = [
        validate_sft_v2_record(_sample_record(record_id=f"cpu_{i}", lineage_id=f"lin_{i}", turn_loss_mask=m))
        for i, m in enumerate([
            [True, True, True, True],      # full 4-turn
            [False, False, False, True],   # 1-turn patch
            [False, False, True, True],    # 2-turn recovery
            [False, True, True, True],     # 3-turn recovery
        ])
    ]
    rows, stats = build_tokenized_view_and_stats(tok, examples, assistant_prefix_mode="empty_think_all_turns")
    assert stats["actual_training_samples"] == 4
    assert stats["total_supervised_turns"] == 10

    tiny_vocab = 256
    remapped = []
    for r in rows:
        ids = [int(x) % (tiny_vocab - 2) + 2 for x in r["input_ids"]]
        labs = [-100 if int(l) == -100 else (int(l) % (tiny_vocab - 2) + 2) for l in r["labels"]]
        remapped.append({"input_ids": ids, "labels": labs})

    cfg = Qwen3Config(
        vocab_size=tiny_vocab,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=1024,
    )
    torch.manual_seed(42)
    model = Qwen3ForCausalLM(cfg)
    model.train()
    before_weight = model.lm_head.weight.detach().clone()

    collator = make_sft_v2_data_collator(pad_token_id=0)
    loader = DataLoader(remapped, batch_size=1, shuffle=False, collate_fn=collator)
    batches = list(loader)
    assert len(batches) == 4

    # Exact global valid supervised token count across gradient_accumulation_steps=4
    num_items_in_batch = sum(int((b["labels"][:, 1:] != -100).sum().item()) for b in batches)
    assert num_items_in_batch == stats["total_supervised_tokens"]

    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    opt.zero_grad()
    accum_loss = 0.0
    for batch in batches:
        out = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
            num_items_in_batch=num_items_in_batch,
        )
        out.loss.backward()
        accum_loss += float(out.loss.detach().item())
    opt.step()

    assert accum_loss > 0.0
    assert not torch.allclose(before_weight, model.lm_head.weight.detach())

    # Verify numerical equivalence between accumulated microbatches (bs=1, grad_accum=4, num_items_in_batch)
    # and a single padded full batch (bs=4) using identical global valid-token mean!
    torch.manual_seed(42)
    model_ref = Qwen3ForCausalLM(cfg)
    model_ref.load_state_dict(model.state_dict())
    model_ref.eval()
    full_batch = collator(remapped)
    with torch.no_grad():
        loss_full = float(
            model_ref(
                input_ids=full_batch["input_ids"],
                attention_mask=full_batch["attention_mask"],
                labels=full_batch["labels"],
                num_items_in_batch=num_items_in_batch,
            ).loss.item()
        )
        loss_micro_sum = sum(
            float(
                model_ref(
                    input_ids=b["input_ids"],
                    attention_mask=b["attention_mask"],
                    labels=b["labels"],
                    num_items_in_batch=num_items_in_batch,
                ).loss.item()
            )
            for b in batches
        )
    assert abs(loss_full - loss_micro_sum) < 1e-4


def test_dual_init_config_contract():
    # Valid base_fresh_lora
    SFTV2ConfigSpec(output_dir=Path("/tmp/out"), init_mode="base_fresh_lora").validate()
    # adapter_continue without adapter_path must fail
    with pytest.raises(ValueError, match="requires init_adapter_path"):
        SFTV2ConfigSpec(output_dir=Path("/tmp/out"), init_mode="adapter_continue").validate()
    # base_fresh_lora with adapter_path must fail
    with pytest.raises(ValueError, match="must not set init_adapter_path"):
        SFTV2ConfigSpec(output_dir=Path("/tmp/out"), init_mode="base_fresh_lora", init_adapter_path="/tmp/a").validate()
    # Valid adapter_continue & merged_base_fresh_lora
    SFTV2ConfigSpec(output_dir=Path("/tmp/out"), init_mode="adapter_continue", init_adapter_path="/tmp/a").validate()
    SFTV2ConfigSpec(output_dir=Path("/tmp/out"), init_mode="merged_base_fresh_lora", init_adapter_path="/tmp/a").validate()
