"""Unit tests for Stage A4d contracts, warmup_steps support, price-noise detector, and 4-tier verdict priority."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from training.sft_v2 import SFTV2ConfigSpec

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_rev1_module():
    script_path = REPO_ROOT / "experiments/phase2/stage_a4d/scripts/06_build_final_approved_view_a4d_rev1.py"
    spec = importlib.util.spec_from_file_location("a4d_rev1_builder", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def classify_a4d_verdict(
    *,
    complete_valid: bool,
    r_succ: float,
    non_buy: float,
    wrong_buy: float,
    multi_opt: float,
    single_opt: float,
    repeat_subpage_mean: float,
    turn0_price_noise: float,
    e1_steady120_nb_s1: int,
    e1_steady120_nb_s2: int,
    e1_dualfail64_bothwin: int,
) -> str:
    """Exact pre-frozen WP-A4d.6 §7.2 priority-ordered 4-tier verdict function (4 -> 1 -> 2 -> 3)."""
    if not complete_valid:
        return "ENGINEERING_INCOMPLETE_INVALID"
    # Priority 1: Tier 4 (Explicit Reject)
    if r_succ < 60.0 or non_buy > 10.0 or max(e1_steady120_nb_s1, e1_steady120_nb_s2) >= 12:
        return "Tier_4_Explicit_Reject"
    # Priority 2: Tier 1 (Promote Primary Stage C Init)
    if (
        r_succ >= 62.5
        and non_buy <= 8.5
        and wrong_buy <= 21.5
        and multi_opt >= 50.0
        and single_opt >= 64.0
        and repeat_subpage_mean <= 45.0
        and turn0_price_noise <= 25.0
    ):
        return "Tier_1_Promote_Primary_Stage_C_Init"
    # Priority 3: Tier 2 (Retain Secondary RL Init, Primary Remains E1)
    if r_succ >= 60.5 and non_buy <= 10.0 and (
        wrong_buy <= 20.5 or e1_dualfail64_bothwin >= 6 or multi_opt >= 50.0
    ):
        return "Tier_2_Retain_Secondary_RL_Init_Primary_Remains_E1"
    # Priority 4: Tier 3 (All remaining valid complete results)
    return "Tier_3_Do_Not_Promote_Primary_Remains_E1"


def test_sft_v2_config_spec_supports_explicit_warmup_steps_and_a4d_lora():
    spec = SFTV2ConfigSpec(
        output_dir=Path("/tmp/a4d_test"),
        init_mode="adapter_continue",
        base_model_path="Qwen/Qwen3-8B",
        init_adapter_path="/tmp/e1",
        num_train_epochs=2.0,
        learning_rate=6.5e-6,
        warmup_ratio=0.0,
        warmup_steps=2,
        effective_batch_size=8,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        lora_r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        seed=20261222,
    )
    spec.validate()
    assert spec.warmup_steps == 2
    assert spec.seed == 20261222

    bad = SFTV2ConfigSpec(output_dir=Path("/tmp/a4d_bad"), warmup_steps=-1)
    with pytest.raises(ValueError, match="warmup_steps"):
        bad.validate()


def test_corrected_price_noise_detector_handles_model_codes_spec_ranges_and_bare_budget():
    mod = _load_rev1_module()
    # Model code F-34-6-38 must NOT be flagged as price noise!
    r_model = mod.classify_query_price_noise(
        "艾本德 F-34-6-38 转子 50ml 适配器",
        "我想买两个离心机转子适配器，价格不能超过五百元。",
    )
    assert r_model["is_real_price_noise"] is False
    assert "F-34-6-38" in r_model["legitimate_model_codes"]

    # Age/weight spec ranges must NOT be flagged
    r_age = mod.classify_query_price_noise("1-6岁白色手推车 可折叠", "价格在700元左右")
    assert r_age["is_real_price_noise"] is False

    # Weight spec + explicit price must be flagged for price, not weight
    r_both = mod.classify_query_price_noise("黑色 自动闭门器 60-80KG 320元", "预算为320元")
    assert r_both["is_real_price_noise"] is True
    assert "320元" in r_both["explicit_price_hits"]

    # Bare budget number matching instruction budget MUST be caught!
    r_bare = mod.classify_query_price_noise("天蓝色 乒乓球拍 12300", "替我找一款天蓝色的乒乓球拍，价格在12300元左右。")
    assert r_bare["is_real_price_noise"] is True
    assert "12300" in r_bare["bare_budget_number_hits"]

    # Year 2025 must NOT be flagged as bare price
    r_yr = mod.classify_query_price_noise("2025一级建造师精讲网课", "想找2025一级建造师精讲网课")
    assert r_yr["is_real_price_noise"] is False


def test_approved_a4d_contracts_consistent_and_preserve_drafts():
    t_path = REPO_ROOT / "experiments/phase2/stage_a4d/contracts/A4D_APPROVED_TRAINING_CONTRACT.json"
    e_path = REPO_ROOT / "experiments/phase2/stage_a4d/contracts/A4D_APPROVED_EVALUATION_AND_STOPPING_CONTRACT.json"
    m_path = REPO_ROOT / "experiments/phase2/stage_a4d/data/selection_manifest_view_a4d_surgical_clean_248_rev1.json"

    t = json.loads(t_path.read_text(encoding="utf-8"))
    e = json.loads(e_path.read_text(encoding="utf-8"))
    m = json.loads(m_path.read_text(encoding="utf-8"))

    # Drafts preserved read-only
    assert (REPO_ROOT / "experiments/phase2/stage_a4d/contracts/A4D_TRAINING_EXPERIMENT_CONTRACT_DRAFT.json").is_file()
    assert (REPO_ROOT / "experiments/phase2/stage_a4d/contracts/A4D_EVALUATION_AND_STOPPING_CONTRACT_DRAFT.json").is_file()

    # Exact approved training contract checks
    assert t["lora_and_sft_v2_contract"]["lora_r"] == 8
    assert t["lora_and_sft_v2_contract"]["lora_alpha"] == 16
    assert t["lora_and_sft_v2_contract"]["lora_dropout"] == 0.0
    assert t["lora_and_sft_v2_contract"]["lora_target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert t["optimizer_and_dose_schedule"]["seed"] == 20261222
    assert t["optimizer_and_dose_schedule"]["warmup_steps"] == 2
    assert t["optimizer_and_dose_schedule"]["weight_decay"] == 0.0
    assert t["approved_dataset_view"]["master_pool_sha256"] == m["master_pool_sha256"]
    assert m["approval_status"] == "approved_for_formal_training"
    assert len(m["selected_record_ids"]) == 248

    # Exact approved eval contract checks
    assert e["inference_and_quantization"]["schedule_1"]["base_seed"] == 1
    assert e["inference_and_quantization"]["schedule_2"]["base_seed"] == 1001
    assert e["inference_and_quantization"]["generation"]["top_p"] == 0.8
    assert e["local_gpu_thermal_discipline"]["thermal_rest_interval_s"] == 900
    assert e["local_gpu_thermal_discipline"]["thermal_rest_duration_s"] == 180


def test_4tier_verdict_priority_mutually_exclusive_and_exhaustive():
    # Tier 4 overrides Tier 1/2 even if R_succ is high (e.g., E1 steady-120 regression >= 12)
    assert classify_a4d_verdict(
        complete_valid=True, r_succ=63.0, non_buy=8.0, wrong_buy=20.0, multi_opt=55.0,
        single_opt=65.0, repeat_subpage_mean=20.0, turn0_price_noise=20.0,
        e1_steady120_nb_s1=12, e1_steady120_nb_s2=4, e1_dualfail64_bothwin=8,
    ) == "Tier_4_Explicit_Reject"

    # Tier 1 exact match
    assert classify_a4d_verdict(
        complete_valid=True, r_succ=62.5, non_buy=8.5, wrong_buy=21.5, multi_opt=50.0,
        single_opt=64.0, repeat_subpage_mean=45.0, turn0_price_noise=25.0,
        e1_steady120_nb_s1=5, e1_steady120_nb_s2=6, e1_dualfail64_bothwin=4,
    ) == "Tier_1_Promote_Primary_Stage_C_Init"

    # Tier 2 when R_succ >= 62.5 but one Tier-1 criterion missed (e.g., price noise 26%) -> falls cleanly to Tier 2!
    assert classify_a4d_verdict(
        complete_valid=True, r_succ=63.0, non_buy=8.0, wrong_buy=21.0, multi_opt=52.0,
        single_opt=65.0, repeat_subpage_mean=30.0, turn0_price_noise=26.0,
        e1_steady120_nb_s1=4, e1_steady120_nb_s2=5, e1_dualfail64_bothwin=5,
    ) == "Tier_2_Retain_Secondary_RL_Init_Primary_Remains_E1"

    # Tier 3 when R_succ in [60.0, 60.5) -> no gap!
    assert classify_a4d_verdict(
        complete_valid=True, r_succ=60.2, non_buy=7.0, wrong_buy=23.0, multi_opt=45.0,
        single_opt=65.0, repeat_subpage_mean=20.0, turn0_price_noise=20.0,
        e1_steady120_nb_s1=3, e1_steady120_nb_s2=3, e1_dualfail64_bothwin=2,
    ) == "Tier_3_Do_Not_Promote_Primary_Remains_E1"

    # Incomplete infra failure excluded from 4 tiers
    assert classify_a4d_verdict(
        complete_valid=False, r_succ=65.0, non_buy=5.0, wrong_buy=18.0, multi_opt=60.0,
        single_opt=68.0, repeat_subpage_mean=10.0, turn0_price_noise=15.0,
        e1_steady120_nb_s1=0, e1_steady120_nb_s2=0, e1_dualfail64_bothwin=10,
    ) == "ENGINEERING_INCOMPLETE_INVALID"
