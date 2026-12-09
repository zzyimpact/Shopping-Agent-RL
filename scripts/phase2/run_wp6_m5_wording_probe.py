#!/usr/bin/env python3
"""WP6-G Diagnostic Probe: Test whether truthful UI-mechanics phrasing in M3/M5
(explicitly stating ShopSimulator never auto-selects single-value options) breaks
the 0/10 M5 compliance bottleneck observed in WP6-C (`v2_with_buy_remind`).

Does NOT modify any frozen `v2.1` preset (`v2_default`, `v2_minimal_guard`,
`v2_with_buy_remind`). Runs ONLY on the 10 Smoke-32 tasks where WP6-C triggered M5.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from env.evaluation_rng import rng_contract
from env.teacher_env_client import TeacherEnvClient
from harness import build_harness
from harness.guards import BudgetState, evaluate_guards
from harness.normalizer import normalize_action
from harness.shop_harness import ShopHarnessV2
from harness.state_echo import inject_state_echo
from harness.state_tracker import SessionStateTracker
from rollout.harness_interface import HarnessIdentity, TurnDecision, canonical_config_sha256
from rollout.protocol import format_available_actions
from training.eval import evaluate_policy
from training.mlx_policy import MLXQwenPolicy
from training.policy import GenerationConfig

# Exact 10 Smoke-32 tasks where WP6-C (`v2_with_buy_remind`) triggered M5 `soft_buy_remind_once`,
# paired with their original Smoke-32 manifest indices so episode_seed matches WP6-B/WP6-C identically!
M5_TRIGGERED_TASKS: list[tuple[int, str]] = [
    (2, "708400191997"),   # S03 (3 grp, opt=0.00)
    (7, "862204127062"),   # S08 (2 grp, opt=1.00 - control check: should NOT regress!)
    (18, "902500097716"),  # S19 (2 grp, opt=0.00)
    (20, "828549041275"),  # S21 (1 grp, wrong item)
    (23, "790751770889"),  # S24 (2 grp, opt=0.50)
    (25, "20185053190"),   # S26 (3 grp, opt=0.67)
    (26, "940986206106"),  # S27 (2 grp, opt=0.50)
    (27, "815457457947"),  # S28 (2 grp, opt=0.50 - sole regression in WP6-B!)
    (29, "783034387804"),  # S30 (2 grp, opt=0.50)
    (30, "813935047637"),  # S31 (3 grp, opt=0.33)
]


def _format_unselected_truthful(tracker: SessionStateTracker) -> list[str]:
    unselected = tracker.unselected_groups()
    single_valid = (
        tracker.current_item_page.single_valid_groups
        if tracker.current_item_page and tracker.current_item_page.ok
        else {}
    )
    out: list[str] = []
    for grp in unselected:
        if grp in single_valid:
            out.append(f"{grp}(未选中，系统无默认选中，需点击: '{single_valid[grp]}')")
        else:
            out.append(f"{grp}(未选中)")
    return out


def _format_state_echo_truthful(tracker: SessionStateTracker) -> str | None:
    if tracker.page_type != "item":
        return None
    if tracker.current_item_page is None or not tracker.current_item_page.ok:
        return None
    if tracker.tracking_degraded:
        return None
    selected_json = json.dumps(dict(tracker.selected_by_group), ensure_ascii=False)
    unselected_fmt = _format_unselected_truthful(tracker)
    unselected_json = json.dumps(unselected_fmt, ensure_ascii=False)
    lines = [
        f"[商品状态] 已选规格: {selected_json} | 页面未选规格组(系统无默认选中，未点击均为空): {unselected_json}"
    ]
    init_p = tracker.initial_price_range
    cur_p = tracker.displayed_price
    if (
        init_p is not None
        and init_p.is_range
        and init_p.low is not None
        and init_p.high is not None
        and cur_p is not None
        and not cur_p.is_range
        and cur_p.low is not None
    ):
        lines.append(
            f"[价格参考] 当前显示单项标价: {cur_p.raw_text}"
            f"（进页时商品区间价: {init_p.low} to {init_p.high}；"
            "页面仅展示单个规格组的参考标价，并非叠加总价或最终结算价，请结合商品区间价与自身需求综合判断）"
        )
    return "\n".join(lines)


class TruthfulWordingProbeHarness(ShopHarnessV2):
    """Diagnostic subclass of ShopHarnessV2 with truthful ShopSimulator UI-mechanics phrasing."""

    def identity(self) -> HarnessIdentity:
        cfg_dict = self.config.to_dict()
        cfg_dict["diagnostic_wording_probe"] = "wp6_g_truthful_ui_mechanics_v1"
        return HarnessIdentity(
            harness_version="v2.1-diagnostic_truthful_m3m5_probe",
            harness_config_sha256=canonical_config_sha256(cfg_dict),
            protocol_mode="v2",
        )

    def after_step(
        self,
        *,
        executed_action: str,
        raw_observation: str,
        available_actions: Mapping[str, Any] | None = None,
        action_valid: bool | None = None,
    ) -> str:
        self._last_raw_observation = raw_observation
        self._last_available_actions = dict(available_actions) if isinstance(available_actions, Mapping) else None
        if action_valid is not False:
            self.budget.record_valid_env_progress()
        self.tracker.observe_page(
            raw_observation,
            available_actions=available_actions,
            executed_action=executed_action,
            action_valid=action_valid if action_valid is not None else True,
        )
        echo = _format_state_echo_truthful(self.tracker)
        return inject_state_echo(raw_observation, echo)

    def before_step(
        self,
        *,
        raw_response: str,
        raw_extracted_action: str | None,
        canonical: bool,
        available_actions: Mapping[str, Any] | None = None,
        turn_index: int | None = None,
        max_turns: int | None = None,
    ) -> TurnDecision:
        dec = super().before_step(
            raw_response=raw_response,
            raw_extracted_action=raw_extracted_action,
            canonical=canonical,
            available_actions=available_actions,
            turn_index=turn_index,
            max_turns=max_turns,
        )
        if dec.intervention_category == "m5_soft_buy_reminder" and not dec.send_to_env:
            unselected = _format_unselected_truthful(self.tracker)
            msg = (
                f"[下单前提示] 当前商品仍有未点击选中的规格组: {json.dumps(unselected, ensure_ascii=False)}。"
                "注意：本系统不会默认自动选中任何规格（即使某规格组只有1个选项，未点击前也处于未选中状态）。"
                "请先点击下方对应规格按钮补选；仅当你明确确认不需要这些规格时，再再次执行 click[buy now]。"
            )
            echo = _format_state_echo_truthful(self.tracker)
            avail = available_actions if isinstance(available_actions, Mapping) else self._last_available_actions
            body = f"{msg}\n{echo}" if echo else msg
            fb = body + format_available_actions(avail or {"has_search_bar": False, "clickables": []})
            return TurnDecision(
                raw_model_response=dec.raw_model_response,
                raw_extracted_action=dec.raw_extracted_action,
                harness_intervention=dec.harness_intervention,
                executed_action=dec.executed_action,
                env_response_payload=dec.env_response_payload,
                send_to_env=False,
                local_feedback_observation=fb,
                terminate_status=dec.terminate_status,
                intervention_reason=dec.intervention_reason,
                tracker_state_snapshot=dec.tracker_state_snapshot,
                raw_action_class=dec.raw_action_class,
                intervention_category=dec.intervention_category,
            )
        return dec


def main() -> int:
    endpoint = "http://127.0.0.1:56102"
    model_path = "/Users/zzy/Desktop/Coding/shop-rl/wp6-local-models/qwen3-8b-e1-mlx-q8"
    out_dir = Path("/Users/zzy/Desktop/Coding/shop-rl/wp6-local-runs/wp6-g-e1-truthful-m3m5-probe10/eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    gen = GenerationConfig(
        do_sample=True,
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        min_p=0.0,
        max_new_tokens=512,
        max_context_tokens=32768,
        chat_template_kwargs={"enable_thinking": False},
    )
    policy = MLXQwenPolicy(model_path, generation=gen, enable_prefix_cache=True)

    # Run each task with its EXACT Smoke-32 episode_seed (1 + orig_manifest_idx) for apples-to-apples pairing!
    from training.eval import episode_seed, episode_summary, prompt_profile, seed_episode
    from training.rollout import AgentRollout

    episodes_path = out_dir / "episodes.jsonl"
    turns_path = out_dir / "turns.jsonl"
    responses_path = out_dir / "responses.jsonl"
    for p in (episodes_path, turns_path, responses_path):
        if p.exists():
            p.unlink()

    cfg = build_harness("v2_with_buy_remind").config
    results = []
    for orig_idx, tid in M5_TRIGGERED_TASKS:
        ep_seed = episode_seed(1, orig_idx)
        seed_episode(ep_seed)
        rollout = AgentRollout(
            policy=policy,
            env_factory=lambda: TeacherEnvClient(
                endpoint,
                expected_protocol_version="v2",
                expected_train_rng=rng_contract(1),
            ),
            scenario="single_persona",
            reward_alpha=1.0,
            max_action_steps=30,
            harness_factory=lambda: TruthfulWordingProbeHarness(config=cfg),
        )
        res = rollout.run(tid)
        row = episode_summary(res)
        row["manifest_index"] = orig_idx
        row["episode_seed"] = ep_seed
        prof = prompt_profile(policy, res.messages)
        if prof:
            row["full_trajectory_tokens"] = prof["rendered_input_tokens"]
            row["observation_header_tokens"] = prof["observation_header_tokens"]
        with open(episodes_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        with open(turns_path, "a", encoding="utf-8") as fh:
            for tr in res.turn_traces:
                fh.write(json.dumps({"task_id": tid, "manifest_index": orig_idx, "episode_seed": ep_seed, **tr}, ensure_ascii=False) + "\n")
        with open(responses_path, "a", encoding="utf-8") as fh:
            for idx_r, resp_txt in enumerate(res.visible_responses, 1):
                fh.write(json.dumps({"task_id": tid, "step": idx_r, "response": resp_txt}, ensure_ascii=False) + "\n")
        results.append(row)
        print(
            f"[WP6-G] S{orig_idx+1:02d} {tid} | status={row['status']:21s} | succ={int(row['reward_metrics']['r_succ'])} "
            f"opt={row['reward_metrics']['r_option']:.2f} | steps={row['steps']} gen={row['generation_count']} "
            f"inv={row['intervention_counts']} | opts={(row.get('terminal_purchase') or {}).get('purchased_options')}",
            flush=True,
        )

    ident = {
        "trace_provenance": "native",
        "experiment_id": "WP6-G_truthful_m3m5_wording_probe10",
        "diagnostic_only": True,
        "merge_into_formal_results": False,
        "harness": TruthfulWordingProbeHarness(config=cfg).identity().to_dict(),
        "model_path": model_path,
        "inference_backend": policy.runtime_metadata,
        "task_count": len(results),
        "task_ids": [t for _, t in M5_TRIGGERED_TASKS],
    }
    (out_dir / "eval_identity.json").write_text(json.dumps(ident, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    succ_n = sum(1 for r in results if r["reward_metrics"]["r_succ"] == 1.0)
    mean_opt = sum(r["reward_metrics"]["r_option"] for r in results) / len(results)
    summary = {
        "episodes": len(results),
        "success_count": succ_n,
        "r_succ": round(succ_n / len(results), 4),
        "r_option": round(mean_opt, 4),
        "total_local_interventions": sum(r["local_intervention_count"] for r in results),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("WP6-G SUMMARY:", json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
