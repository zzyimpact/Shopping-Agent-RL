"""真实依赖和 tiny CPU Qwen；不开 GPU，不访问远程 ShopEnv。"""
import json
import os

import pytest

from tests.training.runtime import test_cpu_preflight as preflight

pytestmark = pytest.mark.skipif(os.environ.get("RUN_TRAINING_PREFLIGHT") != "1",
                                reason="需要已有独立训练依赖")


def test_real_instrumentation_rng_update_resume_parity(tmp_path, monkeypatch):
    import torch
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(str(preflight.MODEL), local_files_only=True, use_fast=True)
    monkeypatch.setattr(preflight, "report", lambda *args: None)
    runs = []
    for mode in (None, "wall", "cuda"):
        root = tmp_path / (mode or "off")
        result = preflight._check_grpo_update_resume(tokenizer, root, monkeypatch,
                                                     mode=mode, scenario="single_persona")
        rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines()]
        if mode is None:
            assert all("performance" not in row for row in rows)
        else:
            updates = [row["performance"] for row in rows if row["event"] == "update"]
            rollouts = [row["performance"] for row in rows if row["event"] == "rollout"]
            assert len(updates) == len(rollouts) == 2
            for perf, rollout in zip(updates, rollouts):
                assert perf["performance_protocol_version"] == "grpo-p0-v1"
                assert perf["cuda_stream_elapsed_s"] == {} and perf["memory"] == {}
                for name in ("prepare_inputs_inclusive", "forward_logprob_entropy", "model_forward",
                             "loss_inclusive", "backward", "optimizer_step", "model_generate",
                             "transition_scores", "generated_ids_to_host", "transition_scores_to_host", "tokenizer_decode"):
                    assert isinstance(perf["cpu_wall_s"][name], float) and perf["cpu_wall_s"][name] >= 0
                assert len(perf["completion_microbatch_shapes"]) == 4
                assert len(perf["model_output_logits"]) == 4
                for logits in perf["model_output_logits"]:
                    b, n, v = logits["shape"]
                    assert b == 1 and v == len(tokenizer)
                    assert logits["elements_calculated"] == b * n * v
                    assert logits["bytes_calculated"] == b * n * v * 4
                assert all(v >= 0 for v in perf["residual_cpu_wall_s_calculated"].values())
                assert rollout["completion_positions"] == rollout["sampled_policy_positions"] + rollout["environment_positions"]
                assert perf["padded_completion_positions_calculated"] >= rollout["completion_positions"]
                assert 0 < rollout["sampled_token_density"] < 1
            assert len([r for r in rows if r["event"] == "performance_checkpoint"]) == 2
        runs.append(result)
    baseline = runs[0]
    for profiled in runs[1:]:
        assert torch.equal(baseline["rng"], profiled["rng"])
        for key in ("batches", "rewards", "loss_checks", "final_hash"):
            assert baseline[key] == profiled[key]
