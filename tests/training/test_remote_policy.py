import json

import httpx
import pytest

from training.policy import GenerationConfig
from training.remote_policy import OpenAICompatPolicy

FORMAL = GenerationConfig(do_sample=True, temperature=0.7, top_p=0.8, top_k=20, min_p=0.0)


def make_policy(prompt_tokens, completion_tokens=7, finish="stop", generation=FORMAL):
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append((request.url.path, body))
        if request.url.path == "/tokenize":
            return httpx.Response(200, json={"count": prompt_tokens})
        return httpx.Response(200, json={
            "choices": [{"message": {"content": " search[红色 T 恤] "}, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenAICompatPolicy("http://vllm:8000/", "qwen", generation, client=client), seen


def test_sends_formal_sampling_and_non_thinking_template():
    policy, seen = make_policy(1000)
    assert policy.generate([{"role": "user", "content": "hi"}]) == "search[红色 T 恤]"
    (tok_path, tok), (path, body) = seen
    assert tok_path == "/tokenize" and tok["chat_template_kwargs"] == {"enable_thinking": False}
    assert path == "/v1/chat/completions" and body["chat_template_kwargs"] == {"enable_thinking": False}
    assert (body["temperature"], body["top_p"], body["top_k"], body["min_p"], body["max_tokens"]) == (0.7, 0.8, 20, 0.0, 512)
    assert policy.last_usage == {"input_tokens": 1000, "generated_tokens": 7}
    assert policy.last_generation["eos_reached"] and not policy.last_generation["normal_generation_cap"]


def test_context_budget_matches_local_policy():
    policy, seen = make_policy(32768 - 100, completion_tokens=100, finish="length")
    policy.generate([{"role": "user", "content": "x"}])
    assert seen[1][1]["max_tokens"] == 100
    assert policy.last_generation["context_window_cap"] and not policy.last_generation["normal_generation_cap"]

    policy, seen = make_policy(32768)
    assert policy.generate([{"role": "user", "content": "x"}]) == ""
    assert len(seen) == 1 and policy.last_generation["context_limit"]


def test_normal_cap_when_full_budget_used():
    policy, _ = make_policy(10, completion_tokens=512, finish="length")
    policy.generate([{"role": "user", "content": "x"}])
    assert policy.last_generation["normal_generation_cap"] and not policy.last_generation["context_window_cap"]


def test_cli_requires_endpoint_and_name_and_rejects_adapter(tmp_path):
    from scripts import eval_policy
    common = ["--scenario", "single_persona", "--model-path", "m", "--manifest", "x.json",
              "--output-dir", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        eval_policy.parse_config(common + ["--policy-endpoint", "http://v:8000"])
    with pytest.raises(SystemExit):
        eval_policy.parse_config(common + ["--policy-endpoint", "http://v:8000", "--served-model", "q",
                                           "--adapter", "a"])
    config = eval_policy.parse_config(common + ["--policy-endpoint", "http://v:8000", "--served-model", "q"])
    assert config["served_model"] == "q"
    assert "policy_endpoint" not in eval_policy.parse_config(common)
