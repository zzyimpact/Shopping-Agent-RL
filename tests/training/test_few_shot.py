import json

import pytest

from training.few_shot import FewShotPolicy, select_demonstrations


def conversation(task_id, steps=2, persona=True):
    system = "系统提示" + ('\n用户的个人文档是：{"偏好": "简约"}' if persona else "")
    messages = [{"role": "system", "content": system}, {"role": "user", "content": f"初始页面 {task_id}"}]
    for n in range(steps):
        messages += [{"role": "assistant", "content": f"Thought: t{n}\nAction: click[{n}]"},
                     {"role": "user", "content": "中间页面" * 50}]
    return {"accepted_id": "a" + task_id, "task_id": task_id, "messages": messages[:-1]}


@pytest.fixture
def train_jsonl(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [conversation(str(i)) for i in range(10)] + [conversation("long", steps=200)]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    return path


def test_selection_is_deterministic_and_excludes_eval_tasks(train_jsonl):
    first = select_demonstrations(train_jsonl, k=3, seed=1)
    assert [d["task_id"] for d in first] == [d["task_id"] for d in select_demonstrations(train_jsonl, k=3, seed=1)]
    excluded = select_demonstrations(train_jsonl, k=3, seed=1, exclude_task_ids=[first[0]["task_id"]])
    assert first[0]["task_id"] not in {d["task_id"] for d in excluded}
    assert "long" not in {d["task_id"] for d in select_demonstrations(train_jsonl, k=10, seed=1)}


def test_demo_keeps_persona_and_actions_but_drops_intermediate_pages(train_jsonl):
    text = select_demonstrations(train_jsonl, k=1, seed=1)[0]["text"]
    assert '"偏好": "简约"' in text and "Action: click[1]" in text
    assert "中间页面" not in text


def test_too_few_demonstrations_fail(train_jsonl):
    with pytest.raises(ValueError, match="only"):
        select_demonstrations(train_jsonl, k=11, seed=1)


def test_policy_wrapper_injects_into_system_only(train_jsonl):
    class Inner:
        tokenizer = "tok"

        def generate(self, messages):
            self.seen = messages
            return "Thought: x\nAction: click[a]"

    inner = Inner()
    policy = FewShotPolicy(inner, select_demonstrations(train_jsonl, k=2, seed=1))
    original = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    policy.generate(original)
    assert inner.seen[0]["content"].startswith("S\n\n以下是若干个已成功完成的购物示例")
    assert inner.seen[1] == original[1] and original[0]["content"] == "S"
    assert policy.tokenizer == "tok"


def test_cli_requires_both_few_shot_flags_and_rejects_adapter(tmp_path):
    from scripts import eval_policy
    common = ["--scenario", "single_persona", "--model-path", "m", "--manifest", "x.json",
              "--output-dir", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        eval_policy.parse_config(common + ["--few-shot-k", "2"])
    with pytest.raises(SystemExit):
        eval_policy.parse_config(common + ["--few-shot-k", "2", "--few-shot-data", "t", "--adapter", "a"])
    config = eval_policy.parse_config(common + ["--few-shot-k", "2", "--few-shot-data", "t"])
    assert config["few_shot_seed"] == 1 and config["few_shot_format"] == "few-shot-compact-v1"
    assert "few_shot_k" not in eval_policy.parse_config(common)
