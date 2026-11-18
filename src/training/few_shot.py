"""少样本提示基线：在系统提示后附加训练集中的成功示范，不训练模型。

示范只来自已冻结的 SFT 训练数据（train.jsonl，已做画像脱敏、且只含 TRAIN
任务）。为节省上下文，示范只保留初始页面和智能体每一步的 Thought/Action，
中间页面观察省略。评测时会断言示范任务与被评测任务不相交。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from rollout.prompt import assert_no_evaluator_leakage

FEW_SHOT_FORMAT_VERSION = "few-shot-compact-v1"
PERSONA_MARKER = "\n用户的个人文档是："
HEADER = ("\n\n以下是若干个已成功完成的购物示例（来自训练集，与当前任务无关），"
          "供你参考操作格式和购物策略。示例中省略了中间页面的观察结果。")


def _rank(seed: int, task_id: str) -> str:
    return hashlib.sha256(f"{seed}:{task_id}".encode()).hexdigest()


def render_demonstration(index: int, messages: Sequence[Mapping[str, str]], *,
                         max_observation_chars: int) -> str:
    system = messages[0]["content"]
    persona = system.rsplit(PERSONA_MARKER, 1)[1] if PERSONA_MARKER in system else None
    first_observation = messages[1]["content"]
    if len(first_observation) > max_observation_chars:
        first_observation = first_observation[:max_observation_chars] + "……（截断）"
    steps = [m["content"].strip() for m in messages if m["role"] == "assistant"]
    parts = [f"\n\n### 示例 {index}"]
    if persona is not None:
        parts.append("用户的个人文档是：" + persona)
    parts.append("初始页面：\n" + first_observation)
    parts += [f"第 {n} 步：\n{text}" for n, text in enumerate(steps, 1)]
    return "\n".join(parts)


def select_demonstrations(train_jsonl: str | Path, *, k: int, seed: int,
                          exclude_task_ids: Iterable[str] = (),
                          max_chars_per_demo: int = 6000,
                          max_observation_chars: int = 1500) -> list[dict[str, Any]]:
    """按 sha256(seed:task_id) 排序，取前 k 个长度不超限的示范，结果确定可复现。"""
    if k <= 0:
        raise ValueError("few-shot k must be positive")
    excluded = set(map(str, exclude_task_ids))
    rows = [json.loads(line) for line in Path(train_jsonl).read_text(encoding="utf-8").splitlines() if line.strip()]
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in sorted(rows, key=lambda r: _rank(seed, str(r["task_id"]))):
        task_id = str(row["task_id"])
        if task_id in excluded or task_id in seen:
            continue
        messages = row["messages"]
        assert_no_evaluator_leakage(messages)
        text = render_demonstration(len(chosen) + 1, messages, max_observation_chars=max_observation_chars)
        if len(text) > max_chars_per_demo:
            continue
        chosen.append({"task_id": task_id, "accepted_id": str(row.get("accepted_id", "")), "text": text})
        seen.add(task_id)
        if len(chosen) == k:
            return chosen
    raise ValueError(f"only {len(chosen)} demonstrations fit the length limit; need {k}")


def demonstration_block(demos: Sequence[Mapping[str, Any]]) -> str:
    return HEADER + "".join(d["text"] for d in demos)


class FewShotPolicy:
    """包装 QwenPolicy：生成前把示范附加到 system 消息末尾，其余行为不变。"""

    def __init__(self, policy: Any, demos: Sequence[Mapping[str, Any]]):
        self._policy = policy
        self.block = demonstration_block(demos)
        self.demo_task_ids = [d["task_id"] for d in demos]

    def inject(self, messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
        result = [dict(m) for m in messages]
        if not result or result[0]["role"] != "system":
            raise ValueError("few-shot injection requires a leading system message")
        result[0]["content"] += self.block
        return result

    def generate(self, messages):
        return self._policy.generate(self.inject(messages))

    def __getattr__(self, name):
        return getattr(self._policy, name)
