from tools.handoff import (append_only_edits, artifact_files, code_growth, frozen_edits,
                           number_changes, SECRET)


def diff(path, *lines, new=False):
    head = [f"diff --git a/{path} b/{path}"] + (["new file mode 100644"] if new else []) + [
        f"--- a/{path}", f"+++ b/{path}", "@@ -1 +1 @@"]
    return "\n".join(head + list(lines))


def test_frozen_tokens_only_count_in_code_config_and_design():
    assert frozen_edits(diff("scripts/eval_policy.py", '-    "single": "aaa",', '+FIXED_IDS_HASH = {}'))
    assert frozen_edits(diff("DESIGN.md", "-## 3.4 Max action `[FROZEN]`"))
    assert frozen_edits(diff("configs/training/eval_formal.yaml", "+seed: 2"))
    # 文档里提到这些词不算改动合同。
    assert not frozen_edits(diff("collab/README.md", "+不改 `[FROZEN]` 与 FIXED_IDS_HASH"))
    assert not frozen_edits(diff("scripts/eval_policy.py", "+    parser.add_argument('--x')"))


def test_experiment_records_are_append_only():
    assert append_only_edits(diff("experiments/deviations.md", "-freezes 2668", "+freezes 2659"))
    assert not append_only_edits(diff("experiments/deviations.md", "+# New section"))
    assert append_only_edits(diff("experiments/datasets/single_persona_budgeted_v1.json", '+  "note": "x"'))
    assert not append_only_edits(diff("experiments/datasets/v2.json", '+{}', new=True))


def test_artifacts_secrets_numbers_and_growth():
    assert artifact_files(diff("runs/x/eval/summary.json", "+{}", new=True))
    assert artifact_files(diff("adapter_model.safetensors", "+x", new=True))
    assert not artifact_files(diff("src/data/loader.py", "+x"))
    # 拼接构造，避免测试文件本身被 --verify 的密钥扫描命中。
    assert SECRET.search("+api_key = '" + "sk-ant-" + "x" * 20 + "'")
    assert SECRET.search("+密" + "码：" + "fake-" + "pw1234")
    assert number_changes(diff("docs/PLAN.md", "-Rsucc 0.281", "+Rsucc 0.291")) == {
        "docs/PLAN.md": (["0.281"], ["0.291"])}
    growth = code_growth(diff("src/x.py", "+a = 1", "+try:", "+    pass", "+except Exception as exc:", "+# 注释"))
    assert growth == {"net_lines": 4, "broad_excepts": 1}
    assert code_growth(diff("tests/test_x.py", "+a = 1")) == {"net_lines": 0, "broad_excepts": 0}
