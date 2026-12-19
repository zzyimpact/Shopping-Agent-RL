"""Stage A3.2 WP-A3.2.0 unit tests: warmup_ratio config exposure & environment-state action taxonomy."""

from __future__ import annotations

import sys
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts/phase2"))

from analysis.sft_v2_action_taxonomy import classify_record_turns, summarize_records_action_taxonomy
from training.sft_v2 import SFTV2ConfigSpec
import train_sft_v2


def test_warmup_ratio_default_and_validation(tmp_path: Path):
    args_default = train_sft_v2.parse_args([
        "--master-pool", "p.jsonl",
        "--selection-manifest", "m.json",
        "--tokenizer-path", "/models/qwen",
        "--output-dir", str(tmp_path),
        "--dry-run",
    ])
    assert args_default.warmup_ratio == 0.0

    args_custom = train_sft_v2.parse_args([
        "--master-pool", "p.jsonl",
        "--selection-manifest", "m.json",
        "--tokenizer-path", "/models/qwen",
        "--output-dir", str(tmp_path),
        "--warmup-ratio", "0.05",
        "--dry-run",
    ])
    assert args_custom.warmup_ratio == 0.05

    spec = SFTV2ConfigSpec(
        output_dir=tmp_path,
        effective_batch_size=8,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        warmup_ratio=0.05,
    )
    spec.validate()

    for bad in (-0.01, 1.0, 1.5):
        with pytest.raises(ValueError, match="warmup_ratio"):
            SFTV2ConfigSpec(
                output_dir=tmp_path,
                effective_batch_size=8,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=8,
                warmup_ratio=bad,
            ).validate()


def test_action_taxonomy_distinguishes_wrong_item_exit_subpage_and_numeric_option():
    rec = {
        "record_id": "test_rec_1",
        "task_id": "222222222222",
        "data_origin": "teacher_delta",
        "turn_loss_mask": [False, False, True, True, True, True, True, True],
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Instruction: buy shoes\n\n搜索功能是否可用: True\n\n可点击的按钮: []"},
            {"role": "assistant", "content": "Thought: search\nAction: search[shoes]"},
            {
                "role": "user",
                "content": 'Page 1 (Total results: 20) [SEP] 111111111111 [SEP] Wrong [SEP] 222222222222 [SEP] Right\n\n搜索功能是否可用: False\n\n可点击的按钮: ["back to search", "next >", "111111111111", "222222222222"]',
            },
            {"role": "assistant", "content": "Thought: click wrong\nAction: click[111111111111]"},
            {
                "role": "user",
                "content": 'Wrong item [商品状态] 未选\n\n搜索功能是否可用: False\n\n可点击的按钮: ["< prev", "back to search", "features", "buy now"]',
            },
            {"role": "assistant", "content": "Thought: wrong item -> exit\nAction: click[< prev]"},
            {
                "role": "user",
                "content": 'Page 1 (Total results: 20) [SEP] 111111111111 [SEP] Wrong [SEP] 222222222222 [SEP] Right\n\n搜索功能是否可用: False\n\n可点击的按钮: ["back to search", "next >", "111111111111", "222222222222"]',
            },
            {"role": "assistant", "content": "Thought: pick right\nAction: click[222222222222]"},
            {
                "role": "user",
                "content": 'Right item [商品状态] 尺码: 未选\n\n搜索功能是否可用: False\n\n可点击的按钮: ["< prev", "features", "37", "buy now"]',
            },
            {"role": "assistant", "content": "Thought: check features\nAction: click[features]"},
            {
                "role": "user",
                "content": 'Instruction: [SEP] < Prev [SEP] cotton\n\n搜索功能是否可用: False\n\n可点击的按钮: ["back to search", "< prev"]',
            },
            {"role": "assistant", "content": "Thought: back from subpage\nAction: click[< prev]"},
            {
                "role": "user",
                "content": 'Right item [商品状态] 尺码: 未选\n\n搜索功能是否可用: False\n\n可点击的按钮: ["< prev", "features", "37", "buy now"]',
            },
            {"role": "assistant", "content": "Thought: numeric size option 37\nAction: click[37]"},
            {
                "role": "user",
                "content": 'Right item [商品状态] 尺码: 37\n\n搜索功能是否可用: False\n\n可点击的按钮: ["< prev", "features", "37", "buy now"]',
            },
            {"role": "assistant", "content": "Thought: buy\nAction: click[buy now]"},
        ],
    }
    turns = classify_record_turns(rec)
    classes = [t["action_class"] for t in turns]
    assert classes == [
        "query_initial_search",
        "list_initial_selection",
        "exit_mismatched_item_to_list",
        "list_reselection_after_exit",
        "subpage_inspection_click",
        "return_from_subpage_to_detail",
        "option_selection",
        "purchase_closure",
    ]
    assert turns[3]["clicked_item_rank"] == 2
    assert turns[3]["clicked_is_target"] is True
    summ = summarize_records_action_taxonomy([rec])
    assert summ["supervised_by_action_class"]["exit_mismatched_item_to_list"]["count"] == 1
    assert summ["supervised_by_action_class"]["return_from_subpage_to_detail"]["count"] == 1
    assert summ["supervised_by_action_class"]["option_selection"]["count"] == 1
