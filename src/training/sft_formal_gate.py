"""CPU-only gate for the admitted ORIGINAL_FULL_32K contract.

The legacy PASS report has no corpus count/exclusion fields. Those are proven
by the exact frozen corpus and full training manifest, not invented in the report.
"""
from __future__ import annotations

import json
import math
import importlib.metadata
from pathlib import Path

from training.runtime import sha256_file
from training.sft_runtime_contract import (
    DATASET_COUNT, DATASET_SHA256, DATASET_VERSION, SANITIZER_VERSION,
    candidate_for_cap, formal_total_updates, load_json, PINNED, MODEL_METADATA_SHA256,
)

FULL_TRAIN_SELECTION_SHA256 = 'ef3d8afa38f551732af3f1da3e33efc26e9c58f5444a8339cfac6f3bd8a6a497'
# T-005 数据量消融：scripts/make_sft_subsets.py 生成的嵌套子集，位于 <冻结数据集>/subsets/<版本>/。
SUBSET_FRACTIONS = {0.25, 0.5}
SUBSET_STRATEGY = 'category-stratified-nested-sha256-v1'


def require(ok, reason):
    if not ok:
        raise ValueError('ORIGINAL_FULL_32K: ' + reason)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_admission(report, updates):
    candidate = candidate_for_cap(32768)
    for key, expected in {
        'status': 'PASS', 'run_mode': 'bounded_admission',
        'dataset_version': DATASET_VERSION, 'dataset_sha256': DATASET_SHA256,
        'sanitizer_version': SANITIZER_VERSION, 'context_cap': 32768,
        'view_sha256': None, 'selection_sha256': candidate['selection_sha256'],
        'attention_backend': 'sdpa',
    }.items():
        require(key in report and report[key] == expected, 'admission ' + key)
    # Legacy schema omissions are supplied by separately verified frozen files.
    for key, expected in {'scenario': 'single_persona', 'frozen_count': DATASET_COUNT,
                          'eligible_count': DATASET_COUNT, 'trajectory_truncation': False,
                          'whole_example_context_exclusion': 'none'}.items():
        require(key not in report or report[key] == expected, 'admission ' + key)
    for package, expected in PINNED.items():
        actual = report.get("dependencies", {}).get(package, "")
        require((actual.split("+", 1)[0] if package == "torch" else actual) == expected,
                "admission dependency " + package)
    runtime = report.get('candidate_runtime', {})
    for key, expected in {'microbatch': 1, 'gradient_accumulation': 32, 'effective_batch': 32,
                          'max_length': 32768, 'formal_total_updates': updates}.items():
        require(runtime.get(key) == expected, 'runtime ' + key)
    state = report.get('training_state_after_explicit_train', {})
    for key in ['forward_object_training', 'trainer_model_training', 'base_model_training',
                'decoder_layer0_training', 'decoder_last_training',
                'decoder_layer0_gradient_checkpointing', 'decoder_last_gradient_checkpointing']:
        require(state.get(key) is True, key)
    require(state.get('all_decoder_layers_training_unique_values') == [True], 'decoder training')
    require(state.get('all_decoder_layers_gc_unique_values') == [True], 'decoder GC')
    require(state.get('model_config_use_cache') is False, 'use_cache')
    a = report.get('phase_a', {})
    for key, expected in {'status': 'PASS', 'accepted_id': candidate['phase_a_accepted_id'],
                          'task_id': candidate['phase_a_task_id'], 'model_input_tokens': 29430,
                          'total_tokens': 29741, 'supervised_tokens': 2496}.items():
        require(a.get(key) == expected, 'phase A ' + key)
    b = report.get('phase_b', [])
    require(isinstance(b, list) and len(b) == 3, 'phase B')
    for row in [a, *b]:
        require(row.get('grad_finite') is True and finite(row.get('loss')), 'phase A/B finite')
        require(finite(row.get('backward_seconds')) and row['backward_seconds'] > 0, 'backward')
    c = report.get('phase_c', {})
    for key, expected in {'examples_processed': 32, 'optimizer_step': 1, 'effective_batch': 32,
                          'lora_changed': True, 'grad_finite': True, 'loss_finite': True,
                          'scheduler_horizon_updates': updates}.items():
        require(c.get(key) == expected, 'phase C ' + key)
    require(finite(c.get('loss')) and finite(c.get('grad_norm')), 'phase C finite')
    hashes = [c.get('lora_sha256_before'), c.get('lora_sha256_after')]
    require(all(isinstance(h, str) and len(h) == 64 for h in hashes) and hashes[0] != hashes[1], 'LoRA hashes')
    provenance = report.get('runtime_model_provenance', {})
    require(provenance.get('requested_dtype') == 'torch.bfloat16', 'dtype')
    require(provenance.get('requested_attention_backend') == 'sdpa' and
            provenance.get('model_config_attention_backend') == 'sdpa', 'attention')
    lora = provenance.get('runtime_lora_config', {}).get('default', {})
    require((lora.get('r'), lora.get('lora_alpha'), lora.get('lora_dropout')) == (8, 16, 0.0), 'LoRA')
    require(set(lora.get('target_modules', [])) == {'q_proj', 'k_proj', 'v_proj', 'o_proj'}, 'LoRA targets')


def validate_formal_32k(config, context_cap, sft_view, admission_path):
    require(context_cap == 32768 and not sft_view, 'only full 32K; no reduced view')
    require(bool(admission_path), 'admission artifact required')
    require(config['scenario'] == 'single_persona', 'scenario')
    for key, expected in {'trajectory_truncation': False,
                          'whole_example_context_exclusion': 'none'}.items():
        require(key not in config or config[key] == expected, 'formal ' + key)
    sft = config['sft']
    for key, expected in {'num_train_epochs': 4, 'learning_rate': 1e-5,
                          'effective_batch_size': 32, 'per_device_train_batch_size': 1,
                          'gradient_accumulation_steps': 32, 'max_length': 32768,
                          'lora_r': 8, 'lora_alpha': 16, 'lora_dropout': 0.0,
                          'gradient_checkpointing': True}.items():
        require(sft.get(key) == expected, 'formal config ' + key)
    require(set(sft.get('target_modules', [])) == {'q_proj', 'k_proj', 'v_proj', 'o_proj'}, 'formal LoRA targets')
    require(not config.get('tokenizer_path') or Path(config['tokenizer_path']).resolve() ==
            Path(config['model_path']).resolve(), 'separate tokenizer not admitted')
    selection_path = Path(config['selection_manifest'])
    selected = load_json(selection_path)
    subset = sha256_file(selection_path) != FULL_TRAIN_SELECTION_SHA256
    dataset = frozen_dataset_dir(selection_path)
    if subset:
        require(selection_path.parent.parent.name == 'subsets', 'full training selection hash')
        validate_subset(selected, dataset)
    else:
        require(len(selected['artifacts']) == DATASET_COUNT, 'full training count')
    manifest = load_json(dataset / 'manifest.json')
    for key, expected in {'dataset_version': DATASET_VERSION, 'scenario': 'single_persona',
                          'frozen_count': DATASET_COUNT, 'dataset_content_sha256': DATASET_SHA256,
                          'persona_sanitizer_version': SANITIZER_VERSION}.items():
        require(manifest.get(key) == expected, 'frozen ' + key)
    require(sha256_file(dataset / 'train.jsonl') == DATASET_SHA256, 'frozen content hash')
    require(sha256_file(config['train_task_manifest']) == manifest['train_manifest_sha256'], 'TRAIN split')
    updates = formal_total_updates(DATASET_COUNT, sft['effective_batch_size'], int(sft['num_train_epochs']))
    require(updates == candidate_for_cap(32768)['formal_total_updates'], 'update horizon')
    report = load_json(admission_path)
    validate_admission(report, updates)  # 准入证明的是 32K 最长样本的显存与训练状态，子集沿用全量的报告
    contract = {'name': 'ORIGINAL_FULL_32K', 'context_cap': 32768, 'eligible_count': DATASET_COUNT,
                'dataset_version': DATASET_VERSION, 'dataset_sha256': DATASET_SHA256,
                'selection_sha256': candidate_for_cap(32768)['selection_sha256'],
                'full_training_selection_sha256': FULL_TRAIN_SELECTION_SHA256,
                'trajectory_truncation': False, 'whole_example_context_exclusion': 'none',
                'formal_total_updates': updates, 'admission_report_sha256': sha256_file(admission_path)}
    if subset:
        count = len(selected['artifacts'])
        contract.update(name=f"ORIGINAL_FULL_32K_{selected['dataset_version'].rsplit('-', 1)[1].upper()}",
                        eligible_count=count, subset_dataset_version=selected['dataset_version'],
                        subset_fraction=selected['subset_fraction'], subset_seed=selected['subset_seed'],
                        subset_selection_sha256=sha256_file(selection_path),
                        formal_total_updates=formal_total_updates(count, sft['effective_batch_size'],
                                                                  int(sft['num_train_epochs'])),
                        admission_total_updates=updates)
    return contract


def frozen_dataset_dir(selection_path):
    """全量清单在冻结数据集目录；子集在 <冻结数据集>/subsets/<版本>/。"""
    parent = Path(selection_path).parent
    return parent.parent.parent if parent.parent.name == 'subsets' else parent


def validate_subset(selected, dataset):
    """子集必须是 make_sft_subsets.py 从冻结全量清单生成的：字段一致、条目逐一取自全量、数量为四舍五入。"""
    full_path = dataset / 'selection_manifest.json'
    require(sha256_file(full_path) == FULL_TRAIN_SELECTION_SHA256, 'full training selection hash')
    full = load_json(full_path)
    fraction = selected.get('subset_fraction')
    require(fraction in SUBSET_FRACTIONS and selected.get('subset_seed') == 1
            and selected.get('subset_strategy') == SUBSET_STRATEGY
            and selected.get('parent_dataset_version') == DATASET_VERSION
            and selected.get('dataset_version') == f'{DATASET_VERSION}-frac{round(fraction * 100):03d}',
            'subset identity')
    require({k: v for k, v in full.items() if k not in ('artifacts', 'dataset_version')} ==
            {k: v for k, v in selected.items() if k not in ('artifacts', 'dataset_version', 'parent_dataset_version',
                                                            'subset_fraction', 'subset_seed', 'subset_strategy',
                                                            'category_counts')}, 'subset header')
    artifacts = selected['artifacts']
    pool = {json.dumps(a, sort_keys=True) for a in full['artifacts']}
    keys = [json.dumps(a, sort_keys=True) for a in artifacts]
    require(len(set(keys)) == len(keys) and set(keys) <= pool, 'subset artifacts from full selection')
    require(len(artifacts) == round(DATASET_COUNT * fraction), 'subset count')


def validate_runtime_files(config):
    """Read package metadata and small local model files; never import CUDA."""
    for package, expected in PINNED.items():
        actual = importlib.metadata.version(package)
        require((actual.split("+", 1)[0] if package == "torch" else actual) == expected,
                "installed dependency " + package)
    for name, expected in MODEL_METADATA_SHA256.items():
        require(sha256_file(Path(config["model_path"]) / name) == expected, "model/tokenizer " + name)
