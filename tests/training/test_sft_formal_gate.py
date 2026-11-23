"""CPU contract tests. Synthetic PASS fixtures are not GPU proof."""
import json
from pathlib import Path

import pytest

from scripts.train_sft import parse_config
from training.sft_formal_gate import validate_admission, validate_formal_32k
from training.runtime import load_config
from training.sft_runtime_contract import DATASET_SHA256, DATASET_VERSION, candidate_for_cap, PINNED

ROOT = Path(__file__).parents[2]
DATA = ROOT / 'data/sft_frozen/single_persona_budgeted_v1'


@pytest.fixture
def report():
    c = candidate_for_cap(32768)
    state = {k: True for k in ['forward_object_training', 'trainer_model_training',
                              'base_model_training', 'decoder_layer0_training', 'decoder_last_training',
                              'decoder_layer0_gradient_checkpointing', 'decoder_last_gradient_checkpointing']}
    state.update(all_decoder_layers_training_unique_values=[True],
                 all_decoder_layers_gc_unique_values=[True], model_config_use_cache=False)
    return dict(dependencies=dict(PINNED), status='PASS', run_mode='bounded_admission', dataset_version=DATASET_VERSION,
                dataset_sha256=DATASET_SHA256, sanitizer_version='persona-policy-sanitizer-v1',
                context_cap=32768, view_sha256=None, selection_sha256=c['selection_sha256'],
                attention_backend='sdpa',
                candidate_runtime=dict(microbatch=1, gradient_accumulation=32, effective_batch=32,
                                       max_length=32768, formal_total_updates=336),
                training_state_after_explicit_train=state,
                phase_a=dict(status='PASS', accepted_id=c['phase_a_accepted_id'], task_id=c['phase_a_task_id'],
                             model_input_tokens=29430, total_tokens=29741, supervised_tokens=2496,
                             loss=1.8, grad_finite=True, backward_seconds=6),
                phase_b=[dict(loss=2.0, grad_finite=True, backward_seconds=1) for _ in range(3)],
                phase_c=dict(examples_processed=32, optimizer_step=1, effective_batch=32,
                             lora_changed=True, grad_finite=True, loss_finite=True,
                             scheduler_horizon_updates=336, loss=2., grad_norm=1.,
                             lora_sha256_before='a'*64, lora_sha256_after='b'*64),
                runtime_model_provenance=dict(requested_dtype='torch.bfloat16',
                    requested_attention_backend='sdpa', model_config_attention_backend='sdpa',
                    runtime_lora_config={'default': dict(r=8, lora_alpha=16, lora_dropout=0.,
                        target_modules=['q_proj','k_proj','v_proj','o_proj'])}))


@pytest.fixture
def contract(tmp_path, report):
    artifact=tmp_path/'admission.json'; artifact.write_text(json.dumps(report))
    train_manifest = ROOT/'.cache/teacher_manifests/train_single_persona.json'
    if not train_manifest.is_file():
        train_manifest = Path('/root/data/shopsim/manifests/train_single_persona.json')
    config=load_config(ROOT/'configs/experiments/single_persona_sft.yaml')
    config.update(selection_manifest=str(DATA/'selection_manifest.json'), model_path='/model',
                  accepted_root=str(ROOT/'data/teacher_raw/single_persona/formal-20260909T035508Z-17af7151/accepted'),
                  train_task_manifest=str(train_manifest),
                  output_dir=str(tmp_path/'run'))
    return config, artifact


def test_valid_full_contract_and_cli_accept(contract):
    config, artifact=contract
    result=validate_formal_32k(config,32768,None,artifact)
    assert result['eligible_count']==2659 and result['formal_total_updates']==336
    args=['--config',str(ROOT/'configs/experiments/single_persona_sft.yaml'),
          '--context-cap','32768','--gpu-admission-report',str(artifact)]
    for key in ['model_path','selection_manifest','accepted_root','train_task_manifest','output_dir']:
        args.extend(['--'+key.replace('_','-'),config[key]])
    parsed,spec,resume=parse_config(args)
    assert parsed['sft_runtime_contract']==result and spec.max_length==32768 and resume is None


@pytest.mark.parametrize('key,value', [('status','FAIL'),('status','DIAGNOSTIC_PHASE_A_PASS'),
    ('context_cap',16384),('dataset_sha256','wrong'),('selection_sha256','wrong'),
    ('frozen_count',2643),('eligible_count',2629),('trajectory_truncation',True),
    ('whole_example_context_exclusion','whole_example'),('view_sha256','reduced')])
def test_report_drift_rejected(report,key,value):
    report[key]=value
    with pytest.raises(ValueError): validate_admission(report,336)


@pytest.mark.parametrize('section,key,value',[
 ('phase_c','optimizer_step',0),('phase_c','loss',float('nan')),('phase_c','lora_changed',False),
 ('phase_a','model_input_tokens',12282),('phase_a','grad_finite',False),
 ('training_state_after_explicit_train','all_decoder_layers_gc_unique_values',[False]),
 ('candidate_runtime','formal_total_updates',332)])
def test_incomplete_proof_rejected(report,section,key,value):
    report[section][key]=value
    with pytest.raises(ValueError): validate_admission(report,336)


def test_missing_artifact_rejected(contract):
    config,artifact=contract
    with pytest.raises(ValueError): validate_formal_32k(config,32768,None,None)
    artifact.unlink()
    with pytest.raises(OSError): validate_formal_32k(config,32768,None,artifact)


@pytest.mark.parametrize('cap',[16384,12288])
def test_reduced_inputs_rejected(contract,cap):
    config,artifact=contract
    with pytest.raises(ValueError): validate_formal_32k(config,cap,None,artifact)
    view=ROOT/f'configs/sft_views/single_persona_budgeted_v1_{cap//1024}k.json'
    with pytest.raises(ValueError): validate_formal_32k(config,32768,str(view),artifact)
    config['selection_manifest']=str(view)
    with pytest.raises(ValueError): validate_formal_32k(config,32768,None,artifact)
    config['selection_manifest']=str(ROOT/f'configs/admission/single_persona_sft_gpu_admission_selection_{cap//1024}k.json')
    with pytest.raises(ValueError): validate_formal_32k(config,32768,None,artifact)


@pytest.mark.parametrize('key,value',[('num_train_epochs',3),('effective_batch_size',16),
 ('max_length',12288),('gradient_checkpointing',False),('lora_r',16),('learning_rate',2e-5)])
def test_config_drift_rejected(contract,key,value):
    config,artifact=contract; config['sft'][key]=value
    with pytest.raises(ValueError): validate_formal_32k(config,32768,None,artifact)


@pytest.mark.parametrize('key,value',[('frozen_count',2643),('dataset_content_sha256','wrong'),
                                     ('persona_sanitizer_version','wrong')])
def test_frozen_manifest_drift_rejected(contract,tmp_path,key,value):
    config,artifact=contract
    data=tmp_path/'frozen'; data.mkdir()
    for name in ['selection_manifest.json','train.jsonl']:
        (data/name).symlink_to(DATA/name)
    manifest=json.loads((DATA/'manifest.json').read_text());manifest[key]=value
    (data/'manifest.json').write_text(json.dumps(manifest))
    config['selection_manifest']=str(data/'selection_manifest.json')
    with pytest.raises(ValueError): validate_formal_32k(config,32768,None,artifact)


def test_wrong_dataset_content_rejected(contract,tmp_path):
    config,artifact=contract
    data=tmp_path/'frozen';data.mkdir()
    for name in ['selection_manifest.json','manifest.json']:
        (data/name).symlink_to(DATA/name)
    (data/'train.jsonl').write_text('{}\n')
    config['selection_manifest']=str(data/'selection_manifest.json')
    with pytest.raises(ValueError,match='content hash'):
        validate_formal_32k(config,32768,None,artifact)


def test_actual_full_projection_equals_frozen_corpus(contract):
    from training.sft_data import load_selected_examples
    config,_=contract
    examples=load_selected_examples(config['selection_manifest'],
                                    accepted_root=config['accepted_root'],scenario='single_persona')
    with (DATA/'train.jsonl').open() as handle:
        frozen=[json.loads(line) for line in handle]
    assert len(examples)==2659
    assert [dict(accepted_id=e.accepted_id,task_id=e.task_id,messages=e.messages)
            for e in examples]==frozen


def test_installed_metadata_check_is_cpu_only(contract,monkeypatch):
    import training.sft_formal_gate as gate
    config,_=contract
    monkeypatch.setattr(gate.importlib.metadata,'version',lambda name: PINNED[name])
    monkeypatch.setattr(gate,'sha256_file',lambda path: gate.MODEL_METADATA_SHA256[Path(path).name])
    gate.validate_runtime_files(config)
    monkeypatch.setattr(gate.importlib.metadata,'version',lambda name: 'wrong')
    with pytest.raises(ValueError,match='dependency'): gate.validate_runtime_files(config)


def _subsets(tmp_path, config):
    import subprocess, sys
    data = tmp_path/'frozen'; data.mkdir()
    for name in ['selection_manifest.json', 'manifest.json', 'train.jsonl']:
        (data/name).symlink_to(DATA/name)
    subprocess.run([sys.executable, str(ROOT/'scripts/make_sft_subsets.py'), '--selection-manifest',
                    str(data/'selection_manifest.json'), '--train-task-manifest', config['train_task_manifest'],
                    '--fractions', '0.25', '0.5', '--seed', '1', '--output-dir', str(data/'subsets')],
                   check=True, capture_output=True)
    return data


@pytest.mark.parametrize('frac,count,updates', [('frac025', 665, 84), ('frac050', 1330, 168)])
def test_subset_contract_accepts_generated_subsets(contract, tmp_path, frac, count, updates):
    config, artifact = contract
    data = _subsets(tmp_path, config)
    config['selection_manifest'] = str(data/f'subsets/{DATASET_VERSION}-{frac}/selection_manifest.json')
    result = validate_formal_32k(config, 32768, None, artifact)
    assert result['name'] == f'ORIGINAL_FULL_32K_{frac.upper()}'
    assert (result['eligible_count'], result['formal_total_updates'], result['admission_total_updates']) == (count, updates, 336)


@pytest.mark.parametrize('mutate', [
    lambda m: m.update(subset_fraction=0.3),
    lambda m: m.update(subset_seed=2),
    lambda m: m['artifacts'].pop(),
    lambda m: m['artifacts'].append(m['artifacts'][0]),
    lambda m: m['artifacts'][0].update(sha256='0'*64),
])
def test_subset_drift_rejected(contract, tmp_path, mutate):
    config, artifact = contract
    data = _subsets(tmp_path, config)
    path = data/f'subsets/{DATASET_VERSION}-frac025/selection_manifest.json'
    manifest = json.loads(path.read_text()); mutate(manifest); path.write_text(json.dumps(manifest))
    config['selection_manifest'] = str(path)
    with pytest.raises(ValueError): validate_formal_32k(config, 32768, None, artifact)
