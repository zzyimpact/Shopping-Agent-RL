# 实验归档索引

由 `scripts/archive_runs.py` 生成。每个运行目录下有 files.tsv（全部文件的 sha256）、large_items.tsv（未打包的大文件及位置）；完整原始文件见“Release”列所示 GitHub Release 中的同名附件。

| 运行 | 完成 | 题数 | Rsucc | Release | 附件 | 大小 | sha256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base-single-persona-fixed128-sanitized-post32k-v1 | True | 128 | 0.070 | t005-t014-fixed128-v1 | base-single-persona-fixed128-sanitized-post32k-v1.tar.gz | 0.3 MiB | `9d920b5e539b17d0…` |
| e1-sft025-128-single_persona-seed1 | True | 128 | 0.117 | t005-t014-fixed128-v1 | e1-sft025-128-single_persona-seed1.tar.gz | 0.3 MiB | `10265ea2163eaa4f…` |
| e1-sft050-128-single_persona-seed1 | True | 128 | 0.141 | t005-t014-fixed128-v1 | e1-sft050-128-single_persona-seed1.tar.gz | 0.3 MiB | `aa457c459ba45d0e…` |
| project-grpo-direct-checkpoint-14 | None | None |  | t005-t014-fixed128-v1 | project-grpo-direct-checkpoint-14.tar.gz | 84.0 MiB | `37f606075db08e3d…` |
| project-grpo-sft-init-checkpoint-26 | None | None |  | t005-t014-fixed128-v1 | project-grpo-sft-init-checkpoint-26.tar.gz | 84.5 MiB | `fc9035f7c4540a72…` |
| sft-single-persona-fixed128-sanitized-v1 | True | 128 | 0.281 | t005-t014-fixed128-v1 | sft-single-persona-fixed128-sanitized-v1.tar.gz | 0.2 MiB | `d47dbf1d78dd06d4…` |
| sft-single-persona-full32k-4epochs-v1 | None | None |  | t005-t014-fixed128-v1 | sft-single-persona-full32k-4epochs-v1.tar.gz | 370.6 MiB | `ccda91cd21cb567d…` |
| sft-single-persona-full32k-4epochs-v1-final-adapter | None | None |  | t004-full-test-v1 | sft-single-persona-full32k-4epochs-v1-final-adapter.tar.gz | 30.7 MiB | `db308bac6aa94c12…` |
| sulab-base-full-single_persona-seed1 | False | 899 | 0.103 | t004-full-test-v1 | sulab-base-full-single_persona-seed1.tar.gz | 2.0 MiB | `545d641939944da4…` |
| sulab-base-full-single_persona-seed1-from823 | True | 520 | 0.094 | t004-full-test-v1 | sulab-base-full-single_persona-seed1-from823.tar.gz | 1.2 MiB | `d2867f7bdbae937a…` |
| sulab-base-full-single_persona-seed1-merged | True | 1343 | 0.103 | t004-full-test-v1 | sulab-base-full-single_persona-seed1-merged.tar.gz | 2.7 MiB | `81d54415a9903ac0…` |
| sulab-fewshot2-128-single_persona-seed1 | True | 128 | 0.094 | t005-t014-fixed128-v1 | sulab-fewshot2-128-single_persona-seed1.tar.gz | 0.3 MiB | `b1c959d03a069032…` |
| sulab-full-test-ops | None | None |  | t004-full-test-v1 | sulab-full-test-ops.tar.gz | 0.0 MiB | `b66c9758027b1a8b…` |
| sulab-grpo-direct-ckpt14-128-single_persona-seed1 | True | 128 | 0.062 | t005-t014-fixed128-v1 | sulab-grpo-direct-ckpt14-128-single_persona-seed1.tar.gz | 0.3 MiB | `84c9045d0e1e7d3c…` |
| sulab-grpo-sft-init-ckpt26-128-single_persona-seed1 | True | 128 | 0.234 | t005-t014-fixed128-v1 | sulab-grpo-sft-init-ckpt26-128-single_persona-seed1.tar.gz | 0.2 MiB | `4bb335eb084c3758…` |
| sulab-sft-full-single_persona-seed1 | False | 1029 | 0.278 | t004-full-test-v1 | sulab-sft-full-single_persona-seed1.tar.gz | 1.6 MiB | `63e435cfefb419b1…` |
| sulab-sft-full-single_persona-seed1-from860 | True | 483 | 0.261 | t004-full-test-v1 | sulab-sft-full-single_persona-seed1-from860.tar.gz | 0.8 MiB | `3760e05d572bf9a8…` |
| sulab-sft-full-single_persona-seed1-merged | True | 1343 | 0.271 | t004-full-test-v1 | sulab-sft-full-single_persona-seed1-merged.tar.gz | 1.8 MiB | `247ee584cc4d6329…` |
| sulab-sft-single-persona-frac025-32k-4epochs-v1 | None | None |  | t005-t014-fixed128-v1 | sulab-sft-single-persona-frac025-32k-4epochs-v1.tar.gz | 115.4 MiB | `b530caf0b7fdec52…` |
| sulab-sft-single-persona-frac050-32k-4epochs-v1 | None | None |  | t005-t014-fixed128-v1 | sulab-sft-single-persona-frac050-32k-4epochs-v1.tar.gz | 200.8 MiB | `400265aaf2d331bc…` |
| sulab-test-service-5200 | None | None |  | t004-full-test-v1 | sulab-test-service-5200.tar.gz | 0.7 MiB | `8da3f2d08dc98c2f…` |
| sulab-test-service-5200-20261123 | None | None |  | t005-t014-fixed128-v1 | sulab-test-service-5200-20261123.tar.gz | 0.6 MiB | `32ff75d8830d2db3…` |
| t005-t014-fixed128-ops | None | None |  | t005-t014-fixed128-v1 | t005-t014-fixed128-ops.tar.gz | 0.0 MiB | `54d5fd8bd33178c7…` |
| t005-t014-inputs | None | None |  | t005-t014-fixed128-v1 | t005-t014-inputs.tar.gz | 0.5 MiB | `9ddac36ec73c65d0…` |
