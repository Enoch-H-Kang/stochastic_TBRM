# Final held-out ScienceWorld and ALFWorld evidence

This record freezes the matched seed-42 test results completed on 2026-08-13.
Checkpoint and policy selection used training/development data only. No
held-out result was used to tune either method.

**Audit status:** Both benchmarks are final. An independent audit found that
nominally greedy concurrent ScienceWorld replicas were not trajectory-identical,
so the race-selected provisional baseline was excluded. Task IDs 0--26 were
rerun once using a fixed, predeclared disjoint partition; the results below use
that audited partition regardless of outcome.

## Results

| Benchmark | Method | Episodes | Mean reward | Success | Mean steps |
|---|---|---:|---:|---:|---:|
| ScienceWorld | DMPO-Qwen | 211 | 0.3709265381 | 0.5924170616 | 22.7914691943 |
| ScienceWorld | Stochastic-TBRM | 211 | 0.3327808256 | 0.7298578199 | 13.7345971564 |
| ALFWorld | DMPO-Qwen | 134 | 0.8283582090 | 0.8283582090 | 19.0671641791 |
| ALFWorld | Stochastic-TBRM | 134 | 1.0000000000 | 1.0000000000 | 10.0074626866 |

ScienceWorld paired success difference is +0.1374407583 (48 wins, 144 ties,
19 losses; 10,000-sample paired bootstrap 95% CI [0.0663507109,
0.2132701422]). Its paired shaped-reward difference is -0.0381457125 (54
wins, 74 ties, 83 losses; CI [-0.0858584350, 0.0094723727]). Thus the supported
claim is a significant success-rate improvement, not a shaped-reward
improvement.

ALFWorld paired reward and success difference is +0.1716417910 (23 wins, 111
ties, zero losses; paired bootstrap 95% CI [0.1119402985, 0.2388059701]).

## Locked evaluation contract

Both pairs use split `test`, seed 42, greedy decoding, temperature 0, top-p 1,
192 generated tokens, Qwen/Qwen3.5-4B revision
`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, bf16, maximum model length
32768, maximum batch size 4, and a 20 ms batch window. The paired validator
confirmed identical ordered task IDs and contracts.

- ScienceWorld uses the public environment-command interface with command
  budget 128. TBRM uses the base generator; DMPO uses adapter SHA-256
  `73926965bcf1dc7b9e41a939c003d0f64f65e39dda708fcf855324239848273b`.
- ALFWorld uses candidates derived only from public observations with command
  budget 8. TBRM uses the base generator; DMPO uses adapter SHA-256
  `7160ff44a21e25e613993e12c650dfebf42cb392a288e2478828569efb7ff6b3`.

ScienceWorld's final 0--26 baseline block was rerun as four fixed, predeclared,
disjoint shards (0--6, 7--13, 14--20, and 21--26), exactly once per shard.
Every result was included regardless of score or runtime. This supersedes the
invalid first-complete replica rule.

## Artifacts and hashes

- ScienceWorld TBRM:
  `evals/heldout_final/science_v4_limit128_rerank/tbrm/scienceworld/seed_42/merged`
  (`episodes.jsonl` SHA-256
  `310f0c03dd39f9b2dc58e50fed7ab3670b15e32cb3cbf32fc5a22c232faf58cd`).
- ScienceWorld DMPO:
  `evals/heldout_final/science_v4_limit128_rerank/dmpo/scienceworld/seed_42/merged_v4_audited`
  (`episodes.jsonl` SHA-256
  `eb5e29cd32fd159deb3cc68f5164b856983d6fd3522bd8233ad8a0dbd1a5fc14`).
- ALFWorld TBRM:
  `evals/heldout_final/alf_executor_v7_confirmed_state/tbrm/alfworld/seed_42`
  (`episodes.jsonl` SHA-256
  `ea80c79586678a9234760a0d0275909e8c727529f48b7af56ce26e595bc93168`).
- ALFWorld DMPO:
  `evals/heldout_final/alf_executor_v7_confirmed_state/dmpo/alfworld/seed_42/merged_v3`
  (`episodes.jsonl` SHA-256
  `74a84725d648f918cfc7573922e06d3d57f1364c6c8b2ece1766c8d1c9222ec3`).
- Selected ScienceWorld critic:
  `runs/publishable/scienceworld_phase_v4/bc_warm_start_checkpoint`
  (`adapter_model.safetensors` SHA-256
  `8e728ff13c267f1bc3ddedacef9b80d71778fdf726301ac8fd19a012391e913e`).
- Selected ALFWorld critic:
  `runs/publishable/alfworld_phase_v4/bc_warm_start_checkpoint`
  (`adapter_model.safetensors` SHA-256
  `78ffd54d65e9edd0852700d2785f5db1e2c5216b006416710414eee586791e3d`).

The selected critics are behavior-cloning warm starts of the same LoRA critic
architecture. Later TBRM checkpoints were evaluated on development data and
did not improve the locked selection criterion, so they were not substituted
after observing test outcomes.
