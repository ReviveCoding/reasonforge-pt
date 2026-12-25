# Adaptive task selection in matched Qwen3-4B post-training

Technical report · reasonforge-pt

ReasonForge-PT tests whether changing which tasks the model trains on improves the final task score under a fixed rollout budget. The frozen promotion criterion required a gain of 0.030000. The estimated gain was 0.008519.

## Controlled contrast

Both arms start from the same Qwen3-4B SFT/QLoRA adapter and share the training pool, optimizer, reward architecture, rollout budget and evaluation configuration. C1 samples uniformly. C2 uses the Reliability-Constrained Adaptive Curriculum. The curriculum changes sampling while leaving the GRPO gradient estimator in place.

Match the score on each example to its counterpart under the same seed. Average the differences within seed before summarizing the three runs. Each seed uses the same 150 example identities. The 450 cells represent repeated measurements on 150 examples.

## Primary endpoint

| Seed | Uniform C1 | Adaptive C2 | Paired change |
| --- | ---: | ---: | ---: |
| 1701 | 0.369167 | 0.382500 | +0.013333 |
| 1702 | 0.379167 | 0.385833 | +0.006667 |
| 1703 | 0.385833 | 0.391389 | +0.005556 |

The seed-stratified 95% interval is [−0.006296, 0.025556]. Even its upper endpoint falls short of the practical threshold by 0.004444. The three positive point estimates therefore support retaining C1 under the frozen rule. They do not establish that the samplers are equivalent.

## Later diagnostics and replication

The later 558 matched pairs and 1,800 stochastic rollouts address error transitions, sensitivity and uncertainty. Their denominators differ from the primary comparison. The 60-pair human review packet awaits labels. Run `python scripts/validate_public_release.py` to verify the public export. The posted summaries and configuration records support arithmetic checks. Repeating training requires the external data, adapters and runtime manifests.

## Source record

- [Project documentation at 209a233f4](https://github.com/ReviveCoding/reasonforge-pt/blob/209a233f4f5a21673dd37ac9eb9890887668fa8f/README.md)
- [docs/methodology.md](https://github.com/ReviveCoding/reasonforge-pt/blob/209a233f4f5a21673dd37ac9eb9890887668fa8f/docs/methodology.md)
- [docs/results.md](https://github.com/ReviveCoding/reasonforge-pt/blob/209a233f4f5a21673dd37ac9eb9890887668fa8f/docs/results.md)
- [reports/tables/primary_seed_effects.csv](https://github.com/ReviveCoding/reasonforge-pt/blob/209a233f4f5a21673dd37ac9eb9890887668fa8f/reports/tables/primary_seed_effects.csv)
- [configs/analysis/c1_c2_fairness_contract_v2.yaml](https://github.com/ReviveCoding/reasonforge-pt/blob/209a233f4f5a21673dd37ac9eb9890887668fa8f/configs/analysis/c1_c2_fairness_contract_v2.yaml)
