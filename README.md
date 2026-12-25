# FedST-ViT

**Heterogeneity-Aware Federated Spatio-Temporal Transformers for Communication-Efficient Video Analytics**

Research implementation and experimental evidence accompanying the revised manuscript. Publication acceptance is not implied.

## Method

Video Swin-T is optimized locally in full. Post-training spatiotemporal utility (STU) combines block responses and update magnitude; protected anchors and rotating deep blocks constrain selection. Matched selectors compare rankings at equal realized parameter bytes. Adaptive communication budgeting (ACB) and heterogeneity-aware aggregation (HAA) are optional extensions. Sparse aggregation updates transmitted groups; the full model is broadcast. Clients are simulated sequentially, not deployed on physical heterogeneous devices.

[Architecture](docs/framework.pdf) | [Supplement](docs/supplementary.pdf) | [Reproduction guide](REPRODUCIBILITY.md) | [Experimental results](EXPERIMENTS.md)

## Results at a glance

| Setting | FedAvg best validation Top-1 | FedST-ViT best validation Top-1 |
|---|---:|---:|
| UCF101, beta=0.5, 5 rounds, seed 42 | 93.11% | 91.53% |
| UCF101, beta=0.5, 20 rounds | 93.11% | 92.83% |
| UCF101 IID | 93.85% | 93.67% |
| UCF101, beta=0.1 | 81.10% | 74.21% |
| HMDB51, beta=0.5 | 76.67% | 72.55% |

At 20 rounds the estimated uplink reduction is 45.10%, and bidirectional parameter-payload reduction is 22.55%. Official-test results reported in the revised manuscript for validation-selected checkpoints: UCF101 93.37% FedST vs 92.62% FedAvg; HMDB51 63.73% vs 69.22%. These are distinct from validation scores. E13 matched-budget STU/magnitude/random best validation scores are 91.43/91.06/90.50%, at one seed and differing GPU environments. E15 quality-only/diversity-only/default HAA scores are 73.00/74.30/74.21% under severe skew.

## Evidence and limitations

See `completed_experiments.csv`, `consolidated_results.csv`, `runs/` and the archived `reproducibility/revision-evidence/` snapshot. Historical `exp*` runs are retained for provenance, not pooled with corrected-split experiments. UCF101 official test was consulted in earlier development; it is not wholly untouched across the research history. HMDB51 splits are filename-disjoint, not verified source-group independent. Payload estimates exclude wire protocol overhead and latency. No universal accuracy advantage, statistical superiority, or real-device deployment is claimed. Adapted personalized baselines have different evaluation semantics. Checkpoints and datasets are not included in this documentation package.

## Citation

See `CITATION.cff`. Cite the repository version used; no DOI or publication status is asserted.
