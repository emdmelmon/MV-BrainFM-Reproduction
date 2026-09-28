# MV-BrainFM: code study and reproduction

This repository holds the official MV-BrainFM code ([arXiv:2603.20348](https://arxiv.org/abs/2603.20348)) and my own study of it: a reproduction, a toy experiment, and weekly progress reports.

## Layout

| Folder | Contents |
|---|---|
| [`original/`](original/) | The official MV-BrainFM code, unmodified: `main.sh`, `main_pretrain.py`, `main_finetune.py`, `data/`, `models/`, and the paper PDF. |
| [`my_work/reproduction/`](my_work/reproduction/) | `mvbrainfm_repro.py`, a single-file reproduction that runs without `dgl`. See its README for usage and where it differs from the official code. |
| [`my_work/toy_experiment/`](my_work/toy_experiment/) | `toy_demo.py`, a forward pass of the original model on synthetic data that plots the spatial attention bias. |
| [`my_work/weekly_reports/`](my_work/weekly_reports/) | Weekly progress reports (PDF). |

## Quick start

```bash
# Toy experiment (uses the code in original/)
python my_work/toy_experiment/toy_demo.py

# Reproduction, CPU smoke test (~3-4 min)
python my_work/reproduction/mvbrainfm_repro.py all --quick
```

The official code in `original/` does not run as-is. `FastMoEFFN` and `get_disease_embeddings` are not defined anywhere, and `DiseaseGraphClassifier` calls the encoder with the wrong arguments. The toy experiment and the reproduction both work around these issues.
