# MV-BrainFM reproduction

`mvbrainfm_repro.py` is a single-file reproduction of MV-BrainFM (arXiv:2603.20348). It includes the model, both pretraining objectives, fine-tuning, cross-validation and metrics. It needs only `torch`, `numpy` and `scikit-learn`, so it runs without `dgl` and without the original `/data2/...` data paths.

## Run

```bash
# CPU smoke test (~3-4 min)
python my_work/reproduction/mvbrainfm_repro.py all --quick

# Paper hyper-parameters (L=4, d=256, 8 heads, K=64, N_super=50, P=16, 20 + 50 epochs, 10-fold)
python my_work/reproduction/mvbrainfm_repro.py all

# Real data
python my_work/reproduction/mvbrainfm_repro.py pretrain --npz hbn.npz adni.npz abide.npz --save ckpt.pth
python my_work/reproduction/mvbrainfm_repro.py finetune --npz abide.npz --atlas schaefer100 --pretrained ckpt.pth --lr 5e-4
```

In `all` mode the script pretrains, fine-tunes the pretrained encoder, then fine-tunes a from-scratch encoder as a baseline. It writes the results to `report.json`, next to the checkpoint.

## Real-data `.npz` format (one file per cohort)

| key | shape | meaning |
|---|---|---|
| `conn__<atlas>` | `[S, N_a, N_a]` | Pearson FC. Row *s* must be the same subject in every atlas. |
| `coords__<atlas>` | `[N_a, 3]` | ROI centroids (MNI mm) |
| `labels` | `[S]` | class labels (can be dummy values for pretraining-only cohorts) |

## Code map (paper equation → function)

| Paper | Reproduction | Original repo |
|---|---|---|
| Eq. 1–4 Random Fourier Atlas Encoder | `RandomFourierAtlasEncoder` | `attention.RandomFourierPositionalEncoding` |
| Eq. 5–7 Gaussian distance bias | `CoordEncoder` | `attention.CoordEncoder` |
| Eq. 8–10 DASA | `DistBiasedSelfAttention` | `attention.DistBiasedSelfAttention` |
| Eq. 11 DBT layer | `DBTLayer` | `BNFM.BrainNetAttentionLayer` |
| Encoder | `MVBrainFM` | `BNFM.MVBNFM` |
| Eq. 12–15 Node alignment + L_ent | `NodeAlignment` | `ConsistancyAE.NodeAlignment` |
| Eq. 16–17 L_rec | `ConsistencyPretrainer.masked_reconstruction` | `ConsistancyAE._reconstruct_from_same_view` |
| Eq. 18–20 L_cc | `ClusteringConsistencyLoss` | `losses.ClusteringConsistencyLoss` |
| Eq. 21 total loss | `ConsistencyPretrainer.forward` | `ConsistancyAE.forward` |
| Fine-tuning | `finetune` | `main_finetune.FoldRunner` |

## Where this differs from the repo (and why)

The paper text and the official code disagree in a few places. By default the script follows the code, because the code produced the reported numbers.

- **`FastMoEFFN` and `get_disease_embeddings` are not defined in the repo.** The repo always runs with `moe_experts=1`, so the script uses an ordinary 2-layer FFN in their place. The disease embeddings are never read in `forward()`, so the script leaves them out.
- **`DiseaseGraphClassifier` calls the encoder with the wrong arguments** (5 arguments, but `MVBNFM.forward` accepts 2–3). The script's `Classifier` fixes the call.
- **Reconstruction target (L_rec).** The code masks the encoder's node tokens and reconstructs the atlas-encoder output. The paper masks the supernodes instead. `--rec_mode paper` switches to the paper's version.
- **L_rec is summed over views** in the code; the paper averages it.
- **The sign of L_ent.** The code adds entropy to the loss, which minimises it. The paper text says the term should encourage high entropy. The script keeps the code's behaviour.
- **The graph-level cross-view loss in ConsistancyAE** is computed but never added to the total loss, so the script omits it.

## Synthetic data

`SyntheticBrain` generates a point cloud shaped like an MNI brain with 8 latent networks. Each atlas is a Voronoi parcellation of that cloud with a different number of ROIs, so one subject produces several brain networks that share the same underlying connectome. The class label strengthens the coupling between two networks. A logistic regression on the FC upper triangle reaches about 97% accuracy on this data, which confirms the label is learnable. The synthetic data only checks that the pipeline works. It does not reproduce the paper's reported numbers, which need the real 17 datasets.
