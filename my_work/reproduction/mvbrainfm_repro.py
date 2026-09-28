"""
mvbrainfm_repro.py -- self-contained reproduction of MV-BrainFM
("Toward a Multi-View Brain Network Foundation Model: Cross-View Consistency
Learning Across Arbitrary Atlases", Xu et al., arXiv:2603.20348).

Only depends on: torch, numpy, scikit-learn.  No dgl, no /data2 paths.

Pipeline (paper Fig. 2)
-----------------------
  Pretraining  (paper Sec. III-C, repo main_pretrain.py + models/ConsistancyAE.py)
      multi-atlas views of the same subject
        -> DBT encoder  (Random-Fourier atlas encoder + L x distance-aware attention)
        -> L_rec : intra-view masked node reconstruction  (per-atlas Transformer decoder)
        -> NodeAlignment (GCN soft pooling to N_super = 50 supernodes)
        -> L_ent : entropy of the soft assignment
        -> L_cc  : clustering consistency (P = 16 prototypes, symmetric KL across views)
      L_pretrain = L_rec + L_cc + L_ent

  Fine-tuning  (paper Sec. III-C.e, repo main_finetune.py)
      single-atlas network -> pretrained DBT encoder -> mean pool -> Linear head
      cross-entropy, Adam, warmup + cosine LR, 10-fold stratified CV
      (train/val/test = ~80/10/10, model selected by best val accuracy)

Faithfulness notes (where paper text and official code differ, the CODE is followed,
because the code is what produced the reported numbers; switch with flags where offered)
  * DASA block: code computes LN(x + drop(MHA(x) * sigmoid(W_g x))) then LN(x + drop(W_o(.)))
    i.e. W_o is applied after the gate (paper Eq. 9-10 puts W_o inside MultiHead).
  * L_rec: code masks *encoder node tokens* z (ratio = min(0.4, 0.1 + 0.05*epoch)) and
    reconstructs the atlas-encoder output (node_emb).  Paper Eq. 16-17 masks the aligned
    supernodes.  --rec_mode code|paper selects either.
  * L_rec is summed over views (code), paper averages (1/M).
  * L_ent is ADDED (i.e. entropy is minimised) exactly as in code, even though the paper
    text describes it as encouraging high entropy.
  * FastMoEFFN / get_disease_embeddings are referenced but not defined in the repo.
    The repo always uses moe_experts=1, so a plain 2-layer FFN is used here; disease
    embeddings / parcellation tokens are unused by MVBNFM.forward() and are omitted.
  * The graph-level cross-view SmoothL1 term in ConsistancyAE is computed but never added
    to the loss in the repo, so it is omitted.

Usage
-----
  # quick CPU sanity run on synthetic multi-atlas data (a few minutes)
  python my_work/reproduction/mvbrainfm_repro.py all --quick

  # paper-scale hyper-parameters on synthetic data
  python my_work/reproduction/mvbrainfm_repro.py all

  # real data: one .npz per dataset (see load_npz_dataset for the format)
  python my_work/reproduction/mvbrainfm_repro.py pretrain --npz adni.npz abide.npz --save ckpt.pth
  python my_work/reproduction/mvbrainfm_repro.py finetune --npz abide.npz --atlas schaefer100 \
         --pretrained ckpt.pth --lr 5e-4
"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split


# =============================================================================
# Utilities
# =============================================================================
def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def pearson_fc(ts):
    """ts: [N, T] ROI time series -> [N, N] Pearson FC (NaN-safe, unit diagonal)."""
    c = np.corrcoef(ts)
    c = np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(c, 1.0)
    return c.astype(np.float32)


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# =============================================================================
# 1. Random Fourier Atlas Encoder  (paper Eq. 1-4, repo attention.RandomFourierPositionalEncoding)
# =============================================================================
class RandomFourierAtlasEncoder(nn.Module):
    """H~ = X W_a + phi(C_a) W_proj,  phi(c) = [sin(2 pi z_k^T c), cos(2 pi z_k^T c)]_k."""

    def __init__(self, d_model, atlas_coords, dropout, n_frequencies=64):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        # learnable frequency vectors Z (K x 3), kaiming init as in the repo
        self.B = nn.Parameter(torch.randn(n_frequencies, 3))
        nn.init.kaiming_normal_(self.B)
        # atlas-specific input projection W_a : R^{N_a} -> R^d
        self.mlp = nn.ModuleDict({a: nn.Linear(c.shape[0], d_model) for a, c in atlas_coords.items()})
        self.proj = nn.Linear(2 * n_frequencies, d_model)
        for a, c in atlas_coords.items():
            self.register_buffer(f"xyz__{a}", torch.as_tensor(c, dtype=torch.float32), persistent=False)

    def forward(self, x, atlas, ids_keep=None):
        B = x.size(0)
        h = self.mlp[atlas](x)                                        # [B, N, d]
        xyz = getattr(self, f"xyz__{atlas}")                          # [N, 3]
        proj = 2 * math.pi * (xyz @ self.B.T)                         # [N, K]
        pe = self.proj(torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1))  # [N, d]
        pe = pe.unsqueeze(0).expand(B, -1, -1)
        if ids_keep is not None:
            pe = torch.gather(pe, 1, ids_keep.unsqueeze(-1).expand(-1, -1, h.size(-1)))
        return self.dropout(h + pe)


# =============================================================================
# 2. Multi-atlas Gaussian distance bias  (paper Eq. 5-7, repo attention.CoordEncoder)
# =============================================================================
class CoordEncoder(nn.Module):
    """b_h(i,j) = alpha_h * ( -(D_ij - mu_h)^2 / (2 sigma_h^2) ) + beta_h,
    with mu_h = mu~_h * dmax_a, sigma_h = sigma~_h * dmax_a (shared across atlases)."""

    def __init__(self, n_heads, atlas_coords):
        super().__init__()
        self.n_heads = n_heads
        for a, c in atlas_coords.items():
            xyz = torch.as_tensor(c, dtype=torch.float32)
            D = torch.cdist(xyz, xyz)
            self.register_buffer(f"D__{a}", D, persistent=False)
            self.register_buffer(f"dmax__{a}", D.max() + 1e-8, persistent=False)
        p = torch.linspace(0.05, 0.95, n_heads).clamp(1e-4, 1 - 1e-4)
        self.mu_frac_logit = nn.Parameter(torch.log(p) - torch.log(1 - p))           # sigmoid -> (0,1)
        self.sigma_frac_unconstrained = nn.Parameter(
            torch.log(torch.exp(torch.full((n_heads,), 1.0 / 6.0)) - 1.0))           # softplus -> >0
        self.log_alpha = nn.Parameter(torch.zeros(n_heads))
        self.beta = nn.Parameter(torch.zeros(n_heads))

    def forward(self, atlas):
        D, dmax = getattr(self, f"D__{atlas}"), getattr(self, f"dmax__{atlas}")
        H = self.n_heads
        mu = (torch.sigmoid(self.mu_frac_logit) * dmax).view(H, 1, 1)
        sigma = ((F.softplus(self.sigma_frac_unconstrained) + 1e-6) * dmax).view(H, 1, 1)
        alpha = (F.softplus(self.log_alpha) + 1e-6).view(H, 1, 1)
        gauss = -0.5 * (D.unsqueeze(0) - mu) ** 2 / sigma ** 2
        return alpha * gauss + self.beta.view(H, 1, 1)                # [H, N, N]


# =============================================================================
# 3. Distance-Aware Self-Attention (DASA)  (paper Eq. 8-10, repo attention.DistBiasedSelfAttention)
# =============================================================================
class DistBiasedSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout, bias_module):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model, self.n_heads, self.dk = d_model, n_heads, d_model // n_heads
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.Wo = nn.Linear(d_model, d_model, bias=False)
        self.W_gate = nn.Linear(d_model, d_model, bias=False)
        self.attn_norm = nn.LayerNorm(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.bias_module = bias_module
        self.dropout = nn.Dropout(dropout)
        self.attn = None  # last attention map, kept for interpretability
        self.mask = None  # last distance bias

    def forward(self, x, atlas, ids_keep=None):
        B, N, _ = x.shape
        q = self.Wq(x).view(B, N, self.n_heads, self.dk).transpose(1, 2)
        k = self.Wk(x).view(B, N, self.n_heads, self.dk).transpose(1, 2)
        v = self.Wv(x).view(B, N, self.n_heads, self.dk).transpose(1, 2)

        bias = self.bias_module(atlas).to(x.dtype).unsqueeze(0).expand(B, -1, -1, -1)  # [B,H,N0,N0]
        if ids_keep is not None:
            H, N0 = bias.size(1), bias.size(-1)
            rows = torch.gather(bias, 2, ids_keep[:, None, :, None].expand(B, H, -1, N0))
            bias = torch.gather(rows, 3, ids_keep[:, None, None, :].expand(B, H, ids_keep.size(1), -1))
        self.mask = bias

        logits = q @ k.transpose(-1, -2) / math.sqrt(self.dk) + bias
        attn = torch.softmax(logits, dim=-1)
        self.attn = attn
        out = (attn @ v).transpose(1, 2).reshape(B, N, self.d_model)
        out = self.attn_norm(x + self.dropout(out * torch.sigmoid(self.W_gate(x))))   # gated residual
        return self.ffn_norm(x + self.dropout(self.Wo(out)))


class FFN(nn.Module):
    """Stand-in for the repo's FastMoEFFN with num_experts=1 (the only setting used)."""

    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(d_ff, d_model))

    def forward(self, x):
        return self.net(x)


class DBTLayer(nn.Module):
    """One Distance-Biased Transformer layer (paper Eq. 11, repo BNFM.BrainNetAttentionLayer)."""

    def __init__(self, d_model, nhead, d_ff, n_attn, dropout, bias_module):
        super().__init__()
        self.conv = nn.ModuleList([DistBiasedSelfAttention(d_model, nhead, dropout, bias_module)
                                   for _ in range(n_attn)])
        self.act = nn.LeakyReLU(0.33)
        self.ffn = FFN(d_model, d_ff, dropout)
        self.ffn_norm = nn.LayerNorm(d_model)
        self.res_drop = nn.Dropout(dropout)

    def forward(self, x, atlas, ids_keep=None):
        for att in self.conv:
            x = att(x, atlas, ids_keep=ids_keep)
        return self.ffn_norm(x + self.res_drop(self.act(self.ffn(x))))


# =============================================================================
# 4. MV-BrainFM encoder  (repo BNFM.MVBNFM)
# =============================================================================
class MVBrainFM(nn.Module):
    def __init__(self, atlas_coords, hidden_dim=256, nhead=8, ff_hidden_size=256,
                 num_layers=4, num_self_att_layers=1, dropout=0.5, n_frequencies=64):
        super().__init__()
        self.atlas_names = list(atlas_coords.keys())
        self.atlas_encoder = RandomFourierAtlasEncoder(hidden_dim, atlas_coords, dropout, n_frequencies)
        # one CoordEncoder shared by every attention sub-layer (as in main_pretrain.py)
        bias_module = CoordEncoder(nhead, atlas_coords)
        self.brainnet = nn.ModuleList([DBTLayer(hidden_dim, nhead, ff_hidden_size, num_self_att_layers,
                                                dropout, bias_module) for _ in range(num_layers)])

    def forward(self, x, atlas, ids_keep=None):
        """x: [B, N_a, N_a] connectivity -> (graph emb [B,d], node emb [B,N,d], atlas-encoder emb)."""
        N = x.size(1)
        node_emb = self.atlas_encoder(x, atlas, ids_keep=ids_keep)
        h = node_emb
        for layer in self.brainnet:
            h = layer(h, atlas, ids_keep=ids_keep)
        g = h.sum(dim=1) / N
        return g, h, node_emb


class Classifier(nn.Module):
    """Encoder + lightweight linear head used for fine-tuning."""

    def __init__(self, encoder, hidden_dim, num_classes):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, atlas):
        g, _, _ = self.encoder(x, atlas)
        return self.head(g)


# =============================================================================
# 5. Cross-view consistency pretraining  (paper Eq. 12-21, repo ConsistancyAE + losses)
# =============================================================================
class GraphConvolution(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_f, out_f))
        stdv = 1.0 / math.sqrt(out_f)
        nn.init.uniform_(self.weight, -stdv, stdv)
        self.bn = nn.BatchNorm1d(out_f)

    def forward(self, x, adj):
        out = adj @ (x @ self.weight)
        out = self.bn(out.reshape(-1, out.size(-1))).view(out.shape)
        return torch.relu(out)


class NodeAlignment(nn.Module):
    """Soft pooling of N_a nodes onto N_super shared supernodes (Eq. 12-14) + entropy (Eq. 15)."""

    def __init__(self, dim, n_super):
        super().__init__()
        self.feat_gc = GraphConvolution(dim, dim)
        self.pool_gc = GraphConvolution(dim, n_super)

    def forward(self, h, adj):
        feat = self.feat_gc(h, adj)                                   # F  [B, N, d]
        logits = self.pool_gc(h, adj)                                 #    [B, N, M]
        S = torch.softmax(logits, dim=-1)                             # S  [B, N, M]
        pooled = S.transpose(1, 2) @ feat                             # H^ [B, M, d]
        ent = torch.distributions.Categorical(logits=logits).entropy().mean()
        return pooled, ent


class ClusteringConsistencyLoss(nn.Module):
    """Eq. 18-20: prototype assignments of each supernode must agree across views (symmetric KL)."""

    def __init__(self, d_model, num_prototypes=16, eps=1e-8):
        super().__init__()
        self.proj = nn.Linear(d_model, num_prototypes)
        self.eps = eps

    def forward(self, z):                                             # z: [V, B, M, d]
        p = F.softmax(self.proj(z), dim=-1) + self.eps
        p = p / p.sum(-1, keepdim=True)
        p_mean = p.mean(0, keepdim=True)
        log_p, log_pm = torch.log(p), torch.log(p_mean)
        kl_pm = (p * (log_p - log_pm)).sum(-1)
        kl_mp = (p_mean * (log_pm - log_p)).sum(-1)
        return 0.5 * (kl_pm + kl_mp).mean()


class ConsistencyPretrainer(nn.Module):
    def __init__(self, atlas_names, hidden_dim, n_super=50, n_proto=16, dropout=0.5,
                 rec_mode="code", adj_threshold=0.3):
        super().__init__()
        self.rec_mode = rec_mode
        self.adj_threshold = adj_threshold
        self.align = nn.ModuleDict({a: NodeAlignment(hidden_dim, n_super) for a in atlas_names})
        # per-atlas lightweight Transformer decoder g_phi (2 layers, 8 heads, as in the repo)
        self.decoders = nn.ModuleDict({
            a: nn.TransformerEncoder(nn.TransformerEncoderLayer(hidden_dim, nhead=8, dropout=dropout,
                                                                batch_first=True), num_layers=2,
                                     enable_nested_tensor=False)
            for a in atlas_names})
        self.cc = ClusteringConsistencyLoss(hidden_dim, n_proto)
        self.smooth_l1 = nn.SmoothL1Loss()

    @staticmethod
    @torch.no_grad()
    def random_mask(B, M, ratio, device):
        len_keep = max(4, int(M * (1.0 - ratio)))
        ids_shuffle = torch.argsort(torch.rand(B, M, device=device), dim=1)
        ids_mask = torch.sort(ids_shuffle[:, len_keep:], dim=1).values
        return ids_mask

    def masked_reconstruction(self, tokens, target, atlas, ratio):
        """Replace masked tokens by zeros, decode, SmoothL1 on the masked positions only."""
        B, M, D = tokens.shape
        ids_mask = self.random_mask(B, M, ratio, tokens.device)
        keep = torch.ones(B, M, 1, device=tokens.device, dtype=tokens.dtype)
        keep.scatter_(1, ids_mask.unsqueeze(-1), 0.0)
        pred = self.decoders[atlas](tokens * keep)
        idx = ids_mask.unsqueeze(-1).expand(-1, -1, D)
        return self.smooth_l1(torch.gather(pred, 1, idx), torch.gather(target, 1, idx))

    def forward(self, encoder, views, epoch):
        """views: dict atlas -> [B, N_a, N_a] tensor (atlases missing for this batch are absent)."""
        mask_ratio = min(0.4, 0.1 + 0.05 * epoch)
        l_rec, l_ent, aligned = 0.0, 0.0, []
        for atlas, x in views.items():
            adj = (x > self.adj_threshold).float()
            adj = 0.5 * (adj + adj.transpose(1, 2))
            _, z, node_emb = encoder(x, atlas)
            pooled, ent = self.align[atlas](z, adj)
            if self.rec_mode == "code":       # official repo: node tokens -> atlas-encoder output
                l_rec = l_rec + self.masked_reconstruction(z, node_emb, atlas, mask_ratio)
            else:                              # paper Eq. 16-17: aligned supernodes
                l_rec = l_rec + self.masked_reconstruction(pooled, pooled, atlas, mask_ratio)
            l_ent = l_ent + ent
            aligned.append(pooled)
        l_ent = l_ent / max(1, len(aligned))
        l_cc = self.cc(torch.stack(aligned, 0)) if len(aligned) >= 2 else torch.zeros((), device=aligned[0].device)
        total = l_rec + l_cc + l_ent
        return total, {k: float(v.detach() if torch.is_tensor(v) else v) for k, v in (("rec", l_rec), ("cc", l_cc), ("ent", l_ent))}


# =============================================================================
# 6. Data
# =============================================================================
class MultiAtlasDataset:
    """One cohort (e.g. ABIDE) with one or more atlas views per subject.
    conn[atlas]: float32 [S, N_a, N_a]; labels: int64 [S]; coords[atlas]: [N_a, 3] (MNI mm)."""

    def __init__(self, name, conn, coords, labels):
        self.name, self.conn, self.coords = name, conn, coords
        self.labels = np.asarray(labels, dtype=np.int64)
        self.atlases = list(conn.keys())
        for a in self.atlases:
            assert conn[a].shape[0] == len(self.labels), f"{name}/{a}: subject count mismatch"

    def __len__(self):
        return len(self.labels)


def load_npz_dataset(path):
    """Real-data format: one .npz per cohort with
         conn__<atlas>   float [S, N_a, N_a]   Pearson FC (row s = same subject in every atlas)
         coords__<atlas> float [N_a, 3]        ROI centroids in MNI space
         labels          int   [S]             (any value for unlabeled pretraining data)
       If you have ROI time series instead, build FC with pearson_fc(ts)."""
    z = np.load(path, allow_pickle=True)
    conn = {k[6:]: z[k].astype(np.float32) for k in z.files if k.startswith("conn__")}
    coords = {k[8:]: z[k].astype(np.float32) for k in z.files if k.startswith("coords__")}
    labels = z["labels"] if "labels" in z.files else np.zeros(next(iter(conn.values())).shape[0])
    _, labels = np.unique(labels, return_inverse=True)                 # remap to 0..C-1
    return MultiAtlasDataset(os.path.splitext(os.path.basename(path))[0], conn, coords, labels)


class SyntheticBrain:
    """Toy 'brain' used to generate *consistent* multi-atlas views of the same subject.

    A point cloud of voxels inside an MNI-sized ellipsoid carries a mixture of C spatially smooth
    latent networks. Each atlas is a Voronoi parcellation of that cloud with a different number of
    ROIs, so the same subject yields different-resolution networks that share one underlying
    connectome -- exactly the multi-view setting MV-BrainFM targets. Class k > 0 couples the
    latent networks (2k-2, 2k-1), which changes long-range FC in a spatially localised way."""

    def __init__(self, atlas_sizes, n_voxels=3000, n_networks=8, seed=0):
        rng = np.random.default_rng(seed)
        pts = rng.uniform(-1, 1, size=(n_voxels * 3, 3))
        pts = pts[(pts ** 2).sum(1) <= 1][:n_voxels] * np.array([70.0, 100.0, 60.0])
        self.vox = pts.astype(np.float32)
        centers = self.vox[rng.choice(len(self.vox), n_networks, replace=False)]
        d2 = ((self.vox[:, None] - centers[None]) ** 2).sum(-1)
        self.maps = np.exp(-d2 / (2 * 25.0 ** 2)).astype(np.float32)   # [V, C] spatial maps
        self.n_networks = n_networks
        self.parcels, self.coords = {}, {}
        for i, (name, n) in enumerate(atlas_sizes.items()):
            r = np.random.default_rng(seed + 100 + i)
            c = self._farthest_point(self.vox, n, r)
            assign = ((self.vox[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            self.parcels[name] = assign
            self.coords[name] = np.stack([self.vox[assign == j].mean(0) for j in range(n)]).astype(np.float32)

    @staticmethod
    def _farthest_point(x, n, rng):
        idx = [int(rng.integers(len(x)))]
        d = ((x - x[idx[0]]) ** 2).sum(1)
        for _ in range(n - 1):
            idx.append(int(d.argmax()))
            d = np.minimum(d, ((x - x[idx[-1]]) ** 2).sum(1))
        return x[idx]

    def cohort(self, name, atlases, n_subjects, n_classes=2, T=120, noise=1.0, effect=0.7, seed=0):
        rng = np.random.default_rng(seed)
        labels = rng.integers(0, n_classes, size=n_subjects)
        conn = {a: np.zeros((n_subjects, len(self.coords[a]), len(self.coords[a])), np.float32) for a in atlases}
        for s in range(n_subjects):
            src = rng.standard_normal((self.n_networks, T)).astype(np.float32)
            for t in range(1, T):                                       # AR(1) temporal smoothness
                src[:, t] = 0.5 * src[:, t - 1] + src[:, t]
            k = labels[s]
            if k > 0:                                                   # class-specific coupling
                a_, b_ = (2 * k - 2) % self.n_networks, (2 * k - 1) % self.n_networks
                src[b_] = effect * src[a_] + math.sqrt(1 - effect ** 2) * src[b_]
            vox_ts = self.maps @ src + noise * rng.standard_normal((len(self.vox), T)).astype(np.float32)
            for a in atlases:
                p, n = self.parcels[a], len(self.coords[a])
                roi = np.zeros((n, T), np.float32)
                np.add.at(roi, p, vox_ts)
                roi /= np.bincount(p, minlength=n)[:, None]
                conn[a][s] = pearson_fc(roi)
        return MultiAtlasDataset(name, conn, {a: self.coords[a] for a in atlases}, labels)


def grouped_batches(datasets, batch_size, rng):
    """Every mini-batch comes from one cohort (so all its atlas views are aligned); batches from all
    cohorts are shuffled together -> 'unified multi-view pretraining' (paper Sec. III-C.d)."""
    agenda = []
    for di, ds in enumerate(datasets):
        idx = rng.permutation(len(ds))
        agenda += [(di, idx[i:i + batch_size]) for i in range(0, len(idx), batch_size)]
    rng.shuffle(agenda)
    return agenda


# =============================================================================
# 7. Pretraining loop  (repo main_pretrain.ExP.train_consistency)
# =============================================================================
def build_encoder(args, atlas_coords, dropout):
    return MVBrainFM(atlas_coords, hidden_dim=args.hidden_dim, nhead=args.nhead,
                     ff_hidden_size=args.ff_hidden_size, num_layers=args.layers,
                     num_self_att_layers=args.self_att_layers, dropout=dropout,
                     n_frequencies=args.n_frequencies)


def pretrain(args, datasets, atlas_coords, device):
    set_seed(args.seed)
    enc = build_encoder(args, atlas_coords, args.pretrain_dropout).to(device)
    pre = ConsistencyPretrainer(list(atlas_coords), args.hidden_dim, args.n_super, args.n_proto,
                                args.pretrain_dropout, args.rec_mode).to(device)
    print(f"[pretrain] encoder params: {count_params(enc):,} | pretrain head params: {count_params(pre):,}")
    params = list(enc.parameters()) + list(pre.parameters())
    opt = torch.optim.Adam(params, lr=args.pretrain_lr, betas=(0.5, 0.99))
    rng = np.random.default_rng(42)
    best, best_state, history = float("inf"), None, []
    for epoch in range(args.pretrain_epochs):
        enc.train(); pre.train()
        t0, logs = time.time(), defaultdict(list)
        for di, idx in grouped_batches(datasets, args.pretrain_bs, rng):
            ds = datasets[di]
            if len(idx) < 2:                                            # BatchNorm needs >1 sample
                continue
            views = {a: torch.from_numpy(ds.conn[a][idx]).to(device) for a in ds.atlases}
            loss, parts = pre(enc, views, epoch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            opt.step()
            logs["total"].append(loss.item())
            for k, v in parts.items():
                logs[k].append(v)
        ep = {k: float(np.mean(v)) for k, v in logs.items()}
        history.append(ep)
        print(f"[pretrain] epoch {epoch + 1:3d}/{args.pretrain_epochs} "
              + " ".join(f"{k}={v:.4f}" for k, v in ep.items()) + f"  ({time.time() - t0:.1f}s)")
        if ep["total"] < best:                                          # keep best-loss encoder (as repo)
            best, best_state = ep["total"], copy.deepcopy(enc.state_dict())
    if args.save:
        os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
        torch.save(best_state, args.save)
        print(f"[pretrain] saved best encoder (loss={best:.4f}) -> {args.save}")
    return best_state, history


# =============================================================================
# 8. Fine-tuning  (repo main_finetune.FoldRunner)
# =============================================================================
class WarmupCosineLR(torch.optim.lr_scheduler.LambdaLR):
    def __init__(self, opt, warmup, total, min_lr_ratio=0.1):
        warmup, total = max(1, warmup), max(warmup + 1, total)

        def f(e):
            step = e + 1
            if step <= warmup:
                return step / warmup
            t = (step - warmup) / max(1, total - warmup)
            return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t))
        super().__init__(opt, f)


def compute_metrics(logits, labels, n_classes):
    y = labels.numpy()
    prob = torch.softmax(logits, -1).numpy()
    pred = prob.argmax(1)
    cls = list(range(n_classes))
    _, _, f1, _ = precision_recall_fscore_support(y, pred, labels=cls, average="macro", zero_division=0)
    try:
        auc = roc_auc_score(y, prob[:, 1]) if n_classes == 2 else \
            roc_auc_score(y, prob, multi_class="ovr", average="macro", labels=cls)
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(y, pred, labels=cls).astype(float)
    tp = np.diag(cm); fn = cm.sum(1) - tp; fp = cm.sum(0) - tp; tn = cm.sum() - tp - fn - fp
    sens, spec = tp / np.maximum(tp + fn, 1e-8), tn / np.maximum(tn + fp, 1e-8)
    if n_classes == 2:
        sens, spec = sens[1], spec[1]
    else:
        sens, spec = sens.mean(), spec.mean()
    return dict(acc=accuracy_score(y, pred), auc=float(auc), f1=float(f1), sen=float(sens), spe=float(spec))


def run_epoch(model, conn, labels, idx, atlas, bs, device, opt=None, crit=None, shuffle=False):
    model.train(opt is not None)
    order = np.random.permutation(idx) if shuffle else np.asarray(idx)
    all_logits, all_y, tot = [], [], 0.0
    with torch.set_grad_enabled(opt is not None):
        for i in range(0, len(order), bs):
            b = order[i:i + bs]
            x = torch.from_numpy(conn[b]).to(device)
            y = torch.from_numpy(labels[b]).to(device)
            logits = model(x, atlas)
            loss = crit(logits, y)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            tot += loss.item() * len(b)
            all_logits.append(logits.detach().cpu()); all_y.append(y.cpu())
    return torch.cat(all_logits), torch.cat(all_y), tot / len(order)


def finetune(args, ds, atlas, atlas_coords, device, pretrained_state=None, tag=""):
    conn, labels = ds.conn[atlas], ds.labels
    n_classes = int(labels.max()) + 1
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    results = []
    for fold, (rest, test) in enumerate(skf.split(np.zeros(len(labels)), labels)):
        tr, va = train_test_split(rest, test_size=0.11, stratify=labels[rest], random_state=args.seed + fold)
        set_seed(args.seed)
        enc = build_encoder(args, atlas_coords, args.finetune_dropout)
        if pretrained_state is not None:
            missing, unexpected = enc.load_state_dict(pretrained_state, strict=False)
            if fold == 0 and (missing or unexpected):
                print(f"  load_state_dict: missing={missing} unexpected={unexpected}")
        model = Classifier(enc, args.hidden_dim, n_classes).to(device)
        crit = nn.CrossEntropyLoss()
        opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
        sch = WarmupCosineLR(opt, int(args.finetune_epochs * args.warmup_ratio), args.finetune_epochs,
                             args.min_lr_ratio)
        best_val, best_test = -1.0, None
        for epoch in range(args.finetune_epochs):
            run_epoch(model, conn, labels, tr, atlas, args.finetune_bs, device, opt, crit, shuffle=True)
            lv, yv, _ = run_epoch(model, conn, labels, va, atlas, args.finetune_bs * 2, device, crit=crit)
            lt, yt, _ = run_epoch(model, conn, labels, test, atlas, args.finetune_bs * 2, device, crit=crit)
            sch.step()
            val_acc = compute_metrics(lv, yv, n_classes)["acc"]
            if val_acc > best_val:                                      # model selection on val acc
                best_val, best_test = val_acc, compute_metrics(lt, yt, n_classes)
        results.append(best_test)
        print(f"  [{tag} fold {fold + 1}/{args.folds}] best val acc={best_val:.3f} -> test "
              + " ".join(f"{k}={v:.3f}" for k, v in best_test.items()))
    summary = {k: (float(np.nanmean([r[k] for r in results])), float(np.nanstd([r[k] for r in results])))
               for k in results[0]}
    print(f"[finetune:{tag}] {ds.name}/{atlas}: "
          + " | ".join(f"{k}={m * 100:.2f}±{s * 100:.2f}" for k, (m, s) in summary.items()))
    return summary


# =============================================================================
# 9. CLI
# =============================================================================
def synthetic_setup(args):
    """Pretraining: two unlabeled cohorts with different atlas availability (as in real data,
    e.g. HBN has 3 atlases, ADHD has 3 different ones). Downstream: a separate labeled cohort."""
    sizes = {"synth100": 100, "synth116": 116, "synth200": 200}
    brain = SyntheticBrain(sizes, seed=args.seed)
    n = args.synthetic_subjects
    pre_sets = [brain.cohort("siteA", ["synth100", "synth116", "synth200"], n, n_classes=3, seed=1),
                brain.cohort("siteB", ["synth100", "synth200"], n, n_classes=3, seed=2)]
    down = brain.cohort("downstream", ["synth100", "synth116"], args.synthetic_downstream,
                        n_classes=2, effect=args.synthetic_effect, seed=3)
    return pre_sets, down, dict(brain.coords)


# --quick only changes the defaults, so flags given explicitly on the command line still win
QUICK_DEFAULTS = dict(hidden_dim=64, ff_hidden_size=64, nhead=4, layers=2, n_frequencies=16,
                      pretrain_epochs=5, finetune_epochs=15, folds=3, pretrain_bs=16, finetune_bs=32,
                      synthetic_subjects=96, synthetic_downstream=120)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["pretrain", "finetune", "all"])
    p.add_argument("--quick", action="store_true", help="tiny model / few epochs for a CPU smoke test")
    p.add_argument("--npz", nargs="*", default=None, help="real cohorts (.npz); omit for synthetic data")
    p.add_argument("--atlas", default=None, help="atlas used for fine-tuning")
    p.add_argument("--pretrained", default=None, help="encoder checkpoint for fine-tuning")
    p.add_argument("--save", default="exp_results/repro/mvbrainfm_pretrained.pth")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cpu", action="store_true")
    # architecture (paper Sec. IV-B.c)
    p.add_argument("--hidden_dim", type=int, default=256)
    p.add_argument("--ff_hidden_size", type=int, default=256)
    p.add_argument("--nhead", type=int, default=8)
    p.add_argument("--layers", type=int, default=4, help="L DBT layers")
    p.add_argument("--self_att_layers", type=int, default=1)
    p.add_argument("--n_frequencies", type=int, default=64, help="K Fourier frequencies")
    p.add_argument("--n_super", type=int, default=50, help="N_super supernodes")
    p.add_argument("--n_proto", type=int, default=16, help="P prototypes")
    p.add_argument("--rec_mode", choices=["code", "paper"], default="code")
    # pretraining
    p.add_argument("--pretrain_epochs", type=int, default=20)
    p.add_argument("--pretrain_lr", type=float, default=1e-4)
    p.add_argument("--pretrain_bs", type=int, default=64)
    p.add_argument("--pretrain_dropout", type=float, default=0.5)
    # fine-tuning
    p.add_argument("--finetune_epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=5e-4, help="paper grid: 1e-3,5e-4,2e-4,1e-4,5e-5")
    p.add_argument("--finetune_bs", type=int, default=128)
    p.add_argument("--finetune_dropout", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--folds", type=int, default=10)
    p.add_argument("--no_scratch", action="store_true", help="'all' mode: skip the from-scratch baseline")
    # synthetic data
    p.add_argument("--synthetic_subjects", type=int, default=400, help="subjects per pretraining cohort")
    p.add_argument("--synthetic_downstream", type=int, default=300)
    p.add_argument("--synthetic_effect", type=float, default=0.5, help="coupling strength of the label")
    if "--quick" in sys.argv:
        p.set_defaults(**QUICK_DEFAULTS)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device: {device}")
    set_seed(args.seed)

    if args.npz:
        cohorts = [load_npz_dataset(p) for p in args.npz]
        atlas_coords = {}
        for c in cohorts:
            atlas_coords.update(c.coords)
        pre_sets, down = cohorts, cohorts[-1]
    else:
        t0 = time.time()
        pre_sets, down, atlas_coords = synthetic_setup(args)
        print(f"synthetic data ready in {time.time() - t0:.1f}s: "
              + ", ".join(f"{d.name}{d.atlases}x{len(d)}" for d in pre_sets + [down]))
    atlas = args.atlas or down.atlases[0]

    state, report = None, {"args": vars(args)}
    if args.mode in ("pretrain", "all"):
        state, report["pretrain_history"] = pretrain(args, pre_sets, atlas_coords, device)
    if args.mode == "finetune" and args.pretrained:
        state = torch.load(args.pretrained, map_location="cpu")
    if args.mode in ("finetune", "all"):
        report["finetune"] = {"pretrained" if state is not None else "scratch":
                              finetune(args, down, atlas, atlas_coords, device, state,
                                       "pretrained" if state is not None else "scratch")}
        if args.mode == "all" and not args.no_scratch:
            report["finetune"]["scratch"] = finetune(args, down, atlas, atlas_coords, device, None, "scratch")

    out = os.path.join(os.path.dirname(os.path.abspath(args.save)), "report.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
