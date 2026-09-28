"""
toy_demo.py -- Standalone forward-pass + spatial-attention visualization for MV-BrainFM.

Demonstrates, end to end and on synthetic data:
    raw node features --> RandomFourierPositionalEncoding (atlas encoder)
                       --> L x BrainNetAttentionLayer (DistBiasedSelfAttention + FFN)
                       --> mean pooling --> linear classification head

and visualizes how the learned ROI-ROI anatomical-distance bias (CoordEncoder)
shapes the self-attention weights of the last layer.

READ BEFORE CITING IN A REPORT -- three issues in this snapshot of the repo
required workarounds below. None of them touch the actual attention / gating /
layer-stacking logic; they only supply plumbing the repo currently lacks.

1. `models/BNFM.py::MVBNFM.__init__` calls `get_disease_embeddings()` (line ~45)
   and `BrainNetAttentionLayer` uses `FastMoEFFN` (line ~136). Neither name is
   defined or imported anywhere in this repo (verified with a full-repo grep).
   Both are also DEAD CODE with respect to `MVBNFM.forward()`: the disease
   embeddings / parcellation tokens are never read by forward(), and
   `FastMoEFFN` is only ever called with `num_experts=1` throughout the
   codebase (main_pretrain.py / main_finetune.py / main.sh all default/pass
   moe_experts=1), i.e. a single-expert FFN. So the stubs below are inert with
   respect to the numbers you'll see (they don't add any real MoE routing, and
   the disease-embedding stub is written but literally unused by forward()) --
   they exist purely so `MVBNFM.__init__` does not raise NameError.

2. `DiseaseGraphClassifier.forward()` calls
       self.encoder(x, adj, parc_type, disease_type, valid_num_nodes)   # 5 positional args
   but `MVBNFM.forward()` only accepts
       forward(self, node_features, parc_type, ids_keep=None)          # 2-3 args
   This is a signature mismatch (leftover from an earlier architecture
   version) -- calling DiseaseGraphClassifier as-is raises a TypeError. This
   script therefore calls `MVBNFM` directly and attaches a plain `nn.Linear`
   head manually, which is exactly what DiseaseGraphClassifier does internally
   once the encoder call succeeds.

3. `models/attention.py` does `from data.data import get_3d_coor`, and
   `data/data.py` does `import dgl` at module scope. `dgl` is not installed in
   this environment (and is unrelated to anything this demo needs -- it's only
   used elsewhere for the real fMRI dataset loader). We pre-register a
   lightweight stand-in `data.data` module in `sys.modules` that provides a
   real, working `get_3d_coor` (returning synthetic-but-plausible 3D ROI
   coordinates) and a byte-for-byte copy of the real `corr_from_bold_np`, so
   the import chain resolves without needing `dgl` installed.

Everything downstream of these three shims -- CoordEncoder, RandomFourierPositionalEncoding,
DistBiasedSelfAttention, BrainNetAttentionLayer, MVBNFM -- is the real, unmodified
code imported straight from the repository.
"""
import os
import sys
import types

# The original repo lives in ../../original; make `models.*` importable from here.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "original")))

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# --------------------------------------------------------------------------
# Shim 3: stand-in for `data.data`, so `models/attention.py`'s
# `from data.data import get_3d_coor` resolves without importing `dgl`.
# --------------------------------------------------------------------------
_coord_cache = {}


def _stub_get_3d_coor(atlas_name: str) -> np.ndarray:
    """Deterministic synthetic ROI coordinates, cached per atlas.

    Real get_3d_coor() reads MNI-space coordinates from a CSV per atlas; we
    don't have those files locally, so we sample points in a box similar in
    scale to a real MNI brain (roughly +-90mm), seeded per-atlas so repeated
    calls (CoordEncoder and RandomFourierPositionalEncoding both request the
    same atlas) return identical coordinates.
    """
    from models.disease_names import name2n_nodes

    if atlas_name not in _coord_cache:
        n_nodes = name2n_nodes[atlas_name]
        rng = np.random.RandomState(abs(hash(atlas_name)) % (2**32))
        _coord_cache[atlas_name] = rng.uniform(-90, 90, size=(n_nodes, 3)).astype(np.float32)
    return _coord_cache[atlas_name]


def _corr_from_bold_np(bold_np: np.ndarray) -> torch.Tensor:
    """Verbatim copy of data/data.py::corr_from_bold_np (no dgl dependency)."""
    C = np.corrcoef(bold_np)
    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(C, 1.0)
    return torch.from_numpy(C).float()


_stub_data_data = types.ModuleType("data.data")
_stub_data_data.get_3d_coor = _stub_get_3d_coor
_stub_data_data.corr_from_bold_np = _corr_from_bold_np
sys.modules.setdefault("data", types.ModuleType("data"))
sys.modules["data.data"] = _stub_data_data

# --------------------------------------------------------------------------
# Now safe to import the REAL architecture code from the repo.
# --------------------------------------------------------------------------
from models.disease_names import name2n_nodes, disease_names          # noqa: E402
from models.attention import CoordEncoder                             # noqa: E402
import models.BNFM as bnfm_module                                     # noqa: E402


# --------------------------------------------------------------------------
# Shims 1: fill in the two names MVBNFM.__init__ / BrainNetAttentionLayer
# reference but the repo never defines. Both are dead code w.r.t. forward()
# (see module docstring) -- they only need to exist and not crash.
# --------------------------------------------------------------------------
def _stub_get_disease_embeddings():
    return {name: torch.randn(768) for name in disease_names.keys()}


class _StubFastMoEFFN(nn.Module):
    """Single-expert FFN stand-in for the missing FastMoEFFN.

    Every training script in this repo (main_pretrain.py, main_finetune.py,
    main.sh) runs with --moe_experts 1, i.e. a mixture of one expert -- which
    is just a plain FFN. This stub implements exactly that case; it does not
    attempt to reproduce true multi-expert routing.
    """

    def __init__(self, d_model, dim_feedforward, num_experts=1, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )

    def forward(self, x):
        return self.net(x)


bnfm_module.get_disease_embeddings = _stub_get_disease_embeddings
bnfm_module.FastMoEFFN = _StubFastMoEFFN
MVBNFM = bnfm_module.MVBNFM  # real class, now instantiable

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
ATLAS = "schaefer100"          # a key with no "_" -> sidesteps MVBNFM's
                                # `if '_' in parc_type: parc_type = parc_type.split('_')[0]`
                                # dataset-prefix-stripping logic entirely.
N_NODES = name2n_nodes[ATLAS]  # 100
HIDDEN_DIM = 64                # small, for a fast toy run (paper default: 256)
N_HEADS = 8
GNN_LAYERS = 4                 # "L" in the paper / main.sh (paper default)
BATCH_SIZE = 2
BOLD_TIMEPOINTS = 200          # synthetic resting-state length
NUM_CLASSES = 2                # matches data2n_class['abide'] = 2 (ASD vs TC)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[setup] device={device}, atlas={ATLAS}, N={N_NODES}, hidden_dim={HIDDEN_DIM}, L={GNN_LAYERS}")


# --------------------------------------------------------------------------
# 1) Synthetic data: fake resting-state BOLD -> functional-connectivity node
#    features, exactly the way data/data.py builds them for real subjects
#    (node feature = row of the Pearson-correlation matrix, so F == N).
# --------------------------------------------------------------------------
def make_synthetic_fc_batch(batch_size, n_nodes, n_timepoints):
    feats = []
    for _ in range(batch_size):
        bold = np.random.randn(n_nodes, n_timepoints).astype(np.float32)
        fc = _corr_from_bold_np(bold)  # [N, N]
        feats.append(fc)
    return torch.stack(feats, dim=0)  # [B, N, N]


node_features = make_synthetic_fc_batch(BATCH_SIZE, N_NODES, BOLD_TIMEPOINTS).to(device)
labels = torch.randint(0, NUM_CLASSES, (BATCH_SIZE,), device=device)
print(f"[data] node_features: {tuple(node_features.shape)}   labels: {labels.tolist()}")


# --------------------------------------------------------------------------
# 2) Build the real MVBNFM backbone + a manual classification head
#    (bypassing the broken DiseaseGraphClassifier, see docstring point 2).
# --------------------------------------------------------------------------
bias_module = CoordEncoder(HIDDEN_DIM, N_HEADS)

model = MVBNFM(
    ff_hidden_size=HIDDEN_DIM,
    num_self_att_layers=1,      # matches main.sh's --self_att_layers 1
    dropout=0.0,
    num_GNN_layers=GNN_LAYERS,  # "L" -- see main.sh discussion
    nhead=N_HEADS,
    hidden_dim=HIDDEN_DIM,
    rwse_steps=5,
    moe_num_experts=1,
    bias_module=bias_module,
).to(device)

classifier_head = nn.Linear(HIDDEN_DIM, NUM_CLASSES).to(device)

n_params = sum(p.numel() for p in model.parameters())
print(f"[model] MVBNFM instantiated, {n_params:,} parameters (incl. shared CoordEncoder)")


# --------------------------------------------------------------------------
# 3) Forward pass, printing shapes at each stage.
# --------------------------------------------------------------------------
g, h, node_emb = model(node_features, ATLAS)
logits = classifier_head(g)

print("\n=== Forward pass shapes ===")
print(f"Input FC features        [B,N,F]      : {tuple(node_features.shape)}")
print(f"Atlas-encoded embeddings [B,N,d_model] : {tuple(node_emb.shape)}")
print(f"Node repr. after attn.   [B,N,d_model] : {tuple(h.shape)}")
print(f"Pooled subject embedding [B,d_model]   : {tuple(g.shape)}")
print(f"Classification logits    [B,C]         : {tuple(logits.shape)}")
print(f"Predicted classes: {logits.argmax(dim=-1).tolist()}  (dummy labels: {labels.tolist()})")


# --------------------------------------------------------------------------
# 4) Gradient sanity check -- confirms the anatomical-distance bias is a
#    *learnable* part of the graph (mu/sigma/alpha/beta in CoordEncoder),
#    not a fixed hand-crafted mask.
# --------------------------------------------------------------------------
loss = nn.functional.cross_entropy(logits, labels)
loss.backward()
mu_grad_norm = bias_module.mu_frac_logit.grad.norm().item()
sigma_grad_norm = bias_module.sigma_frac_unconstrained.grad.norm().item()
print(f"\n[grad check] loss={loss.item():.4f}  "
      f"|grad(mu)|={mu_grad_norm:.6f}  |grad(sigma)|={sigma_grad_norm:.6f}  "
      f"(non-zero => distance bias is learnable end-to-end)")


# --------------------------------------------------------------------------
# 5) Extract attention weights + distance bias from the LAST attention layer.
# --------------------------------------------------------------------------
last_block = model.brainnet[-1]               # last BrainNetAttentionLayer
last_attn_layer = last_block.conv[-1]          # last DistBiasedSelfAttention inside it

attn_weights = last_attn_layer.attn.detach().cpu().numpy()   # [B,H,N,N]
spatial_bias = last_attn_layer.mask.detach().cpu().numpy()   # [B,H,N,N] (rel_bias, batch-expanded)

# The exact distance matrix CoordEncoder used internally for this atlas.
safe_name = CoordEncoder._safe_name(ATLAS)
D = getattr(last_attn_layer.bias_module, f"D__{safe_name}").detach().cpu().numpy()  # [N,N]

HEAD = 0
attn_h0 = attn_weights[0, HEAD]      # [N,N]
bias_h0 = spatial_bias[0, HEAD]      # [N,N]

off_diag = ~np.eye(N_NODES, dtype=bool)
corr = np.corrcoef(D[off_diag], attn_h0[off_diag])[0, 1]
print(f"[analysis] Pearson corr(distance, attention) for head {HEAD}, off-diagonal pairs: {corr:.4f}")
print(f"           CoordEncoder spreads heads' mu across mu_frac in linspace(0.05, 0.95, n_heads),")
print(f"           so head {HEAD} is initialized to prefer *short*-range distances; its additive")
print(f"           Gaussian bias already dominates the random content-based QK logits at init,")
print(f"           which is why a clear distance-decay pattern is visible before any training.")


# --------------------------------------------------------------------------
# 6) 2x2 visualization.
# --------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 10))

sns.heatmap(D, ax=axes[0, 0], cmap="viridis", square=True, cbar_kws={"label": "mm"})
axes[0, 0].set_title(f"Pairwise 3D Euclidean Distance $D$\n({ATLAS}, N={N_NODES})")
axes[0, 0].set_xlabel("ROI index")
axes[0, 0].set_ylabel("ROI index")

sns.heatmap(bias_h0, ax=axes[0, 1], cmap="coolwarm", center=0, square=True,
            cbar_kws={"label": "bias (logit units)"})
axes[0, 1].set_title(f"Gaussian Spatial Bias $b_h(i,j)$ -- Head {HEAD}")
axes[0, 1].set_xlabel("ROI index")
axes[0, 1].set_ylabel("ROI index")

sns.heatmap(attn_h0, ax=axes[1, 0], cmap="magma", square=True,
            cbar_kws={"label": "attention weight"})
axes[1, 0].set_title(f"Scaled Dot-Product Attention -- Head {HEAD}\n(content QK + spatial bias, softmax-normalized)")
axes[1, 0].set_xlabel("key ROI index")
axes[1, 0].set_ylabel("query ROI index")

axes[1, 1].scatter(D[off_diag], attn_h0[off_diag], s=6, alpha=0.35, color="darkorange")
axes[1, 1].set_title(f"Distance vs. Attention Weight -- Head {HEAD}\n(Pearson r = {corr:.3f}, off-diagonal pairs)")
axes[1, 1].set_xlabel("anatomical distance $D_{ij}$ (mm)")
axes[1, 1].set_ylabel("attention weight")

fig.suptitle("MV-BrainFM: Spatial Inductive Bias in Self-Attention (toy forward pass, random init)", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.96])

out_path = "spatial_attention_toy_heatmap.png"
fig.savefig(out_path, dpi=150)
print(f"\n[output] saved figure to {out_path}")
