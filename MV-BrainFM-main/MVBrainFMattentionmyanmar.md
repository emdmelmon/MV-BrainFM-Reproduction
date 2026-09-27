# MV-BrainFM `attention.py` — AI Algorithm ရှုထောင့်မှ တစ်ပိုဒ်ချင်း ရှင်းလင်းချက်

---

## ၀။ အရင်ဆုံး — ဒီ file တစ်ခုလုံးရဲ့ "အယူအဆ" (concept first)

သာမန် Transformer မှာ token တွေက စာလုံးတွေဖြစ်ပြီး၊ ဘယ် token က ဘယ်နေရာမှာရှိလဲဆိုတာကို **positional encoding** နဲ့ ပြောပြရတယ်။

MV-BrainFM မှာ token တစ်ခုချင်းစီက **ဦးနှောက် ROI (Region of Interest) တစ်ခု** ဖြစ်တယ်။ ROI တွေမှာ စာလုံးလို "အစီအစဉ် (order)" မရှိဘူး — ဒါပေမဲ့ **သုံးဖက်မြင် အာကာသ တည်နေရာ (x, y, z in MNI mm)** ရှိတယ်။ ဒါကြောင့် ဒီ file က မေးခွန်းနှစ်ခုကို ဖြေဖို့ ရေးထားတာ —

| မေးခွန်း | ဖြေရှင်းချက် | Code ထဲက class |
|---|---|---|
| ROI တစ်ခုက ဘယ်နေရာမှာရှိလဲ? (absolute position) | 3D coordinate ကို Random Fourier Feature နဲ့ embedding ပြောင်း | `RandomFourierPositionalEncoding` |
| ROI နှစ်ခုကြား ဘယ်လောက်ဝေးလဲ? (relative position) | အကွာအဝေး D(i,j) ကို Gaussian bias အဖြစ် attention logits ထဲ ထည့်ပေါင်း | `CoordEncoder` + `DistBiasedSelfAttention` |

ဒါဟာ NLP ထဲက **relative positional bias / ALiBi** သဘောတရားကို ဦးနှောက်ရဲ့ **anatomical space** ဆီ ကူးပြောင်းလိုက်တာပါ။

နောက်ထပ် အရေးအကြီးဆုံး design point တစ်ခုက **multi-atlas (MV = Multi-View)** ဖြစ်တယ်။ AAL-116 မှာ node ၁၁၆ ခု၊ CC200 မှာ ၂၀၀၊ Schaefer မှာ ၄၀၀ — အရေအတွက်လည်း မတူ၊ အကွာအဝေး scale လည်း မတူဘူး။ ဒီ code က **normalized distance unit (dmax ရဲ့ အချိုး)** နဲ့ parameter တွေကို သင်ယူစေတဲ့အတွက် head တစ်ခုတည်းက atlas အားလုံးမှာ "အနီးအနား ဆက်သွယ်မှု" ဆိုတဲ့ အဓိပ္ပာယ်တူတူ ကိုင်နိုင်တယ်။

---

## ၁။ Imports (lines 1–8)

```python
from models.disease_names import name2n_nodes
from data.data import get_3d_coor
```

- `name2n_nodes` — atlas နာမည် → node အရေအတွက် (ဥပမာ `{"aal116": 116, "cc200": 200, ...}`) mapping dictionary။
- `get_3d_coor(name)` — အဲဒီ atlas ရဲ့ ROI centroid coordinate `[N, 3]` ကို ပြန်ပေးတဲ့ function။

**AI ရှုထောင့်**: ဒီနှစ်ခုက model ကို "atlas-aware" ဖြစ်စေတဲ့ အခြေခံ metadata ဖြစ်တယ်။ Model က atlas နာမည် (string) တစ်ခုကိုပဲ လက်ခံပြီး ကျန်တာအားလုံး အလိုအလျောက် ချိန်ညှိသွားတယ်။

---

## ၂။ `pairwise_dist(xyz)` (lines 11–14)

```python
diff = xyz[:, None, :] - xyz[None, :, :]   # [N,N,3]
D = torch.linalg.norm(diff, dim=-1)        # [N,N]
```

**လုပ်ဆောင်ချက်**: ROI အားလုံးအတွက် တစ်ခုနဲ့တစ်ခုကြား **Euclidean distance matrix** `D` ကို တွက်တယ်။

**နည်းပညာ**: `[:, None, :]` နဲ့ `[None, :, :]` က broadcasting trick ဖြစ်တယ် — `[N,1,3]` နဲ့ `[1,N,3]` ကို နုတ်လိုက်တာနဲ့ `[N,N,3]` ရလာပြီး၊ နောက်ဆုံး axis ကို L2 norm ယူတော့ `D[i,j] = ||xyz_i − xyz_j||₂` ရတယ် (ယူနစ်က MNI mm)။

**AI အဓိပ္ပာယ်**: ဒါက graph တစ်ခုရဲ့ **geometric adjacency** ပါ။ သာမန် GNN မှာ adjacency A ကို FC correlation နဲ့ တည်ဆောက်ပေမဲ့၊ ဒီမှာက **anatomical prior** အနေနဲ့ သီးခြားထည့်တာဖြစ်တယ်။

> ⚠️ ဒါက **O(N²) memory** ဖြစ်တယ်။ N=400 ဆိုရင် ပြဿနာမရှိပေမဲ့ node များလာရင် သတိထားရမယ်။

---

## ၃။ `CoordEncoder` — Gaussian Distance Bias Generator (lines 16–147)

### ၃.၁ အယူအဆ (concept)

Attention head တစ်ခုချင်းစီကို **"အကွာအဝေး filter" တစ်ခုစီ** ပေးလိုက်တာပါ။

$$b_h(i,j) = \alpha_h \cdot \left( -\frac{(D_{ij} - \mu_h)^2}{2\sigma_h^2} \right) + \beta_h$$

ဒီ bias ကို attention logits ထဲ **ပေါင်းထည့်** လိုက်တဲ့အခါ softmax ရဲ့ exponential ကြောင့် —

$$\text{attn}(i,j) \propto \exp(\text{logit}) \cdot \exp(b_h(i,j)) = \text{logit မူလ} \times \underbrace{\text{Gaussian kernel}}_{\text{multiplicative gate}}$$

ဆိုလိုတာက **logit space မှာ ပေါင်းတာ = probability space မှာ မြှောက်တာ**။ ဒါကြောင့် ဒါဟာ soft gate / soft mask တစ်ခုပါ။

**Head specialization**:

| $\mu_h$ တန်ဖိုး | အဲဒီ head လုပ်တဲ့အလုပ် |
|---|---|
| သေးတယ် (≈0.05·dmax) | **Local / short-range** — အနီးအနား ROI တွေကြား ဆက်သွယ်မှု (functional module အတွင်း) |
| အလယ်အလတ် | Mid-range — network တစ်ခုအတွင်း |
| ကြီးတယ် (≈0.95·dmax) | **Long-range** — ဦးနှောက်တစ်ဖက်နဲ့တစ်ဖက် (inter-hemispheric), DMN လို ဝေးကွာဆက်သွယ်မှု |

ဒါက CNN ရဲ့ multi-scale receptive field သဘောကို attention ထဲမှာ **သင်ယူနိုင်တဲ့ ပုံစံ** နဲ့ အစားထိုးလိုက်တာဖြစ်တယ်။

### ၃.၂ `__init__` (lines 31–97)

**(က) Atlas အားလုံးအတွက် distance matrix ကို ကြိုတွက် (lines 45–70)**

```python
atlas2xyz = {name: get_3d_coor(name) for name in name2n_nodes.keys()}
...
self.register_buffer(f"D__{safe}", D)
self.register_buffer(f"dmax__{safe}", torch.tensor(dmax))
```

- Atlas တိုင်းရဲ့ `D` နဲ့ `dmax` (အများဆုံးအကွာအဝေး) ကို **တစ်ကြိမ်တည်း ကြိုတွက်** ထားတယ် → training loop တိုင်းမှာ ပြန်မတွက်ရတော့ဘူး (compute optimization)။
- `register_buffer` သုံးရခြင်းအကြောင်း — buffer တွေဟာ:
  1. `model.to("cuda")` လုပ်ရင် အလိုအလျောက် လိုက်ပါသွားတယ်
  2. `state_dict()` ထဲ သိမ်းတယ် (checkpoint မှာ ပါတယ်)
  3. **gradient မယူဘူး** — ဒါက fixed anatomical fact ဖြစ်လို့ သင်ယူစရာ မလိုဘူး

  Parameter နဲ့ Buffer ရဲ့ ကွာခြားချက်က ဒီနေရာမှာ အလွန်အရေးကြီးတယ်။
- `dmax + 1e-8` — နောက်ပိုင်း စားရာမှာ zero-division မဖြစ်အောင် ကာကွယ်တာ။

**(ခ) Head parameter တွေကို normalized unit နဲ့ သိမ်း (lines 72–97)**

ဒါက ဒီ paper ရဲ့ **အဓိက novelty** ပါ:

```python
init_mu_frac = torch.linspace(0.05, 0.95, steps=self.n_heads)
p = init_mu_frac.clamp(1e-4, 1 - 1e-4)
self.mu_frac_logit = nn.Parameter(torch.log(p) - torch.log(1 - p))   # logit space
self.sigma_frac_unconstrained = nn.Parameter(torch.log(torch.exp(init_sigma_frac) - 1.0))
self.log_alpha = nn.Parameter(torch.zeros(n_heads))
self.beta = nn.Parameter(torch.zeros(n_heads))
```

| Parameter | သိမ်းထားတဲ့ space | forward မှာ ပြန်ပြောင်း | ဘာလို့? |
|---|---|---|---|
| `mu_frac_logit` | logit | `sigmoid()` → (0,1) | μ က dmax ရဲ့ အချိုးဖြစ်လို့ 0–1 အတွင်း ကန့်သတ်ဖို့ |
| `sigma_frac_unconstrained` | softplus-inverse | `softplus()` → >0 | σ (စံသွေဖည်ချက်) က အနုတ် မဖြစ်ရဘူး |
| `log_alpha` | log-ish | `softplus()` → >0 | bias ရဲ့ အား (strength) — အနုတ်ဖြစ်ရင် Gaussian က ပြောင်းပြန်ဖြစ်သွားမယ် |
| `beta` | raw | ဘာမှမလုပ် | head တစ်ခုချင်းရဲ့ baseline offset (bias အားလုံးကို တင်/ချ) |

**ဘာလို့ constraint ကို reparameterization နဲ့ လုပ်လဲ?**
Optimizer (Adam) က unconstrained space မှာပဲ အလုပ်လုပ်နိုင်တယ်။ σ > 0 ကို force ချင်ရင် clipping လုပ်ရင် gradient ပျက်တတ်တယ်။ ဒါကြောင့် unconstrained parameter ကို သိမ်းပြီး forward မှာ smooth, differentiable ဖြစ်တဲ့ `sigmoid` / `softplus` နဲ့ ပြန်ပြောင်းတာ — ဒါက VAE ရဲ့ reparameterization trick နဲ့ တူတဲ့ စဉ်းစားပုံပါ။

**Initialization ရဲ့ အဓိပ္ပာယ်**: `linspace(0.05, 0.95, H)` က head တွေကို အကွာအဝေး spectrum တစ်လျှောက် **အညီအမျှ ဖြန့်ချ** လိုက်တာ။ σ = dmax/6 က Gaussian တစ်ခုရဲ့ ±3σ က range တစ်ခုလုံးကို ဖုံးအုပ်တဲ့ classic heuristic ဖြစ်တယ် — အစပိုင်းမှာ head တွေ အလွန်ကျဉ်းပြီး gradient မရတာမျိုး မဖြစ်အောင်။

> 📝 `dmaxs` နဲ့ `dmax_ref` (lines 79–80) ကို တွက်ထားပေမဲ့ **ဘယ်နေရာမှာမှ မသုံးဘူး** — docstring ထဲက `centers`, `sigma` argument တွေ ဖယ်လိုက်တဲ့အခါ ကျန်ခဲ့တဲ့ dead code ဖြစ်တယ်။

### ၃.၃ `forward(atlas_name)` (lines 99–133)

```python
mu    = (torch.sigmoid(self.mu_frac_logit) * dmax).view(H,1,1)
sigma = (F.softplus(self.sigma_frac_unconstrained)+1e-6) * dmax
alpha = F.softplus(self.log_alpha) + 1e-6

gauss = -0.5 * ((D.unsqueeze(0) - mu) ** 2) / (sigma ** 2)   # [H,N,N]
bias  = alpha * gauss + beta                                  # [H,N,N]
```

**အဆင့်ဆင့်**:
1. Atlas နာမည်နဲ့ ကိုက်ညီတဲ့ `D`, `dmax` buffer ကို ဆွဲထုတ်
2. Unconstrained parameter → constrained (sigmoid / softplus)
3. **Normalized → actual scale**: `mu = mu_frac × dmax`, `sigma = sigma_frac × dmax`
   → ဒါကြောင့် atlas ကြီး (dmax ကြီး) မှာလည်း head ၀ က "အနီးဆုံး ၅%" ကိုပဲ ကြည့်တယ်။ **Scale-invariant** ဖြစ်သွားတယ်။
4. `[H,1,1]` နဲ့ `[1,N,N]` ကို broadcasting လုပ်ပြီး `[H,N,N]` bias ထုတ်

**Output**: `[H, N, N]` — head တစ်ခုချင်းစီအတွက် ROI-ROI bias matrix။

### ၃.၄ `_safe_name` (lines 135–147)

`register_buffer` က attribute name အဖြစ် သုံးလို့ရတဲ့ string ပဲ လက်ခံတယ် (`.` သို့ `-` ပါလို့မရ)။ ဒါကြောင့် `"schaefer-200"` → `"schaefer_200"` လို ပြောင်းပေးတဲ့ utility ဖြစ်တယ်။ Algorithm နဲ့ မဆိုင်တဲ့ engineering detail ပါ။

---

## ၄။ `DistBiasedSelfAttention` (lines 152–309)

### ၄.၁ `__init__` (lines 157–181)

```python
self.dk = d_model // n_heads
self.Wq, self.Wk, self.Wv, self.Wo = ...   # bias=False
self.W_gate = nn.Linear(d_model, d_model, bias=False)
self.attn_norm, self.ffn_norm = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
self.bias_module = CoordEncoder(d_model, n_heads) if bias_module is None else bias_module
```

- သာမန် Multi-Head Attention ရဲ့ ပစ္စည်းအားလုံး ပါတယ်။ `bias=False` က Transformer မှာ ရိုးရိုးထုံးစံ — LayerNorm က mean shift ကို ကိုင်ပြီးသားမို့ bias ထပ်မလိုဘူး။
- `bias_module` ကို ပြင်ပက ထည့်လို့ရအောင် ထားတာက **layer အားလုံးကြား CoordEncoder ကို မျှသုံးဖို့** ဖြစ်တယ် (parameter မထပ်အောင်)။
- `self.mask`, `self.attn` — forward မှာ သိမ်းထားပြီး နောက်ပိုင်း **XAI / attention visualization** အတွက် ပြန်ထုတ်ကြည့်ဖို့။ (မင်းရဲ့ saliency-based XAI အလုပ်နဲ့ တိုက်ရိုက် ဆက်စပ်တဲ့ hook ပါ။)

> 📝 `self.gate_alpha` (line 177) ကို ကြေညာထားပေမဲ့ forward မှာ **လုံးဝ မသုံးဘူး**။

### ၄.၂ `_build_additive_mask` (lines 183–221)

```python
add = torch.zeros(B, H, N, N)
# bool mask → BIG_NEG နဲ့ ဖြည့်၊ float mask → တိုက်ရိုက် ပေါင်း
if is_causal:
    causal = torch.ones((N,N), dtype=torch.bool).triu(1)
    add = add.masked_fill(causal, BIG_NEG)
```

**အယူအဆ**: masking ကို "ဒီနေရာကို မကြည့်နဲ့" လို့ ပြောချင်ရင် logit ကို အလွန်သေးတဲ့ ဂဏန်း (`BIG_NEG = -1e8`) ဖြစ်အောင်လုပ်လိုက်ရုံပဲ — softmax ပြီးရင် အဲဒီ weight က ≈ 0 ဖြစ်သွားမယ်။

**`-inf` မသုံးဘဲ `-1e8` သုံးရခြင်း**: fp16 (half precision) မှာ `-inf` က `0 × inf = NaN` ဖြစ်စေတတ်တယ်။ row တစ်ခုလုံး mask ဖြစ်သွားရင် softmax က NaN ထုတ်တယ်။ `-1e8` က finite ဖြစ်လို့ ဒီပြဿနာ မရှိဘူး — mixed-precision training အတွက် လက်တွေ့ကျတဲ့ ရွေးချယ်မှုပါ။

Mask ၃ မျိုးကို ပံ့ပိုးတယ် —
- `src_mask` — structural mask (2D/3D/4D shape အားလုံး ကိုင်နိုင်)
- `key_padding_mask` — batch ထဲ atlas အရွယ်မတူတဲ့အခါ padding node တွေကို ဖျောက်
- `is_causal` — အထက်တြိဂံ mask (ROI graph မှာ ပုံမှန်မလိုဘူး၊ ဒါပေမဲ့ API ပြည့်စုံအောင်)

### ၄.၃ `_pad_gate_to_tokens` (lines 223–239)

BrainGFM ပုံစံအတိုင်း sequence ရှေ့မှာ **`[parc]` special token** ထည့်ထားရင် bias matrix က `[N0, N0]` ဖြစ်ပြီး logits က `[N, N]` (N = N0 + 1) ဖြစ်နေမယ် — shape မကိုက်ဘူး။ ဒီ function က bias ကို `[N,N]` အထိ ချဲ့ပြီး special token ရဲ့ row/column တွေကို `1.0` (ဘာမှ မထိန်းချုပ်ဘူး) ထားပေးတယ်။

> ⚠️ ဒီ function ကို **forward ထဲမှာ ဘယ်တော့မှ မခေါ်ဘူး**။ ဒါကြောင့် အခု code အတိုင်းဆိုရင် special token ထည့်လိုက်တာနဲ့ line 295 (`logits + rel_bias`) မှာ shape error တက်လိမ့်မယ်။ Special token သုံးမယ်ဆိုရင် ဒီနေရာ ပြင်ဖို့လိုတယ်။

### ၄.၄ `_gather_bias_with_ids` (lines 241–255)

```python
sel_rows = torch.gather(rel_bias, dim=2, index=idx_row)   # row အရင်ရွေး
gate     = torch.gather(sel_rows, dim=3, index=idx_col)   # ပြီးမှ column ရွေး
```

**ဘာအတွက်လဲ?** — **Masked Autoencoder (MAE) style pretraining** အတွက်ပါ။ Node အားလုံးထဲက အချို့ (`ids_keep`) ကိုပဲ ကျန်ခဲ့ပြီး ကျန်တာဖျောက်တဲ့အခါ၊ bias matrix ကိုလည်း **row နဲ့ column နှစ်ဖက်စလုံး** တစ်သမတ်တည်း ဖြတ်ထုတ်ရမယ်။

Row သီးသန့်၊ column သီးသန့် ဆက်တိုက် gather လုပ်တာက `[N0,N0] → [nk,N0] → [nk,nk]` ဆိုတဲ့ လမ်းကြောင်းဖြစ်ပြီး၊ sample တစ်ခုချင်းစီ `ids_keep` မတူတဲ့အခါ (batch-wise random masking) မှန်ကန်စွာ အလုပ်လုပ်တယ်။ `[B, nk, nk]` ကို indexing နဲ့ တိုက်ရိုက် ဆွဲလို့မရလို့ ဒီနည်း သုံးရတာပါ။

### ၄.၅ `forward` (lines 257–309) — အဓိကအပိုင်း

**အဆင့် ၁ — QKV projection (lines 266–268)**
```python
q = self.Wq(x).view(B, N, H, dk).transpose(1, 2)   # [B,H,N,dk]
```
`d_model` ကို head H ခုအဖြစ် ခွဲ (`view`) ပြီး head dimension ကို ရှေ့တင် (`transpose`) — standard MHA ပါ။

**အဆင့် ၂ — Distance bias ထုတ် (lines 271–282)**
```python
base_bias = self.bias_module(name)            # [H,N0,N0]
rel_bias  = base_bias.unsqueeze(0).expand(B, -1, -1, -1)   # [B,H,N0,N0]
if ids_keep is not None:
    rel_bias = self._gather_bias_with_ids(rel_bias, ids_keep)
self.mask = rel_bias
```
`expand` က memory အသစ် **မယူဘူး** (stride 0 view ပဲ) — batch ကြီးရင် သိသိသာသာ သက်သာတယ်။ `name` မပေးရင် bias မသုံးဘဲ သာမန် attention ဖြစ်သွားတယ် (ablation study လုပ်ဖို့ အဆင်ပြေတယ်)။

**အဆင့် ၃ — Attention တွက် (lines 285–299)**
```python
logits = q @ k.transpose(-1,-2) / sqrt(dk)   # scaled dot-product
logits = logits + add_mask                    # padding/causal
logits = logits + rel_bias                    # ← distance-aware ဖြစ်တဲ့ နေရာ
attn   = torch.softmax(logits, dim=-1)
```
ဒီ **line ၃ ကြောင်း** ကပဲ ဒီ model ကို "Distance-Aware Self-Attention" ဖြစ်စေတာပါ။ `√dk` နဲ့ စားတာက dot product ရဲ့ variance ကို ထိန်းပြီး softmax saturate မဖြစ်အောင် (gradient မပျောက်အောင်) ကာကွယ်တဲ့ ပုံမှန် လုပ်ထုံးဖြစ်တယ်။

**အဆင့် ၄ — Output နဲ့ residual (lines 302–308)**
```python
out = attn @ v
out = out.transpose(1,2).contiguous().view(B, N, d_model)     # head ပြန်ပေါင်း
out = self.attn_norm(x + self.dropout(out * torch.sigmoid(self.W_gate(x))))
out = self.ffn_norm(x + self.dropout(self.Wo(out)))
```
- `out * sigmoid(W_gate(x))` — **GLU (Gated Linear Unit) ပုံစံ gating**။ Input `x` ကနေ တွက်ထုတ်တဲ့ [0,1] gate နဲ့ attention output ကို channel-wise ချိန်ညှိတယ်။ "ဒီ feature channel ကို ဘယ်လောက် ယုံရမလဲ" ဆိုတာ node အလိုက် သင်ယူတာပါ။
- Residual + LayerNorm (post-norm ပုံစံ) နှစ်ထပ်။

> ⚠️ သတိထားစရာ ၃ ချက်:
> 1. Class docstring က "multiplicative gate in [0,1] … softmax → multiply by gate → renormalize" လို့ ဆိုပေမဲ့ **code က gate ကို logit ထဲ ပေါင်းရုံပဲ** လုပ်တယ်။ Docstring က ဟောင်းနေပြီ (သို့) မူလ design ကျန်ခဲ့တာ။ သင်္ချာအရ ဒီနှစ်ခုက အနီးစပ်ဆုံး ညီပေမဲ့ (softmax ရဲ့ normalization ကွာတယ်) အတိအကျ မတူဘူး။
> 2. `self.ffn_norm` လို့ နာမည်ပေးထားပေမဲ့ **FFN (feed-forward network) မရှိဘူး** — `Wo` linear တစ်ခုပဲ ရှိတယ်။ Transformer block ပုံမှန်မှာ `Linear(d→4d) → GELU → Linear(4d→d)` ရှိရမယ်။ ဒါက capacity အတော်လျော့သွားစေတယ်။
> 3. ဒုတိယ residual က `out + ...` မဟုတ်ဘဲ **`x + ...`** ဖြစ်နေတယ်။ ဒါကြောင့် ပထမ sublayer ရဲ့ ရလဒ်က `Wo` ကနေ တစ်ဆင့်ပဲ ရောက်တယ် — ရည်ရွယ်ချက်ရှိရှိလား၊ typo လားဆိုတာ author ကို မေးသင့်တဲ့ အချက်ပါ။

---

## ၅။ `RandomFourierPositionalEncoding` (lines 312–365)

### ၅.၁ အယူအဆ — ဘာလို့ coordinate ကို တိုက်ရိုက် မသုံးလဲ?

`(x,y,z)` ကို MLP ထဲ တိုက်ရိုက်ထည့်ရင် **spectral bias** ပြဿနာ ဖြစ်တယ် — neural network တွေက low-frequency function တွေကိုပဲ လွယ်လွယ်သင်ယူပြီး၊ နီးကပ်တဲ့ ROI နှစ်ခုကြား သေးငယ်တဲ့ ကွာခြားချက်ကို ခွဲခြားမရဘူး။

**ဖြေရှင်းချက် (Tancik et al., 2020 "Fourier Features")**: coordinate ကို sin/cos frequency အမျိုးမျိုးနဲ့ ပြောင်းလိုက်ရင် network က high-frequency detail ကို သင်ယူနိုင်လာတယ်။ NeRF မှာသုံးတဲ့ နည်းလမ်းအတိုင်းပါပဲ။

### ၅.၂ `__init__` (lines 324–340)

```python
self.B = nn.Parameter(torch.randn(n_frequencies, 3), requires_grad=True)
nn.init.kaiming_normal_(self.B)

self.mlp = nn.ModuleDict({
    atlas: nn.Linear(name2n_nodes[atlas], d_model) for atlas in name2n_nodes
})
self.proj = nn.Linear(2 * n_frequencies, d_model)
```

- **`self.B` [K,3]** — random frequency matrix။ မူရင်း RFF paper မှာ fixed ထားတယ်၊ ဒီမှာက `requires_grad=True` နဲ့ **သင်ယူနိုင်** အောင် လုပ်ထားတယ် → ဦးနှောက် data ကို အံဝင်တဲ့ frequency တွေ model ကိုယ်တိုင် ရှာနိုင်တယ်။
- **`self.mlp` (ModuleDict)** — ဒါက အရေးကြီးတယ်: atlas တစ်ခုချင်းစီအတွက် **သီးခြား input projection**။ Input `x` က `[B, N, N]` **FC (functional connectivity) matrix** ဖြစ်ပြီး၊ ROI တစ်ခုချင်းရဲ့ "ကျန် ROI အားလုံးနဲ့ correlation vector" (အလျား N) ကို `d_model` ဆီ ချုံ့ပေးတယ်။ Atlas ကွဲရင် N ကွဲလို့ layer ကွဲရတာပါ။ **ဒါက multi-atlas model တွေမှာ ပုံမှန်သုံးတဲ့ "atlas-specific input head + shared transformer body" pattern ဖြစ်တယ်။**
- `self.proj` — `[sin; cos]` ပေါင်း `2K` ဖက်ကနေ `d_model` ဆီ ပြောင်း။

### ၅.၃ `forward` (lines 342–365)

```python
x   = self.mlp[name](x)                          # [B,N,N] → [B,N,d_model]
proj = 2 * math.pi * (xyz @ self.B.T)            # [N,3] @ [3,K] → [N,K]
pe   = self.proj(torch.cat([sin(proj), cos(proj)], dim=-1))   # [N,d_model]
...
emb = x + pe
return self.dropout(emb)
```

**အဆင့်ဆင့်**:
1. FC feature ကို `d_model` ဆီ ပြောင်း
2. Coordinate ကို `B` နဲ့ ပရိုဂျက်လုပ်ပြီး `2π` နဲ့ မြှောက် → frequency K ခု
3. `sin` နဲ့ `cos` နှစ်ခုစလုံး ယူပြီး concat → `[N, 2K]`。 နှစ်ခုလုံး လိုတဲ့အကြောင်းက **phase information** ကို ထိန်းဖို့ (sin တစ်ခုတည်းဆို coordinate နှစ်ခုက တန်ဖိုးတူနိုင်တယ်)
4. `ids_keep` ရှိရင် PE ကိုပါ တူညီတဲ့ node တွေအတိုင်း gather (MAE masking နဲ့ ကိုက်ညီအောင်)
5. **`x + pe`** — Transformer ရဲ့ classic additive positional encoding
6. Dropout — regularization

**AI အဓိပ္ပာယ်**: ဒါက ROI တစ်ခုကို "**ဘယ်လို လှုပ်ရှားလဲ (FC feature)**" + "**ဘယ်နေရာမှာ ရှိလဲ (RFF spatial code)**" နှစ်ခုပေါင်းတဲ့ representation ဖြစ်စေတယ်။

---

## ၆။ တစ်ခုလုံး ပေါင်းစပ် Data Flow

```
FC matrix [B, N, N]  +  atlas name
        │
        ▼
RandomFourierPositionalEncoding
   ├── mlp[atlas]: [B,N,N] → [B,N,d]      (atlas-specific input head)
   └── RFF(xyz):   [N,3] → [N,d]           (absolute 3D position)
        │  x + pe
        ▼
   [B, N, d]  ────────────────┐
        │                     │
        ▼                     │
DistBiasedSelfAttention       │  CoordEncoder(atlas)
   ├── q,k,v projection       │     └── D[N,N] → Gaussian bias [H,N,N]
   ├── logits = qkᵀ/√dk  ◄────┘        (relative 3D distance)
   ├── logits += add_mask + rel_bias
   ├── attn = softmax(logits)
   ├── out = attn @ v
   ├── out = LN(x + dropout(out ⊙ σ(W_gate·x)))
   └── out = LN(x + dropout(Wo·out))
        │
        ▼
   [B, N, d]  → (နောက် layer / classifier head)
```

**အနှစ်ချုပ်**: Absolute position က *input* ဘက်ကနေ၊ relative distance က *attention* ဘက်ကနေ — spatial prior ကို **နှစ်လမ်းစလုံးက** ထည့်သွင်းထားတယ်။ ဒါက ဒီ architecture ရဲ့ ဗဟိုအယူအဆပါ။

---

## ၇။ သတိပြုသင့်သော အချက်များ (code review ရှုထောင့်)

| အချက် | တည်နေရာ | မှတ်ချက် |
|---|---|---|
| `dmax_ref`, `dmaxs` မသုံး | lines 79–80 | Dead code |
| `self.gate_alpha` မသုံး | line 177 | Dead parameter — checkpoint ထဲ ပါသွားမယ် |
| `_pad_gate_to_tokens` မခေါ် | lines 223–239 | Special token သုံးရင် shape error တက်မယ် |
| Docstring နဲ့ code မကိုက် | lines 154–155, 297 | "multiplicative gate + renormalize" မလုပ်တော့ဘူး |
| FFN မရှိ | line 308 | `ffn_norm` ဆိုတဲ့ နာမည်နဲ့ လွဲနေတယ် |
| ဒုတိယ residual က `x` | line 308 | `out` ဖြစ်သင့်လား စစ်သင့်တယ် |
| `x_norm` comment out | line 263 | Pre-norm → post-norm ပြောင်းထားတယ် (training stability အပေါ် သက်ရောက်မှုရှိ) |
| `d_model` argument မသုံး | `CoordEncoder.__init__` | Signature ကိုက်အောင်ပဲ ထားတာ |

---

## ၈။ မင်းရဲ့ CrossAtlasFusion / DASA နဲ့ ချိတ်ဆက်နိုင်တဲ့ အချက်များ

1. **Normalized distance unit** — atlas ၃ ခု (AAL-116, CC200, Schaefer) ကို head တစ်စုံတည်းနဲ့ ကိုင်ချင်ရင် ဒီ trick က တိုက်ရိုက် သုံးလို့ရတယ်။
2. **Additive bias in logit space** — မင်းရဲ့ cross-atlas attention gating မှာ multiplicative gate အစား logit-space bias အဖြစ် ပြောင်းကြည့်ရင် gradient flow ပိုတည်ငြိမ်နိုင်တယ်။
3. **`self.attn` သိမ်းထားခြင်း** — မင်းလုပ်နေတဲ့ gradient saliency XAI နဲ့ တွဲပြီး "ဘယ် distance regime က ASD ခွဲခြားရာမှာ အရေးကြီးလဲ" ဆိုတာ head-wise μ တန်ဖိုးတွေကနေ တိုက်ရိုက် ဖတ်လို့ရတယ် — ဒါက အလွန်ကောင်းတဲ့ interpretability angle ပါ။
4. **SC-FC coupling နဲ့ ဆက်စပ်မှု** — မင်းသုံးတဲ့ `A = α·FC + (1−α)·SC` က structural prior ကို adjacency မှာ ထည့်တာ။ ဒီ code က ထို့အတူ **geometric prior** ကို attention မှာ ထည့်တာ — သဘောတရားချင်း တူပြီး၊ နှစ်ခုပေါင်းစပ်လို့ ရနိုင်တယ်။
