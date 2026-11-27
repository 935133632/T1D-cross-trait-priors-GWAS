"""Deep T1D prior, version 2 (adds to v1: LD-sparse attention, AlphaGenome functional features, T1D task weighting). Named PleioMambaGWAS in the manuscript.
v1: trait cross-attention + bidirectional Mamba-2 (pure PyTorch SSD implementation) + spike-and-slab likelihood output.
(v1 had no LD-sparse attention; LD entered only through the LD score and the distance between SNPs.)

For each SNP and target trait t:
  trait token j (15 auxiliary traits, j != t, with data): [log1p|Z_j|, rg(t,j), intercept(t,j)] + trait identity embedding
  query = MLP(rg vector and intercept vector between the target and each trait) -> cross-attention pooled into a SNP representation
  + MAF, LD score, distance to the previous SNP
Along the genome: SNPs sorted by position, several bidirectional Mamba-2 layers (whole-segment context)
Output: pi_i (probability of a non-zero effect) and sigma2_i (effect variance), trained on the spike-and-slab mixture likelihood of the target Z:
  z_i ~ (1-pi_i) N(0, c_t) + pi_i N(0, c_t + sigma2_i * s_t)   (c_t = target LDSC intercept, s_t = learnable trait scale)
The target trait's Z is never an input. Prior score = pi_i * sigma2_i (expected extra chi2).
Settings: ZS = trained with the 15 auxiliary traits as targets only (no T1D); MT = auxiliary + T1D.
Cross-validation: K chromosome-group folds (as in the XGBoost ablations; K = 22 is leave one chromosome out).
Usage: python -I 13_mamba_v2.py [--folds 6] [--setting ZS,MT] [--epochs 8] [--maxfold N] [--tag _v2]
"""
import argparse, json, math, time, os
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

ap = argparse.ArgumentParser()
ap.add_argument("--folds", type=int, default=6); ap.add_argument("--setting", default="ZS,MT")
ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--maxfold", type=int, default=99)
ap.add_argument("--seg", type=int, default=8192); ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--d", type=int, default=64); ap.add_argument("--layers", type=int, default=3)
ap.add_argument("--tag", default="_v2")
ap.add_argument("--ld", type=int, default=1); ap.add_argument("--ag", type=int, default=1)
ap.add_argument("--K", type=int, default=24); ap.add_argument("--t1d_w", type=int, default=4)
a = ap.parse_args()
torch.manual_seed(2026); np.random.seed(2026)
dev = "cuda" if torch.cuda.is_available() else "cpu"
R = "."
AUX = ["HT_2026", "HT_Sakaue", "RA", "SLE", "CEL", "VIT", "IBD", "PSO", "MS", "ACNE", "PSC", "SSC", "PBC", "JIA", "GRAVES"]
TRAITS = AUX + ["T1D"]; J = len(AUX)

# ---------------- Data ----------------
d = pd.read_csv(f"{R}/work/model/features_hm3.tsv.gz", sep="\t",
                usecols=["SNP", "CHR", "BP", "T1D_Z", "T1D_P", "MAF", "L2"] + [f"Z_{t}" for t in AUX])
d = d.sort_values(["CHR", "BP"]).reset_index(drop=True)
rg = pd.read_csv(f"{R}/results/ldsc/rg_matrix.tsv", sep="\t", index_col=0)
it = pd.read_csv(f"{R}/results/ldsc/intercept_matrix.tsv", sep="\t", index_col=0)
Zall = np.column_stack([d[f"Z_{t}"].to_numpy() for t in AUX] + [d.T1D_Z.to_numpy()]).astype(np.float32)  # N x 16
A = torch.tensor(np.log1p(np.abs(np.nan_to_num(Zall[:, :J]))), device=dev)          # input |Z|
MISS = torch.tensor(np.isnan(Zall[:, :J]), device=dev)
ZT = torch.tensor(np.nan_to_num(Zall), device=dev); ZOK = torch.tensor(~np.isnan(Zall), device=dev)
gap = np.diff(d.BP.to_numpy(), prepend=0).astype(np.float32); gap[np.r_[True, d.CHR.to_numpy()[1:] != d.CHR.to_numpy()[:-1]]] = 0
BASE = torch.tensor(np.column_stack([d.MAF.fillna(0.2) * 2, np.log1p(d.L2.fillna(d.L2.median()).clip(lower=0)) / 5,
                                     np.log1p(np.clip(gap, 0, None)) / 12]).astype(np.float32), device=dev)
RG = torch.tensor(np.array([[0.0 if s == t else rg.loc[t, s] for s in AUX] for t in TRAITS], np.float32), device=dev)   # 16 x 15
IT = torch.tensor(np.array([[0.0 if s == t else it.loc[t, s] for s in AUX] for t in TRAITS], np.float32), device=dev)
CT = torch.tensor([max(it.loc[t, t], 1.0) for t in TRAITS], device=dev)               # LDSC intercept of each target
if a.ag:
    import glob
    ag = pd.concat([pd.read_parquet(f) for f in glob.glob(f"{R}/work/alphagenome/bulk/feat_*.parquet")]).drop_duplicates("SNP")
    agc = [c for c in ag if c.startswith("AG_")]
    agm = d[["SNP"]].merge(ag, on="SNP", how="left")[agc].to_numpy(np.float32)
    has = ~np.isnan(agm).all(1); agm = np.nan_to_num(agm)
    BASE = torch.cat([BASE, torch.tensor(np.column_stack([agm, has]).astype(np.float32), device=dev)], 1)
    print("AlphaGenome features:", len(agc), "| SNPs with scores:", int(has.sum()), flush=True)
    ## Selection-leakage fix (as in 03_xgb_multitask.py): with auxiliary trait t as target, keep AG features only for SNPs selected without t
    SEL = ["HT_2026", "HT_Sakaue", "RA", "SLE", "CEL", "VIT", "IBD", "PSO", "MS", "PSC", "SSC", "PBC", "JIA", "GRAVES"]
    rnd = d.SNP.isin(pd.read_csv(f"{R}/work/alphagenome/bulk/selected_snps.tsv", sep="	").query("set == 'random'").SNP).to_numpy()
    zs = np.nan_to_num(np.abs(np.column_stack([Zall[:, AUX.index(t)] for t in SEL])), nan=0.0)
    o = np.argsort(-zs, 1); t1 = np.take_along_axis(zs, o[:, :1], 1)[:, 0]; t2 = np.take_along_axis(zs, o[:, 1:2], 1)[:, 0]
    AG_AV = torch.ones((len(TRAITS), len(d)), dtype=torch.bool, device=dev)
    for k, t in enumerate(SEL): AG_AV[TRAITS.index(t)] = torch.tensor(rnd | (np.where(o[:, 0] == k, t2, t1) > 3), device=dev)
    AG0 = 3
NB = np.full((len(d), a.K), -1, np.int64); NR = np.zeros((len(d), a.K), np.float32)
if a.ld:
    pos = pd.Series(np.arange(len(d)), index=d.SNP)
    for c in range(1, 23):
        l = pd.read_csv(f"{R}/work/ld/chr{c}.ld.gz", sep=r"\s+", usecols=["SNP_A", "SNP_B", "R2"])
        l = l[l.SNP_A.isin(pos.index) & l.SNP_B.isin(pos.index)]
        i, j = pos[l.SNP_A].to_numpy(), pos[l.SNP_B].to_numpy(); r2 = l.R2.to_numpy(np.float32)
        e = pd.DataFrame({"i": np.r_[i, j], "j": np.r_[j, i], "r2": np.r_[r2, r2]}).sort_values(["i", "r2"], ascending=[True, False])
        e["k"] = e.groupby("i").cumcount(); e = e[e.k < a.K]
        NB[e.i, e.k] = e.j; NR[e.i, e.k] = e.r2
    print("LD neighbours: mean per SNP", round(float((NB >= 0).sum(1).mean()), 1), flush=True)
NB_t = torch.tensor(NB, device=dev); NR_t = torch.tensor(NR, device=dev)
chr_idx = {c: np.where(d.CHR.to_numpy() == c)[0] for c in range(1, 23)}
y_t1d = (d.T1D_P < 1e-4).to_numpy()
print("SNPs", len(d), "| device", dev, flush=True)

# ---------------- Mamba-2 (SSD, pure PyTorch, after ssd_minimal of Dao & Gu 2024) ----------------
def segsum(x):
    T = x.size(-1); x = x[..., None].expand(*x.shape, T)
    m = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), -1)
    x = x.masked_fill(~m, 0); s = torch.cumsum(x, dim=-2)
    m0 = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), 0)
    return s.masked_fill(~m0, -torch.inf)

def ssd(X, Aa, B, C, bl=64):
    """X: (b,L,h,p) A: (b,L,h) B,C: (b,L,h,n); L must be a multiple of bl"""
    b, L, h, p = X.shape; c = L // bl
    X, B, C = X.view(b, c, bl, h, p), B.view(b, c, bl, h, -1), C.view(b, c, bl, h, -1)
    Aa = Aa.view(b, c, bl, h).permute(0, 3, 1, 2)                       # b h c l
    Acs = torch.cumsum(Aa, -1)
    Ld = torch.exp(segsum(Aa))
    Yd = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C, B, Ld, X)
    dec = torch.exp(Acs[..., -1:] - Acs)
    st = torch.einsum("bclhn,bhcl,bclhp->bchpn", B, dec, X)
    st = torch.cat([torch.zeros_like(st[:, :1]), st], 1)
    dch = torch.exp(segsum(F.pad(Acs[..., -1], (1, 0))))
    st = torch.einsum("bhzc,bchpn->bzhpn", dch, st)[:, :-1]
    Yo = torch.einsum("bclhn,bchpn,bhcl->bclhp", C, st, torch.exp(Acs))
    return (Yd + Yo).reshape(b, L, h, p)

class Mamba2(nn.Module):
    def __init__(s, d, n=16, hp=32, expand=2, k=4):
        super().__init__(); di = d * expand; s.h = di // hp; s.hp = hp; s.n = n; s.di = di
        s.inp = nn.Linear(d, 2 * di + 2 * n + s.h)
        s.conv = nn.Conv1d(di + 2 * n, di + 2 * n, k, groups=di + 2 * n, padding=k - 1)
        s.Alog = nn.Parameter(torch.log(torch.linspace(1, 16, s.h))); s.D = nn.Parameter(torch.ones(s.h))
        s.dtb = nn.Parameter(torch.log(torch.expm1(torch.linspace(1e-3, 1e-1, s.h))))
        s.norm = nn.RMSNorm(di); s.out = nn.Linear(di, d)
    def forward(s, u):                                                   # u: b L d
        b, L, _ = u.shape
        z, xbc, dt = torch.split(s.inp(u), [s.di, s.di + 2 * s.n, s.h], -1)
        xbc = F.silu(s.conv(xbc.transpose(1, 2))[..., :L].transpose(1, 2))
        x, B, C = torch.split(xbc, [s.di, s.n, s.n], -1)
        dt = F.softplus(dt + s.dtb); Aa = -torch.exp(s.Alog) * dt         # b L h
        X = x.view(b, L, s.h, s.hp) * dt[..., None]
        Bh = B[:, :, None, :].expand(b, L, s.h, s.n); Ch = C[:, :, None, :].expand(b, L, s.h, s.n)
        y = ssd(X, Aa, Bh, Ch) + x.view(b, L, s.h, s.hp) * s.D[:, None]
        return s.out(s.norm(y.reshape(b, L, s.di) * F.silu(z)))

class BiBlock(nn.Module):
    def __init__(s, d): super().__init__(); s.f, s.b = Mamba2(d), Mamba2(d); s.n = nn.LayerNorm(d)
    def forward(s, x):
        h = s.n(x); return x + s.f(h) + s.b(h.flip(1)).flip(1)

class LDAttn(nn.Module):
    """Each SNP attends only to its top-K SNPs with r2 > 0.1 (1000G EUR), with r2 as an attention bias."""
    def __init__(s, d):
        super().__init__(); s.n = nn.LayerNorm(d); s.q, s.k, s.v = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d)
        s.wr = nn.Parameter(torch.tensor(2.0)); s.o = nn.Linear(d, d)
    def forward(s, x, nb, nr, nv):                                         # nb: b L K within-segment indices, nv: valid
        h = s.n(x); b, L, dd = h.shape; K = nb.shape[-1]
        kk = torch.gather(s.k(h), 1, nb.reshape(b, -1, 1).expand(-1, -1, dd)).view(b, L, K, dd)
        vv = torch.gather(s.v(h), 1, nb.reshape(b, -1, 1).expand(-1, -1, dd)).view(b, L, K, dd)
        lg = (s.q(h)[:, :, None, :] * kk).sum(-1) / math.sqrt(dd) + s.wr * nr
        lg = lg.masked_fill(~nv, -1e4); w = torch.softmax(lg, -1) * nv
        return x + s.o((w[..., None] * vv).sum(-2))

class Prior(nn.Module):
    def __init__(s, d=64, layers=3):
        super().__init__()
        s.tid = nn.Parameter(torch.randn(J, d) * 0.1)                     # input trait identity embedding
        s.kv = nn.Linear(3, d); s.q = nn.Sequential(nn.Linear(2 * J, d), nn.GELU(), nn.Linear(d, d))
        s.att_k, s.att_v = nn.Linear(d, d), nn.Linear(d, d)
        s.base = nn.Linear(BASE.shape[1] + 2, d)                                       # MAF, L2, gap + aggregates (max, weighted mean)
        s.blocks = nn.ModuleList([BiBlock(d) for _ in range(layers)])
        s.lds = nn.ModuleList([LDAttn(d) for _ in range(layers)]) if a.ld else None
        s.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        s.scale = nn.Parameter(torch.zeros(len(TRAITS)))
    def forward(s, a, miss, base, t, ldn=None):                                      # a, miss: b L J; t: target index
        b, L, _ = a.shape; r, c = RG[t], IT[t]                            # J
        tok = s.kv(torch.stack([a, r.expand_as(a), c.expand_as(a)], -1)) + s.tid   # b L J d
        mask = miss.clone()
        if t < J: mask[..., t] = True
        q = s.q(torch.cat([r, c]))                                         # d
        lg = (s.att_k(tok) * q).sum(-1) / math.sqrt(q.numel()) + 3 * r.abs()   # larger rg gets more attention (learnable part in q)
        lg = lg.masked_fill(mask, -1e4); w = torch.softmax(lg, -1) * (~mask)
        h = (w[..., None] * s.att_v(tok)).sum(-2)
        am = a.masked_fill(mask, 0); ar = r.abs()
        agg = torch.stack([am.max(-1).values, (am * ar).sum(-1) / ((~mask) * ar).sum(-1).clamp(min=1e-6)], -1)
        x = h + s.base(torch.cat([base, agg], -1))
        for li, blk in enumerate(s.blocks):
            x = blk(x)
            if s.lds is not None: x = s.lds[li](x, *ldn)
        o = s.head(x); return o[..., 0], F.softplus(o[..., 1]) * torch.exp(s.scale[t])   # logit π, σ²

def nll(lp, s2, z, ok, c):
    """spike-and-slab mixture likelihood: (1-pi)N(0,c) + pi N(0,c+sigma2)"""
    l0 = -0.5 * z ** 2 / c - 0.5 * torch.log(c)
    l1 = -0.5 * z ** 2 / (c + s2) - 0.5 * torch.log(c + s2)
    ll = torch.logaddexp(F.logsigmoid(-lp) + l0, F.logsigmoid(lp) + l1)
    return -(ll * ok).sum() / ok.sum().clamp(min=1)

def segments(chroms, L, rand=True):
    out = []
    for c in chroms:
        ii = chr_idx[c]; off = np.random.randint(L) if rand else 0
        starts = [0] + list(range(off, len(ii), L)) if off else list(range(0, len(ii), L))
        for s0 in starts:
            seg = ii[s0:s0 + L]
            if len(seg) > 256: out.append(seg)
    return out

def batch(segs, L):
    Lp = int(math.ceil(max(len(s) for s in segs) / 64) * 64)
    idx = np.full((len(segs), Lp), -1, np.int64)
    for k, s in enumerate(segs): idx[k, :len(s)] = s
    it_ = torch.tensor(idx, device=dev); valid = it_ >= 0; ic = it_.clamp(min=0)
    s0 = torch.tensor([sg[0] for sg in segs], device=dev)[:, None, None]
    ln = torch.tensor([len(sg) for sg in segs], device=dev)[:, None, None]
    g = NB_t[ic]; loc = g - s0
    nv = (g >= 0) & (loc >= 0) & (loc < ln) & valid[..., None]
    return ic, valid, (loc.clamp(min=0) * nv, NR_t[ic], nv)

def run_fold(k, setting):
    tr_chr = [c for c in range(1, 23) if (c - 1) % a.folds != k]; te_chr = [c for c in range(1, 23) if (c - 1) % a.folds == k]
    targets = list(range(J)) + ([J] if setting == "MT" else [])
    net = Prior(a.d, a.layers).to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=int(1.5 * a.epochs * (len(targets) + a.t1d_w) * (len(segments(tr_chr, a.seg)) // a.bs + 2)))
    for ep in range(a.epochs):
        net.train(); tot, n = 0.0, 0; t0 = time.time()
        jobs = [(t, s) for t in targets for _ in range(a.t1d_w if t == J else 1) for s in segments(tr_chr, a.seg)]
        np.random.shuffle(jobs)
        by_t = {}
        for t, s in jobs: by_t.setdefault(t, []).append(s)
        steps = [(t, v[i:i + a.bs]) for t, v in by_t.items() for i in range(0, len(v), a.bs)]
        np.random.shuffle(steps)
        for t, segs in steps:
            ic, valid, ldn = batch(segs, a.seg)
            bx = BASE[ic]
            if a.ag: bx = bx.clone(); bx[..., AG0:] *= AG_AV[t][ic][..., None]
            lp, s2 = net(A[ic], MISS[ic], bx, t, ldn)
            ok = (ZOK[ic, t] & valid).float()
            loss = nll(lp, s2, ZT[ic, t], ok, CT[t])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item(); n += 1
        print(f"  fold {k} {setting} ep {ep} loss {tot / n:.4f} ({time.time() - t0:.0f}s)", flush=True)
    net.eval(); pi = np.zeros(len(d)); sc = np.zeros(len(d))
    with torch.no_grad():
        for c in te_chr:                                                   # whole-chromosome inference
            ic, valid, ldn = batch([chr_idx[c]], None)
            lp, s2 = net(A[ic], MISS[ic], BASE[ic], J, ldn)
            v = valid[0]; ii = ic[0][v].cpu().numpy()
            pi[ii] = torch.sigmoid(lp[0][v]).cpu().numpy(); sc[ii] = (torch.sigmoid(lp[0][v]) * s2[0][v]).cpu().numpy()
    return te_chr, pi, sc

out = d[["SNP", "CHR", "BP"]].copy(); summ = {}
for setting in a.setting.split(","):
    PI, SC = np.zeros(len(d)), np.zeros(len(d)); done_chr = []
    for k in range(min(a.folds, a.maxfold)):
        te, pi, sc = run_fold(k, setting); m = np.isin(d.CHR, te); PI[m], SC[m] = pi[m], sc[m]; done_chr += te
        torch.cuda.empty_cache()
    m = np.isin(d.CHR, done_chr)
    summ[setting] = {s: dict(AUC=round(roc_auc_score(y_t1d[m], v[m]), 4), AUPRC=round(average_precision_score(y_t1d[m], v[m]), 4),
                             AUC_GWS=round(roc_auc_score((d.T1D_P < 5e-8)[m], v[m]), 4)) for s, v in [("pi", PI), ("score", SC)]}
    print(setting, json.dumps(summ[setting]), flush=True)
    out[f"w_mamba2_{setting}"] = SC / SC[m].mean(); out[f"pi_mamba2_{setting}"] = PI
out.to_csv(f"{R}/work/model/mamba_oof{a.tag}.tsv.gz", sep="\t", index=False)
json.dump(summ, open(f"{R}/results/model/mamba_auc{a.tag}.json", "w"), indent=1)
