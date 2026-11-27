"""Neural-network comparators (re-implementations of the core designs, not the original code), with the same inputs, labels and leave-one-chromosome-out folds as XGBoost:
  DeepGWAS-style: per-SNP MLP (uses only the SNP's own features, not neighbouring SNPs)
  InsightGWAS-style: transformer with self-attention over local windows of 128 consecutive SNPs, one output per SNP
Inputs: |Z| of the 15 auxiliary traits (missing -> 0 plus a missingness indicator), MAF, LD score; the T1D Z is never an input.
Label: T1D P < 1e-4. Outputs an out-of-fold prior that enters the same cFDR pipeline.
Usage: python -I 08_nn_baselines.py <mlp|tfm> [n_folds=22]
"""
import sys, os, json, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score

torch.manual_seed(2026); np.random.seed(2026); torch.set_num_threads(14)
R = "."
ARCH = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 22
AUX = ["HT_2026", "HT_Sakaue", "RA", "SLE", "CEL", "VIT", "IBD", "PSO", "MS", "ACNE", "PSC", "SSC", "PBC", "JIA", "GRAVES"]
d = pd.read_csv(f"{R}/work/model/features_hm3.tsv.gz", sep="\t",
                usecols=["SNP", "CHR", "BP", "T1D_P", "MAF", "L2"] + [f"Z_{t}" for t in AUX])
d = d.sort_values(["CHR", "BP"]).reset_index(drop=True)
Z = np.abs(d[[f"Z_{t}" for t in AUX]].to_numpy(np.float32)); miss = np.isnan(Z)
Z = np.log1p(np.nan_to_num(Z))                       # compress extreme |Z|
X = np.column_stack([Z, miss.astype(np.float32), d.MAF.fillna(0.2).to_numpy(np.float32) * 2,
                     np.log1p(d.L2.fillna(d.L2.median()).clip(lower=0).to_numpy(np.float32)) / 5]).astype(np.float32)
y = (d.T1D_P < 1e-4).to_numpy(np.float32)
fold = (d.CHR.to_numpy() - 1) % K
F = X.shape[1]; pw = torch.tensor((1 - y.mean()) / y.mean())
print(ARCH, "SNPs", len(d), "| features", F, "| pos", int(y.sum()), flush=True)

class MLP(nn.Module):
    def __init__(s): super().__init__(); s.f = nn.Sequential(nn.Linear(F, 128), nn.ReLU(), nn.Dropout(0.2),
                                                             nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1))
    def forward(s, x): return s.f(x).squeeze(-1)

class TFM(nn.Module):
    def __init__(s, W=128, dm=64):
        super().__init__(); s.inp = nn.Linear(F, dm); s.pos = nn.Parameter(torch.zeros(W, dm))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dm, 4, 128, 0.1, batch_first=True), 2)
        s.out = nn.Linear(dm, 1)
    def forward(s, x): return s.out(s.enc(s.inp(x) + s.pos)).squeeze(-1)

W = 128
def windows(idx):
    """Split consecutive SNPs within each chromosome into windows of length W (padded and masked). Returns (global indices per window, mask)."""
    out = []
    for c in np.unique(d.CHR.to_numpy()[idx]):
        ii = idx[d.CHR.to_numpy()[idx] == c]
        for s in range(0, len(ii), W): out.append(ii[s:s + W])
    M = np.full((len(out), W), -1, np.int64)
    for k, w in enumerate(out): M[k, :len(w)] = w
    return M

def train_predict(tr, te):
    net = MLP() if ARCH == "mlp" else TFM()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw, reduction="none")
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    EPOCHS = 4 if ARCH == "mlp" else 3
    if ARCH == "mlp":
        for ep in range(EPOCHS):
            net.train(); perm = np.random.permutation(tr)
            for b in range(0, len(perm), 4096):
                ib = torch.from_numpy(perm[b:b + 4096]); opt.zero_grad()
                lossf(net(Xt[ib]), yt[ib]).mean().backward(); opt.step()
        net.eval()
        with torch.no_grad(): return torch.sigmoid(net(Xt[torch.from_numpy(te)])).numpy()
    Mtr, Mte = windows(tr), windows(te)
    for ep in range(EPOCHS):
        net.train()
        # shift the window start randomly each epoch so a SNP does not always sit at the same window position
        sh = np.random.randint(W); Msh = windows(np.roll(tr, -sh)) if sh else Mtr
        for b in np.array_split(np.random.permutation(len(Msh)), max(1, len(Msh) // 64)):
            m = torch.from_numpy(Msh[b]); valid = m >= 0; mm = m.clamp(min=0)
            opt.zero_grad(); l = lossf(net(Xt[mm]), yt[mm]); (l[valid].mean()).backward(); opt.step()
    net.eval(); p = np.zeros(len(d), np.float32)
    with torch.no_grad():
        for b in np.array_split(np.arange(len(Mte)), max(1, len(Mte) // 256)):
            m = torch.from_numpy(Mte[b]); valid = (m >= 0).numpy(); mm = m.clamp(min=0)
            pr = torch.sigmoid(net(Xt[mm])).numpy(); p[m.numpy()[valid]] = pr[valid]
    return p[te]

oof = np.zeros(len(d))
for k in range(int(os.environ.get("MAXF", K))):
    t0 = time.time(); te = np.where(fold == k)[0]; tr = np.where(fold != k)[0]
    oof[te] = train_predict(tr, te); print("fold", k, "done", round(time.time() - t0), "s", flush=True)
summ = dict(AUC=round(roc_auc_score(y, oof), 4), AUPRC=round(average_precision_score(y, oof), 4),
            AUC_GWS=round(roc_auc_score(d.T1D_P < 5e-8, oof), 4))
print(json.dumps(summ))
pd.DataFrame({"SNP": d.SNP, f"w_{ARCH}": oof / oof.mean()}).to_csv(f"{R}/work/model/nn_oof_{ARCH}.tsv.gz", sep="\t", index=False)
json.dump(summ, open(f"{R}/results/model/nn_{ARCH}_auc.json", "w"))
