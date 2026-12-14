# modul langkah 4 untuk aplikasi streamlit, diekstrak dari Notebook_End_to_End_v2.ipynb
# logika rekomendasi identik dengan notebook, hanya pengecekan dan print yang dibuang

import json
import itertools
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, f1_score

recdevice = torch.device("cuda" if torch.cuda.is_available() else "cpu")
recroot = Path(__file__).resolve().parent / "artefak_v2"
procdir, graphdir, modeldir = recroot / "processed", recroot / "graph_data", recroot / "models"

with open(procdir / "meta.json", encoding="utf-8") as fp:
    recmeta = json.load(fp)
featcols = recmeta["numeric_cols"] + recmeta["categorical_cols"]
actcols = recmeta["actionable_cols"]
actidx = recmeta["actionable_idx"]
labelmap = {int(key): val for key, val in recmeta["label_map"].items()}

xtrain = np.load(procdir / "X_train.npy").astype(np.float32)
ytrain = np.load(procdir / "y_train.npy")
rawtrain = pd.read_csv(procdir / "raw_train.csv")
rawtest = pd.read_csv(procdir / "raw_test.csv")
scoretrain = rawtrain["exam_score"].to_numpy(dtype=np.float32)
ntrain = len(xtrain)

# kalau versi sklearn beda dan joblib gagal, fit ulang dari raw_train (hasilnya identik)
try:
    prep = joblib.load(procdir / "preprocessor.joblib")
except Exception as err:
    print("preprocessor.joblib gagal dimuat:", type(err).__name__, "-> fit ulang dari raw_train")
    prep = ColumnTransformer(
        [("num", StandardScaler(), recmeta["numeric_cols"]),
         ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), recmeta["categorical_cols"])],
        remainder="drop", verbose_feature_names_out=False,
    ).fit(rawtrain[featcols])
assert np.allclose(prep.transform(rawtrain[featcols]), xtrain, atol=1e-5)

try:
    knnref = joblib.load(graphdir / "knn_model.joblib")
except Exception as err:
    print("knn_model.joblib gagal dimuat:", type(err).__name__, "-> fit ulang")
    knnref = NearestNeighbors(metric="cosine", algorithm="brute").fit(xtrain)

if "StudentGraphSAGEv2" not in globals():
    class WeightedSAGEConv(MessagePassing):
        # graphsage weighted mean: pesan tetangga dibobot cosine similarity lalu dirata-rata
        def __init__(self, indim, outdim):
            super().__init__(aggr="add")
            self.linneigh = nn.Linear(indim, outdim)
            self.linself = nn.Linear(indim, outdim, bias=False)

        def forward(self, x, edgeindex, edgeweight=None):
            if edgeweight is None:
                edgeweight = torch.ones(edgeindex.size(1), device=x.device)
            dst = edgeindex[1]
            wsum = torch.zeros(x.size(0), device=x.device).index_add_(0, dst, edgeweight)
            norm = edgeweight / wsum[dst].clamp(min=1e-12)
            agg = self.propagate(edgeindex, x=x, norm=norm)
            return self.linneigh(agg) + self.linself(x)

        def message(self, x_j, norm):
            return norm.unsqueeze(-1) * x_j


    class StudentGraphSAGEv2(nn.Module):
        def __init__(self, indim, hidden=64, nclass=3, nlayers=2, dropout=0.3, headdropout=0.2, residual=True):
            super().__init__()
            self.pre = nn.Sequential(nn.Linear(indim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout))
            self.convs = nn.ModuleList([WeightedSAGEConv(hidden, hidden) for _ in range(nlayers)])
            self.bns = nn.ModuleList([nn.BatchNorm1d(hidden) for _ in range(nlayers)])
            self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Dropout(headdropout), nn.Linear(32, nclass))
            self.dropout = dropout
            self.residual = residual

        def forward(self, x, edgeindex, edgeweight=None):
            h0 = self.pre(x)
            h = h0
            for conv, bn in zip(self.convs, self.bns):
                h = F.dropout(F.relu(bn(conv(h, edgeindex, edgeweight))), p=self.dropout, training=self.training)
            # residual: identitas kebiasaan siswa sendiri tetap terjaga
            if self.residual and len(self.convs) > 0:
                h = h + h0
            return self.head(h)

ckptrec = torch.load(modeldir / "graphsage_v2_best.pt", map_location=recdevice)
modelcfg = ckptrec["config"]
gsmodel = StudentGraphSAGEv2(
    modelcfg["indim"], hidden=modelcfg["hidden"], nlayers=modelcfg["nlayers"],
    dropout=modelcfg["dropout"], headdropout=modelcfg["headdropout"], residual=modelcfg["residual"],
).to(recdevice)
gsmodel.load_state_dict(ckptrec["model_state_dict"])
gsmodel.eval()
kfinal = modelcfg["k"]
useweight = modelcfg["weighted"]

xtraint = torch.tensor(xtrain, dtype=torch.float32, device=recdevice)
eitrain = torch.tensor(np.load(graphdir / "edge_index_train.npy"), dtype=torch.long, device=recdevice)
ewtrain = torch.tensor(np.load(graphdir / "edge_weight_train.npy"), dtype=torch.float32, device=recdevice) if useweight else None

def makepredictor(model, xref, eiref, ewref, knnmodel, keep=None):
    # node train tidak menerima pesan dari siswa baru, jadi representasinya cukup dihitung sekali
    with torch.no_grad():
        href = [model.pre(xref)]
        for conv, bn in zip(model.convs, model.bns):
            href.append(F.relu(bn(conv(href[-1], eiref, ewref))))

    # siswa baru disambung ke 10 tetangga train terdekat, koneksi berbobot cosine
    def predict(xquery):
        if keep is not None:
            xquery = xquery[:, keep]
        dist, nbr = knnmodel.kneighbors(xquery, n_neighbors=kfinal)
        wt = torch.tensor(1 - dist if ewref is not None else np.ones_like(dist), dtype=torch.float32, device=recdevice)
        nbrt = torch.tensor(nbr, dtype=torch.long, device=recdevice)
        with torch.no_grad():
            hq0 = model.pre(torch.tensor(xquery, dtype=torch.float32, device=recdevice))
            hq = hq0
            for layer, (conv, bn) in enumerate(zip(model.convs, model.bns)):
                agg = (wt.unsqueeze(-1) * href[layer][nbrt]).sum(1) / wt.sum(1, keepdim=True)
                hq = F.relu(bn(conv.linneigh(agg) + conv.linself(hq)))
            if model.residual and len(model.convs) > 0:
                hq = hq + hq0
            logits = model.head(hq)
        return F.softmax(logits, dim=1).cpu().numpy(), nbr

    return predict


predictprob = makepredictor(gsmodel, xtraint, eitrain, ewtrain, knnref)

# arah perubahan yang dianggap wajar, 0 khusus tidur (harus masuk 7-9 jam)
direction = {
    "study_hours_per_day": 1,
    "sleep_hours": 0,
    "social_media_hours": -1,
    "screen_time": -1,
    "attendance_percentage": 1,
    "time_management_score": 1,
}
featurelabel = {
    "study_hours_per_day": "jam belajar per hari",
    "sleep_hours": "jam tidur per hari",
    "social_media_hours": "jam media sosial per hari",
    "screen_time": "screen time per hari (jam)",
    "attendance_percentage": "kehadiran (%)",
    "time_management_score": "skor manajemen waktu (1-10)",
}

def sleepgap(hours):
    return max(7 - hours, 0, hours - 9)

# index k-nn per kelas buat cari kandidat target
classidx, classknn = {}, {}
for cls in range(3):
    classidx[cls] = np.where(ytrain == cls)[0]
    classknn[cls] = NearestNeighbors(metric="cosine", algorithm="brute").fit(xtrain[classidx[cls]])

def get_student_graph_context(siswa_baru, df_train_raw=None, k=10, ncand=50, predictor=None):
    rawref = rawtrain if df_train_raw is None else df_train_raw
    xnew = prep.transform(siswa_baru[featcols]).astype(np.float32)
    prob = (predictor or predictprob)(xnew)[0][0]
    pred = int(prob.argmax())

    _, nbr = knnref.kneighbors(xnew, n_neighbors=k)
    q1, med, q3 = np.percentile(scoretrain[nbr[0]], [25, 50, 75])

    target = pred + 1 if pred < 2 else None
    cands = np.array([], dtype=np.int64)
    if target is not None:
        _, pos = classknn[target].kneighbors(xnew, n_neighbors=ncand)
        cands = classidx[target][pos[0]]

    return {
        "predicted_class": pred,
        "class_probabilities": {labelmap[j]: round(float(p), 4) for j, p in enumerate(prob)},
        "estimated_score_range": (float(q1), float(q3)),
        "estimated_score_median": float(med),
        "neighbor_indices": nbr[0],
        "target_class": target,
        "target_candidate_indices": cands,
        "target_candidate_raw": rawref.loc[cands, actcols],
    }

def findchange(studentrow, ctx, predictor=None):
    target = ctx["target_class"]
    base = studentrow.iloc[0]
    xbase = prep.transform(studentrow[featcols])[0, actidx]

    rows, info = [], []
    for cand, candrow in ctx["target_candidate_raw"].iterrows():
        allowed = []
        for col in actcols:
            delta = candrow[col] - base[col]
            if abs(delta) < 1e-6:
                continue
            if col == "sleep_hours":
                if sleepgap(base[col]) > 0 and sleepgap(candrow[col]) == 0:
                    allowed.append(col)
            elif np.sign(delta) == direction[col]:
                allowed.append(col)
        # coba semua kombinasi fitur yang boleh diubah
        for size in range(1, len(allowed) + 1):
            for subset in itertools.combinations(allowed, size):
                newrow = base.copy()
                for col in subset:
                    newrow[col] = candrow[col]
                rows.append(newrow)
                info.append((cand, subset))

    if not rows:
        return {"valid": False, "target": target, "changes": []}

    trial = pd.DataFrame(rows).reset_index(drop=True).infer_objects()
    xtrial = prep.transform(trial[featcols]).astype(np.float32)
    prob = (predictor or predictprob)(xtrial)[0]
    newclass = prob.argmax(1)
    gap = np.sqrt(((xtrial[:, actidx] - xbase) ** 2).sum(1))
    nchanged = np.array([len(s) for _, s in info])

    ok = np.where(newclass >= target)[0]
    if len(ok) > 0:
        best = ok[np.lexsort((gap[ok], nchanged[ok]))[0]]
    else:
        best = int(prob[:, target].argmax())  # gagal, ambil yang paling mendekati target

    cand, subset = info[best]
    return {
        "valid": len(ok) > 0,
        "target": target,
        "newclass": int(newclass[best]),
        "newprob": float(prob[best, target]),
        "candidate": int(cand),
        "changes": [(col, float(base[col]), float(trial.loc[best, col])) for col in subset],
        "gap": float(gap[best]),
        "nchanged": len(subset),
        "newrow": trial.iloc[[best]].reset_index(drop=True),
    }


def recommendhabit(studentrow, ncand=50, predictor=None):
    ctx = get_student_graph_context(studentrow, ncand=ncand, predictor=predictor)
    result = {"context": ctx, "steps": [], "finalclass": ctx["predicted_class"]}
    current, now = studentrow, ctx
    while now["target_class"] is not None and len(result["steps"]) < 2:
        step = findchange(current, now, predictor)
        result["steps"].append(step)
        if not step["valid"]:
            break
        current = step["newrow"]
        result["finalclass"] = step["newclass"]
        now = get_student_graph_context(current, ncand=ncand, predictor=predictor)
    return result


def printrec(result):
    ctx = result["context"]
    lo, hi = ctx["estimated_score_range"]
    print("prediksi saat ini :", labelmap[ctx["predicted_class"]], ctx["class_probabilities"])
    print(f"estimasi skor     : {lo:.0f} - {hi:.0f} (median {ctx['estimated_score_median']:.0f}, dari {len(ctx['neighbor_indices'])} tetangga terdekat)")
    if ctx["target_class"] is None:
        print("pola kebiasaanmu sudah mirip siswa berprestasi tinggi, pertahankan konsistensinya")
        return
    for num, step in enumerate(result["steps"], 1):
        print(f"\nlangkah {num}: menuju {labelmap[step['target']]}")
        if not step["changes"]:
            print("  tidak ditemukan perubahan kebiasaan yang wajar")
            continue
        for col, before, after in step["changes"]:
            print(f"  - {featurelabel[col]}: {before:.1f} -> {after:.1f}")
        status = "berhasil" if step["valid"] else "belum cukup"
        print(f"  verifikasi model: {labelmap[step['newclass']]} (prob target {step['newprob']:.2f}), {status}")
    print("\ncatatan: rekomendasi bersifat asosiatif dari pola siswa serupa, bukan hubungan sebab-akibat")


# label per langkah supaya percobaan yang gagal tidak tercampur
def stepstext(steps):
    parts = []
    for num, s in enumerate(steps, 1):
        tag = f"L{num}" if s["valid"] else f"L{num} gagal"
        detail = ", ".join(f"{c}: {a:.1f} -> {b:.1f}" for c, a, b in s["changes"]) or "tidak ada"
        parts.append(f"[{tag}] {detail}")
    return " | ".join(parts)

ckptab = torch.load(modeldir / "graphsage_v2_tanpa_gpa.pt", map_location=recdevice)
abcfg = ckptab["config"]
abkeep = ckptab["keep_idx"]
abmodel = StudentGraphSAGEv2(
    abcfg["indim"], hidden=abcfg["hidden"], nlayers=abcfg["nlayers"],
    dropout=abcfg["dropout"], headdropout=abcfg["headdropout"], residual=abcfg["residual"],
).to(recdevice)
abmodel.load_state_dict(ckptab["model_state_dict"])
abmodel.eval()

xtrainab = torch.tensor(xtrain[:, abkeep], dtype=torch.float32, device=recdevice)
eitrainab = torch.tensor(np.load(graphdir / "edge_index_train_nogpa.npy"), dtype=torch.long, device=recdevice)
ewtrainab = torch.tensor(np.load(graphdir / "edge_weight_train_nogpa.npy"), dtype=torch.float32, device=recdevice)
knnab = NearestNeighbors(metric="cosine", algorithm="brute").fit(xtrain[:, abkeep])
predictnogpa = makepredictor(abmodel, xtrainab, eitrainab, ewtrainab, knnab, keep=abkeep)
