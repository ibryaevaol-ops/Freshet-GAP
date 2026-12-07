"""One-class and NC-TTDA baselines for the SUSU experiment."""
import os, re, json, warnings
import numpy as np
import pandas as pd
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore")

# ---------------- Paths and parameters ----------------
HERE = os.path.dirname(os.path.abspath(__file__))
FEAT_DIR = os.environ.get("FRECHET_FEATURE_DIR", os.path.join(HERE, "data"))
OUT_DIR = os.environ.get("FRECHET_OUTPUT_DIR", os.path.join(HERE, "results_susu"))
IEEE_FEAT_PATH = os.path.join(FEAT_DIR, "ieee_env_fundnorm.npz")
SUSU_FEAT_PATH = os.path.join(FEAT_DIR, "susu_env_fundnorm.npz")
NC_CACHE_DIR = os.path.join(OUT_DIR, "nc_cache")
REC_PATH = os.path.join(OUT_DIR, "competitors_records.json")

SEEDS = [123, 456, 789, 1024, 2025, 3036, 4047, 5058, 6069, 7070,
         1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 10101,
         42, 1, 2, 3, 4, 5, 6, 7, 8, 9]
N_VAL, FIT_FRAC, TARGET_FPR = 400, 0.404, 0.05  # Same 7,408/400 target split as susu.py.
BRB_WINDOW_SEC, BRB_STEP_SEC = 2.0, 0.1
WINDOW_BUFFER_STEPS = int(round(BRB_WINDOW_SEC / BRB_STEP_SEC))
SPLIT_SEED = SEEDS[0]
METRIC_KEYS = ["acc", "f1", "recall_defect", "fpr", "precision", "roc_auc"]

METHODS = ["ocsvm", "iforest", "ncttda"]
IF_SEEDS = SEEDS                     # Isolation Forest: 30 random seeds
NC_M_LIST = [100]
NC_SEEDS = SEEDS[:10]
NC_TOP_M, NC_K, NC_NCOMP = 5, 5, 2   # top-m models, kNN neighbors, and PCA components
NC_HPO_KW = dict(backend="optuna_tpe", max_epochs=30, patience=5, batch_size=128)


# ---------------- Data preparation ----------------
def parse_regime_from_meta(meta_str):
    m_freq = re.search(r'F(\d+(?:\.\d+)?)Hz', str(meta_str))
    m_load = re.search(r'L(\d+)', str(meta_str))
    if m_freq and m_load:
        return float(m_freq.group(1)), f'L{m_load.group(1)}'
    return None, None


def regime_key(reg):
    return f"{reg[0]:.0f}Hz_{reg[1]}"


def group_split_source(Xs, ys, meta_s, seed, val_frac=0.2):
    rng = np.random.default_rng(seed)
    ys = np.asarray(ys).reshape(-1).astype(int)
    idx_by_record = {}
    for i, meta in enumerate(meta_s):
        idx_by_record.setdefault(str(meta), []).append(i)
    train_idx, val_idx = [], []
    for label in (0, 1):
        recs = sorted({r for r, idx in idx_by_record.items() if ys[idx[0]] == label})
        recs = list(recs)
        rng.shuffle(recs)
        n_val_records = max(1, int(round(len(recs) * val_frac)))
        val_recs, train_recs = recs[:n_val_records], recs[n_val_records:]
        if not train_recs:
            train_recs, val_recs = recs[:-1], recs[-1:]
        train_idx.append(np.concatenate([np.array(idx_by_record[r]) for r in train_recs]))
        val_idx.append(np.concatenate([np.array(idx_by_record[r]) for r in val_recs]))
    train_idx = rng.permutation(np.concatenate(train_idx))
    val_idx = rng.permutation(np.concatenate(val_idx))
    return Xs[train_idx], ys[train_idx], Xs[val_idx], ys[val_idx]


def positional_split_record(idx_sorted, n_val_rec, buffer, fit_frac):
    n = len(idx_sorted)
    total_buffer = buffer * 2
    avail = n - n_val_rec - total_buffer
    if avail <= 0:
        return (np.array([], dtype=int), np.array([], dtype=int), idx_sorted.astype(int))
    n_fit_rec = max(1, int(round(fit_frac * avail)))
    n_test_rec = avail - n_fit_rec
    if n_test_rec <= 0:
        n_test_rec = max(1, avail // 2)
        n_fit_rec = avail - n_test_rec
    pos = 0
    fit_part = idx_sorted[pos:pos + n_fit_rec].astype(int)
    pos += n_fit_rec + buffer
    val_part = idx_sorted[pos:pos + n_val_rec].astype(int)
    pos += n_val_rec + buffer
    test_part = idx_sorted[pos:pos + n_test_rec].astype(int)
    return fit_part, val_part, test_part


def split_leave_one_regime_out(Xt, yt, meta_t, seed, target_regime, n_val_total=400, fit_frac=0.4):
    yt = np.asarray(yt).reshape(-1).astype(int)
    rng = np.random.default_rng(seed)
    idx_by_record = {}
    for i, meta in enumerate(meta_t):
        rec = str(meta)
        if rec not in idx_by_record:
            idx_by_record[rec] = {"healthy": [], "defect": [], "regime": None}
        (idx_by_record[rec]["healthy"] if yt[i] == 0 else idx_by_record[rec]["defect"]).append(i)
        if idx_by_record[rec]["regime"] is None:
            f0, load = parse_regime_from_meta(rec)
            idx_by_record[rec]["regime"] = (f0, load) if f0 is not None else None
    test_recs = [r for r, v in idx_by_record.items() if v["regime"] == target_regime]
    healthy_recs = [
        r for r, v in idx_by_record.items()
        if v["regime"] != target_regime and len(v["healthy"]) > 0
    ]
    if not test_recs:
        raise ValueError(f"No records found for test regime {target_regime}")
    if not healthy_recs:
        raise ValueError("No healthy records found for the remaining regimes")
    n_healthy = len(healthy_recs)
    n_val_per_rec = [n_val_total // n_healthy] * n_healthy
    for i in range(n_val_total % n_healthy):
        n_val_per_rec[i] += 1
    fit_list, val_list = [], []
    for k, rec in enumerate(sorted(healthy_recs)):
        h_idx = np.sort(idx_by_record[rec]["healthy"])
        fit_part, val_part, _ = positional_split_record(
            h_idx, n_val_per_rec[k], WINDOW_BUFFER_STEPS, fit_frac)
        fit_list.append(fit_part)
        val_list.append(val_part)
    test_h = np.concatenate([np.array(idx_by_record[r]["healthy"], dtype=int) for r in test_recs])
    test_d = np.concatenate([np.array(idx_by_record[r]["defect"], dtype=int) for r in test_recs])
    fit_idx = np.concatenate(fit_list).astype(int)
    val_idx = np.concatenate(val_list).astype(int)
    if len(test_d) > len(test_h):
        test_d = np.random.default_rng(seed + 1).choice(
            test_d, size=len(test_h), replace=False).astype(int)
    test_idx = rng.permutation(np.concatenate([test_h, test_d]).astype(int))
    fit_idx = rng.permutation(fit_idx)
    val_idx = rng.permutation(val_idx)
    return Xt[fit_idx], Xt[val_idx], Xt[test_idx], yt[test_idx], meta_t[test_idx]


def normalize_data_robust(data, mean=None, std=None, clip_value=8.0, std_floor_rel=1e-3):
    data = np.asarray(data, dtype=np.float64)
    if mean is None or std is None:
        mean = data.mean(axis=0)
        std = data.std(axis=0)
    global_scale = np.median(std[std > 0]) if np.any(std > 0) else 1.0
    floor = std_floor_rel * max(global_scale, 1e-8)
    std = np.where(std < floor, floor, std)
    z = (data - mean) / std
    if clip_value is not None:
        z = np.clip(z, -clip_value, clip_value)
    return z, mean, std


def prepare_target(Xt_all, yt_all, meta_t, regime, seed):
    Xf, Xv, Xte, yte, mte = split_leave_one_regime_out(
        Xt_all, yt_all, meta_t, seed, regime, n_val_total=N_VAL, fit_frac=FIT_FRAC)
    Xf_n, mean_t, std_t = normalize_data_robust(Xf)          # Fit data only determine normalization statistics.
    Xv_n, _, _ = normalize_data_robust(Xv, mean_t, std_t)
    Xte_n, _, _ = normalize_data_robust(Xte, mean_t, std_t)
    return {"fit": Xf_n.astype(np.float32), "val": Xv_n.astype(np.float32),
            "test": Xte_n.astype(np.float32), "y_test": yte}


def prepare_source(Xs_all, ys_all, meta_s, seed):
    Xs_tr, ys_tr, Xs_val, ys_val = group_split_source(Xs_all, ys_all, meta_s, seed, val_frac=0.2)
    Xs_tr_n, mean_s, std_s = normalize_data_robust(Xs_tr)
    Xs_val_n, _, _ = normalize_data_robust(Xs_val, mean_s, std_s)
    return Xs_tr_n.astype(np.float32), ys_tr, Xs_val_n.astype(np.float32), ys_val


# ---------------- Metrics ----------------
def metrics_from_scores(scores_test, y_test, thr):
    y = np.asarray(y_test).reshape(-1).astype(int)
    pred = (scores_test >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {"acc": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision),
            "recall_defect": float(recall_score(y, pred, pos_label=1, zero_division=0)),
            "fpr": float(fpr),
            "roc_auc": float(roc_auc_score(y, scores_test)) if len(set(y)) > 1 else float("nan")}


def two_calibrations(s_fit, s_val, s_test, y_test):
    """Compute metrics with thresholds calibrated on D_fit and D_val."""
    out = []
    for calib, s_cal in (("fit", s_fit), ("val", s_val)):
        thr = float(np.quantile(s_cal, 1.0 - TARGET_FPR))
        out.append({"calib": calib, "threshold": thr, **metrics_from_scores(s_test, y_test, thr)})
    return out


def flat(X):
    return np.asarray(X).reshape(len(X), -1)


# ---------------- OC-SVM and Isolation Forest ----------------
def run_ocsvm(data):
    """Fit One-Class SVM with scikit-learn defaults (RBF, nu=0.5, gamma='scale')."""
    Xf, Xv, Xt = flat(data["fit"]), flat(data["val"]), flat(data["test"])
    m = OneClassSVM().fit(Xf)
    sc = lambda X: -m.decision_function(X)                  # Larger scores indicate stronger anomalies.
    return two_calibrations(sc(Xf), sc(Xv), sc(Xt), data["y_test"])


def run_iforest(data, seed):
    Xf, Xv, Xt = flat(data["fit"]), flat(data["val"]), flat(data["test"])
    m = IsolationForest(random_state=seed).fit(Xf)           # n_estimators=100 by default.
    sc = lambda X: -m.score_samples(X)
    return two_calibrations(sc(Xf), sc(Xv), sc(Xt), data["y_test"])


# ---------------- NC-TTDA ----------------
def get_nc_cache(seed, M, src, device, nc):
    """Run source-only HPO with disk caching. src contains normalized train/validation data."""
    import torch
    os.makedirs(NC_CACHE_DIR, exist_ok=True)
    p = os.path.join(NC_CACHE_DIR, f"hpo_M{M}_seed{seed}.pt")
    if os.path.exists(p):
        return torch.load(p, map_location="cpu", weights_only=False)
    torch.manual_seed(seed); np.random.seed(seed)
    Xtr, ytr, Xva, yva = src
    cache = nc.run_hpo(flat(Xtr), ytr, flat(Xva), yva, device, n_trials=M, top_m=NC_TOP_M,
                       seed=seed, **NC_HPO_KW)
    torch.save(cache, p + ".tmp")
    os.replace(p + ".tmp", p)
    return cache


def ncttda_score_fit(model, Xfit):
    """Score indexed samples with kNN, excluding the zero-distance self-neighbor."""
    E = model._embed(Xfit)
    d, _ = model.nn.kneighbors(E, n_neighbors=min(model._k_eff + 1, len(E)))
    d = d[:, 1:]
    return d.mean(1) if model.score_mode == "mean" else d[:, -1]


def run_ncttda(data, cache, device, nc):
    models = nc.load_top_models(cache, device)
    extractors = [nc.make_extractor(m, device, "logits") for m in models]
    Xf, Xv, Xt = flat(data["fit"]), flat(data["val"]), flat(data["test"])
    mdl = nc.NCTTDA(extractors, n_components=NC_NCOMP, k=NC_K, score_mode="mean").adapt(Xf)
    return two_calibrations(ncttda_score_fit(mdl, Xf), mdl.score(Xv), mdl.score(Xt), data["y_test"])


# ---------------- Main experiment loop ----------------
def load_records():
    if os.path.exists(REC_PATH):
        try:
            return json.load(open(REC_PATH, "r", encoding="utf-8"))
        except Exception:
            return []
    return []


def save_records(rows):
    tmp = REC_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    os.replace(tmp, REC_PATH)


def run_all(Xt_all, yt_all, meta_t, Xs_all=None, ys_all=None, meta_s=None, device=None,
            methods=METHODS, if_seeds=IF_SEEDS, nc_seeds=NC_SEEDS, nc_m_list=NC_M_LIST,
            rows=None, persist=True, log=print):
    rows = [] if rows is None else rows
    done = {(r["regime"], r["method"], r["seed"]) for r in rows}
    regimes = sorted({parse_regime_from_meta(m) for m in meta_t
                      if parse_regime_from_meta(m)[0] is not None}, key=lambda r: (r[0], r[1]))
    data_by_reg = {regime_key(r): prepare_target(Xt_all, yt_all, meta_t, r, SPLIT_SEED) for r in regimes}
    for rk, d in data_by_reg.items():
        log(f"{rk}: fit={len(d['fit'])} val={len(d['val'])} test={len(d['test'])} "
            f"(h={(d['y_test']==0).sum()}, d={(d['y_test']==1).sum()}), dim={flat(d['fit']).shape[1]}")

    def add(rk, method, seed, res):
        for r in res:
            rows.append({"regime": rk, "method": method, "seed": seed, **r})
        if persist:
            save_records(rows)

    if "ocsvm" in methods:
        for rk, d in data_by_reg.items():
            if (rk, "ocsvm", -1) in done:
                continue
            add(rk, "ocsvm", -1, run_ocsvm(d)); log(f"  OC-SVM {rk}: completed")
    if "iforest" in methods:
        for rk, d in data_by_reg.items():
            for sd in if_seeds:
                if (rk, "iforest", sd) in done:
                    continue
                add(rk, "iforest", sd, run_iforest(d, sd))
            log(f"  Isolation Forest {rk}: completed")
    if "ncttda" in methods:
        import nc_ttda_core as nc
        for sd in nc_seeds:
            src = None
            for M in nc_m_list:
                name = f"ncttda_M{M}"
                if all((rk, name, sd) in done for rk in data_by_reg):
                    continue
                if src is None:
                    src = prepare_source(Xs_all, ys_all, meta_s, sd)
                cache = get_nc_cache(sd, M, src, device, nc)
                for rk, d in data_by_reg.items():
                    if (rk, name, sd) in done:
                        continue
                    add(rk, name, sd, run_ncttda(d, cache, device, nc))
                f1s = [r["f1"] for r in rows if r["method"] == name and r["seed"] == sd
                       and r["calib"] == "fit"]
                log(f"  {name}, seed={sd}: mean F1 across regimes = {np.mean(f1s):.3f}")
    return rows


def summarize(rows):
    df = pd.DataFrame(rows)
    per_reg = df.groupby(["method", "calib", "regime"])[METRIC_KEYS].mean().reset_index()
    g = per_reg.groupby(["method", "calib"])[METRIC_KEYS].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    l3 = (per_reg[per_reg.regime == "30Hz_L3"].set_index(["method", "calib"])
          [["f1", "fpr", "roc_auc"]].add_suffix("_30Hz_L3"))
    worst = per_reg.groupby(["method", "calib"]).f1.min().rename("f1_worst")
    # Seed-to-seed variability in 30Hz_L3 for methods evaluated with multiple seeds.
    seed_sd = (df[df.regime == "30Hz_L3"].groupby(["method", "calib"])
               .agg(f1_30Hz_L3_std_over_seeds=("f1", "std"), f1_30Hz_L3_min_over_seeds=("f1", "min"),
                    n_seeds=("seed", "nunique")))
    return per_reg, g.join(l3).join(worst).join(seed_sd)


if __name__ == "__main__":
    import torch
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(NC_CACHE_DIR, exist_ok=True)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d_susu = np.load(SUSU_FEAT_PATH, allow_pickle=True)
    Xt_all, yt_all, meta_t = d_susu["X"].astype(np.float32), d_susu["y"].astype(np.float32), d_susu["meta"]
    Xs_all = ys_all = meta_s = None
    if "ncttda" in METHODS:
        d_i = np.load(IEEE_FEAT_PATH, allow_pickle=True)
        Xs_all, ys_all, meta_s = d_i["X"].astype(np.float32), d_i["y"].astype(np.float32), d_i["meta"]
    rows = run_all(Xt_all, yt_all, meta_t, Xs_all, ys_all, meta_s, DEVICE, rows=load_records())
    per_reg, summ = summarize(rows)
    per_reg.to_csv(os.path.join(OUT_DIR, "competitors_per_regime.csv"), index=False, encoding="utf-8-sig")
    summ.to_csv(os.path.join(OUT_DIR, "competitors_summary.csv"), encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(summ[["f1_mean", "f1_std", "precision_mean", "fpr_mean", "roc_auc_mean", "f1_worst",
                "f1_30Hz_L3", "fpr_30Hz_L3", "f1_30Hz_L3_std_over_seeds"]].round(3).to_string())
