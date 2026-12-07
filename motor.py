"""Motor experiment, 3 kW to 1.5 kW."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

import frechet_gap_core_v4 as core
import nc_ttda_core as nc


HERE = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("FRECHET_DATA_DIR", HERE / "data"))
DIR_3000 = DATA_ROOT / "motor" / "3000"
DIR_1500 = DATA_ROOT / "motor" / "1500"
OUT_DIR = Path(os.environ.get("MOTOR_OUTPUT_DIR", HERE / "results_motor"))
NC_CACHE_DIR = OUT_DIR / "nc_cache"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
K = 30
BLOCK = 100
FRAC_VAL, FRAC_CAL, FRAC_TEST = 0.083, 0.083, 0.208
SEEDS = [123, 456, 789, 1024, 2025, 3036, 4047, 5058, 6069, 7070]
TARGET_FPR = 0.05
DEV_Z, CORR_MIN = 2.0, 0.0
GAP_K, GAP_RADIUS_Q, GAP_WEIGHT, SOURCE_VAL_WEIGHT = 0.5, 0.95, 1.0, 1.0
BS, ALIGN_BS = 256, 512
ADAPT_EPOCHS, ADAPT_LR = 200, 1e-4
MIN_EPOCHS, ADAPT_PATIENCE = 10, 30
WARMUP, LR_WARMUP = 5, 2
SHRINKAGE, MAX_GRAD_NORM = 0.1, 5.0
LOGIT_CLIP = core.DEFAULT_LOGIT_CLIP
GAP_EMA_MOMENTUM = 0.9
CLS_MIN_SCALE = core.DEFAULT_CLS_MIN_SCALE
PRETRAIN_EPOCHS, PRETRAIN_PATIENCE = 600, 150
PRETRAIN_WEIGHT_DECAY, PRETRAIN_MIN_DELTA, PRETRAIN_RETRY_F1_MIN = 1e-4, 1e-4, 0.15

# Fixed settings for the Motor comparison.
NC_TRIALS, NC_TOP = 20, 5
HPO_MAX_EPOCHS, HPO_PATIENCE, HPO_BATCH = 30, 5, 128
NC_K, NC_NCOMP, NC_SCORE_MODE = 5, 2, "mean"
OCSVM_KERNEL, OCSVM_GAMMA, OCSVM_NU, OCSVM_MAX_SAMPLES = "rbf", "scale", 0.05, 2000
IFOREST_N_ESTIMATORS = 200


VARIANTS = {"baseline": None,
            "frechet_only": (True, False, "frechet"), "frechet_gap": (True, True, "frechet"),
            "coral_only": (True, False, "coral"), "coral_gap": (True, True, "coral")}


VARIANT_NAMES = list(VARIANTS)


class MotorEncoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(8),
            nn.Conv2d(8, 8, 3, stride=(2, 1), padding=1), nn.ReLU(), nn.BatchNorm2d(8), nn.Dropout(0.3),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(16),
            nn.Conv2d(16, 16, 3, stride=(2, 1), padding=1), nn.ReLU(), nn.BatchNorm2d(16), nn.Dropout(0.3),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, 3, stride=(2, 1), padding=1), nn.ReLU(), nn.BatchNorm2d(32), nn.Dropout(0.3),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.BatchNorm2d(64))
        self.pool = nn.AdaptiveAvgPool2d((4, 3))
        self.latent = nn.Sequential(nn.Linear(64 * 4 * 3, latent_dim), nn.ReLU())
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 32), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(32, 16), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(16, 8), nn.ReLU(), nn.Dropout(0.5), nn.Linear(8, 1))

    def get_features(self, x):
        x = x.unsqueeze(1)
        x = self.pool(self.conv(x))
        return self.latent(x.flatten(1))

    def forward(self, x):
        return self.head(self.get_features(x))


DATA = {}


def load_motor(folder, prefix, split):
    px = os.path.join(folder, f"{prefix}X_{split}.npy")
    py = os.path.join(folder, f"{prefix}Y_{split}.npy")
    return np.load(px).astype(np.float32), np.load(py).astype(np.float32).reshape(-1)


def fit_standardizer(X):
    flat = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    mean = flat.mean(axis=0)
    scale = flat.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return mean, scale


def apply_standardizer(X, mean, scale):
    shape = X.shape
    flat = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    return ((flat - mean) / scale).reshape(shape).astype(np.float32)


def load_data():
    DATA["Xs_tr"], DATA["ys_tr"] = load_motor(DIR_3000, "3000sourse_", "train")
    DATA["Xs_val"], DATA["ys_val"] = load_motor(DIR_3000, "3000sourse_", "val")
    Xa, ya = load_motor(DIR_1500, "1500target_", "train")
    Xb, yb = load_motor(DIR_1500, "1500target_", "test")
    DATA["Xt"] = np.concatenate([Xa, Xb], 0)
    DATA["yt"] = np.concatenate([ya, yb], 0).reshape(-1)

    source_mean, source_scale = fit_standardizer(DATA["Xs_tr"])
    DATA["Xs_tr"] = apply_standardizer(DATA["Xs_tr"], source_mean, source_scale)
    DATA["Xs_val"] = apply_standardizer(DATA["Xs_val"], source_mean, source_scale)

    for nm in ("Xs_tr", "Xs_val", "Xt"):
        if not np.isfinite(DATA[nm]).all():
            raise ValueError(f"{nm} contains NaN or Inf values")


def block_split(seed):
    """Split target healthy windows into fit, validation, calibration, and test blocks."""
    Xt, yt = DATA["Xt"], DATA["yt"]
    rng = np.random.default_rng(seed)
    h = np.where(yt == 0)[0]
    dfc = np.where(yt == 1)[0]
    nb = len(h) // BLOCK
    blocks = [h[b * BLOCK:(b + 1) * BLOCK - 1] for b in range(nb)]
    n_val = max(1, int(round(FRAC_VAL * nb)))
    n_cal = max(1, int(round(FRAC_CAL * nb)))
    n_te = max(1, int(round(FRAC_TEST * nb)))
    n_fit = nb - n_val - n_cal - n_te
    if n_fit < 1:
        raise ValueError("Too few complete target blocks for the Motor split")
    order = rng.permutation(nb)
    pick_ = lambda a, b: np.concatenate([blocks[i] for i in order[a:b]])
    i_fit, i_val = pick_(0, n_fit), pick_(n_fit, n_fit + n_val)
    i_cal, i_te = pick_(n_fit + n_val, n_fit + n_val + n_cal), pick_(n_fit + n_val + n_cal, nb)
    dd = np.random.default_rng(seed + 1).choice(dfc, size=min(len(i_te), len(dfc)), replace=False)
    te = rng.permutation(np.concatenate([i_te, dd]))
    X_fit, X_val, X_cal, X_test = Xt[i_fit], Xt[i_val], Xt[i_cal], Xt[te]
    target_mean, target_scale = fit_standardizer(X_fit)
    split = (apply_standardizer(X_fit, target_mean, target_scale),
             apply_standardizer(X_val, target_mean, target_scale),
             apply_standardizer(X_cal, target_mean, target_scale),
             apply_standardizer(X_test, target_mean, target_scale), yt[te])
    names = {"n_blocks": nb, "block": BLOCK,
             "blocks_fit": sorted(int(i) for i in order[:n_fit]),
             "blocks_val": sorted(int(i) for i in order[n_fit:n_fit + n_val]),
             "blocks_cal": sorted(int(i) for i in order[n_fit + n_val:n_fit + n_val + n_cal]),
             "blocks_test": sorted(int(i) for i in order[n_fit + n_val + n_cal:]),
             "target_scaler_mean": target_mean.tolist(),
             "target_scaler_scale": target_scale.tolist()}
    return split, names


def pretrain_encoder(seed):
    best, best_f1 = None, -1.0
    for attempt in range(3):
        ts = seed if attempt == 0 else seed * 1000 + attempt
        torch.manual_seed(ts)
        np.random.seed(ts)
        random.seed(ts)
        cand = core.train_baseline_safe(
            MotorEncoder(), DATA["Xs_tr"], DATA["ys_tr"], DATA["Xs_val"], DATA["ys_val"], DEVICE,
            epochs=PRETRAIN_EPOCHS, batch_size=BS, lr=1e-4, patience=PRETRAIN_PATIENCE, seed=ts,
            weight_decay=PRETRAIN_WEIGHT_DECAY, max_grad_norm=MAX_GRAD_NORM,
            min_delta=PRETRAIN_MIN_DELTA, logit_clip=LOGIT_CLIP)
        thr = core.find_threshold(cand, DATA["Xs_tr"][DATA["ys_tr"] == 0], DEVICE, target_fpr=0.05)
        f1 = core.evaluate_metrics("chk", cand, DATA["Xs_val"], DATA["ys_val"], thr, DEVICE)["f1"]
        if f1 > best_f1:
            best, best_f1 = cand, f1
        if f1 >= PRETRAIN_RETRY_F1_MIN:
            break
    return best, float(best_f1)


def train_one_model(split, init_seed):
    h_fit, h_val, h_cal, X_te, y_te = split
    base, src_f1 = pretrain_encoder(init_seed)
    out = {"src_val_f1": np.float64(src_f1)}

    for vname in VARIANT_NAMES:
        spec = VARIANTS[vname]
        if spec is None:
            net = copy.deepcopy(base)
        else:
            net, _ = core.train_align_gap(
                base, DATA["Xs_tr"], DATA["ys_tr"], DATA["Xs_val"], DATA["ys_val"], DEVICE, h_fit, h_val,
                use_align=spec[0], use_gap=spec[1], align_method=spec[2],
                gap_k=GAP_K, gap_radius_quantile=GAP_RADIUS_Q, gap_weight=GAP_WEIGHT,
                epochs=ADAPT_EPOCHS, batch_size=BS, lr=ADAPT_LR, align_batch_size=ALIGN_BS,
                warmup=WARMUP, patience=ADAPT_PATIENCE, min_epochs=MIN_EPOCHS,
                source_val_weight=SOURCE_VAL_WEIGHT, shrinkage=SHRINKAGE, max_grad_norm=MAX_GRAD_NORM,
                lr_warmup_epochs=LR_WARMUP, seed=init_seed, logit_clip=LOGIT_CLIP,
                gap_ema_momentum=GAP_EMA_MOMENTUM, cls_min_scale=CLS_MIN_SCALE)
        net_ab = core.recalibrate_batchnorm(copy.deepcopy(net), h_fit, DEVICE)
        for ab, net_t in (("noadabn", net), ("adabn", net_ab)):
            for part, X in (("val", h_val), ("cal", h_cal), ("test", X_te)):
                out[f"{vname}__{ab}__{part}"] = core.get_logits(net_t, X, DEVICE).astype(np.float32)
    return out


def sigmoid_clip(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def metrics(test, cal, y):
    threshold = float(np.quantile(np.asarray(cal, dtype=np.float64), 1.0 - TARGET_FPR))
    pred = test.astype(np.float64) > threshold
    return {"threshold": threshold, "f1": f1_score(y, pred, zero_division=0),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "fpr": pred[y == 0].mean(), "roc_auc": roc_auc_score(y, test),
            "acc": accuracy_score(y, pred)}


def flat(X):
    return np.asarray(X, dtype=np.float32).reshape(len(X), -1)


def run_competitors(split, seed, ensemble):
    h_fit, h_val, h_cal, X_te, y_te = (
        flat(split[0]), flat(split[1]), flat(split[2]), flat(split[3]), split[4]
    )
    folder = OUT_DIR / f"ensemble_{ensemble:02d}"
    result_path = folder / "competitors.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))

    rows = []
    cache_path = NC_CACHE_DIR / f"hpo_ens{ensemble:02d}_M{NC_TRIALS}_m{NC_TOP}.pt"
    if cache_path.exists():
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        cache = nc.run_hpo(
            flat(DATA["Xs_tr"]), DATA["ys_tr"],
            flat(DATA["Xs_val"]), DATA["ys_val"], DEVICE,
            n_trials=NC_TRIALS, top_m=NC_TOP, backend="optuna_tpe", seed=seed,
            max_epochs=HPO_MAX_EPOCHS, patience=HPO_PATIENCE,
            batch_size=HPO_BATCH, time_budget_s=None, log=print
        )
        torch.save(cache, cache_path)

    models = nc.load_top_models(cache, DEVICE)
    detector = nc.NCTTDA(
        [nc.make_extractor(model, DEVICE, "logits") for model in models],
        n_components=NC_NCOMP, k=NC_K, score_mode=NC_SCORE_MODE
    ).adapt(h_fit)
    scores_test = detector.score(X_te)
    scores_cal = detector.score(h_cal)
    rows.append({
        "ensemble": ensemble, "seed": seed, "method": "ncttda",
        **metrics(scores_test, scores_cal, y_te),
        "hpo_trials": int(cache["n_trained"]),
        "hpo_time_s": float(cache["hpo_time_s"]),
        "adapt_time_s": float(detector.t_adapt_s)
    })

    scaler = StandardScaler().fit(h_fit)
    A, T, C = scaler.transform(h_fit), scaler.transform(X_te), scaler.transform(h_cal)

    subsample = A[np.random.default_rng(seed).choice(
        len(A), min(OCSVM_MAX_SAMPLES, len(A)), replace=False
    )]
    ocsvm = OneClassSVM(
        kernel=OCSVM_KERNEL, gamma=OCSVM_GAMMA, nu=OCSVM_NU
    ).fit(subsample)
    rows.append({
        "ensemble": ensemble, "seed": seed, "method": "ocsvm",
        **metrics(-ocsvm.decision_function(T), -ocsvm.decision_function(C), y_te)
    })

    iforest = IsolationForest(
        n_estimators=IFOREST_N_ESTIMATORS, random_state=seed, n_jobs=-1
    ).fit(A)
    rows.append({
        "ensemble": ensemble, "seed": seed, "method": "iforest",
        **metrics(-iforest.score_samples(T), -iforest.score_samples(C), y_te)
    })

    result_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def summarize_ensemble(files, y, ensemble):
    singles, ensembles = [], []
    for config in VARIANT_NAMES:
        for variant in ("noadabn", "adabn"):
            scores = {p: [] for p in ("val", "cal", "test")}
            for path in files:
                with np.load(path) as model:
                    for part in scores:
                        scores[part].append(model[f"{config}__{variant}__{part}"])
            val, cal, test = (np.stack(scores[p]) for p in ("val", "cal", "test"))
            key = {"ensemble": ensemble, "config": config, "variant": variant}
            for i in range(len(files)):
                singles.append({**key, "model": i, **metrics(test[i], cal[i], y)})
            dev, corr = core.compute_disagreement_scores(sigmoid_clip(val))
            flagged, _ = core.flag_outlier_models(dev, corr, DEV_Z, CORR_MIN)
            keep = ~flagged
            if not keep.any():
                keep[:] = True
            for name, mask in (("raw", np.ones(len(files), dtype=bool)), ("filtered", keep)):
                result = metrics(np.median(test[mask], axis=0), np.median(cal[mask], axis=0), y)
                ensembles.append({**key, "filter": name, "models": int(mask.sum()), **result})
    return singles, ensembles


def main():
    load_data()
    OUT_DIR.mkdir(exist_ok=True, parents=True)
    singles, ensembles, competitors = [], [], []
    NC_CACHE_DIR.mkdir(exist_ok=True, parents=True)
    for ensemble, seed in enumerate(SEEDS, 1):
        split, blocks = block_split(seed)
        folder = OUT_DIR / f"ensemble_{ensemble:02d}"
        folder.mkdir(exist_ok=True)
        (folder / "split.json").write_text(json.dumps(blocks, indent=2))
        np.save(folder / "test_labels.npy", split[-1])
        files = []
        for k in range(K):
            path = folder / f"model_{k:02d}.npz"
            if not path.exists():
                print(f"Ensemble {ensemble}/{len(SEEDS)}, model {k + 1}/{K}", flush=True)
                logits = train_one_model(split, seed * 1000 + k)
                tmp = path.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, **logits)
                tmp.replace(path)
            files.append(path)
        ind, ens = summarize_ensemble(files, split[-1], ensemble)
        singles.extend(ind)
        ensembles.extend(ens)
        competitors.extend(run_competitors(split, seed, ensemble))
        pd.DataFrame(singles).to_csv(OUT_DIR / "individual.csv", index=False)
        pd.DataFrame(ensembles).to_csv(OUT_DIR / "ensembles.csv", index=False)
        pd.DataFrame(competitors).to_csv(OUT_DIR / "competitors.csv", index=False)
    cols = ["models", "f1", "precision", "recall", "fpr", "roc_auc"]
    df = pd.DataFrame(ensembles)
    summary = df.groupby(["config", "variant", "filter"])[cols].agg(["mean", "std"])
    summary.to_csv(OUT_DIR / "ensemble_summary.csv")
    competitor_summary = pd.DataFrame(competitors).groupby("method")[["f1", "recall", "precision", "fpr", "roc_auc"]].agg(["mean", "std"])
    competitor_summary.to_csv(OUT_DIR / "competitors_summary.csv")


if __name__ == "__main__":
    main()
