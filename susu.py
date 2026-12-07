"""IEEE to SUSU transfer with one held-out operating regime per fold."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import copy
import random
import re

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
import pandas as pd
import frechet_gap_core_v4 as core

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.environ.get("FRECHET_OUTPUT_DIR", os.path.join(HERE, "results_susu"))
FEAT_DIR = os.environ.get("FRECHET_FEATURE_DIR", os.path.join(HERE, "data"))
IEEE_FEAT_PATH = os.path.join(FEAT_DIR, "ieee_env_fundnorm.npz")
SUSU_FEAT_PATH = os.path.join(FEAT_DIR, "susu_env_fundnorm.npz")

MODELS_DIR = os.path.join(OUT_DIR, "models_v6")
BASE_DIR = os.path.join(OUT_DIR, "base_cache_v6")

SAVE_JSON = os.path.join(OUT_DIR, "all_regimes_single_records.json")
ENS_JSON = os.path.join(OUT_DIR, "all_regimes_ensemble_records.json")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


SEEDS = [123, 456, 789, 1024, 2025, 3036, 4047, 5058, 6069, 7070,
         1111, 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 10101,
         42, 1, 2, 3, 4, 5, 6, 7, 8, 9]

GAP_K, GAP_RADIUS_Q, GAP_WEIGHT = 0.5, 0.95, 1.0
SOURCE_VAL_WEIGHT = 1.0
N_VAL = 400
FIT_FRAC = 0.404  # Keeps 7,408 fit windows when 400 validation windows are allocated to healthy records.
BS, ALIGN_BS = 256, 512
ADAPT_EPOCHS, ADAPT_LR = 200, 1e-4
MIN_EPOCHS, ADAPT_PATIENCE = 10, 30
WARMUP, LR_WARMUP = 5, 2
SHRINKAGE, MAX_GRAD_NORM = 0.1, 5.0
LOGIT_CLIP = core.DEFAULT_LOGIT_CLIP
GAP_EMA_MOMENTUM = 0.9
CLS_MIN_SCALE = core.DEFAULT_CLS_MIN_SCALE
SAFETY_NET_THRESHOLD_DROP = 0.10

PRETRAIN_EPOCHS, PRETRAIN_PATIENCE = 600, 150
PRETRAIN_WEIGHT_DECAY, PRETRAIN_MIN_DELTA = 1e-4, 1e-4

BRB_WINDOW_SEC, BRB_STEP_SEC = 2.0, 0.1
WINDOW_BUFFER_STEPS = int(round(BRB_WINDOW_SEC / BRB_STEP_SEC))

TARGET_FPR = 0.05
DISAGREEMENT_DEV_Z_THRESH = 2.0
DISAGREEMENT_CORR_THRESH = 0.0

CONFIGS = [
    ("baseline",   False, False, "frechet"),
    ("frechet_only", True,  False, "frechet"),
    ("frechet_gap",  True,  True,  "frechet"),
    ("coral_only", True,  False, "coral"),
    ("coral_gap",  True,  True,  "coral"),
]
CONFIG_NAMES = [c[0] for c in CONFIGS]
FALLBACK_CANDIDATE = {"frechet_gap": "frechet_only", "coral_gap": "coral_only"}
VARIANTS = ("no_adabn", "adabn")
METRIC_KEYS = ["acc", "f1", "recall_defect", "fpr", "precision", "roc_auc"]


class BrbEncoder(nn.Module):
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


def split_leave_one_regime_out(Xt, yt, meta_t, seed, target_regime,
                               n_val_total=400, fit_frac=0.4):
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
        raise ValueError(f"No records for held-out regime {target_regime}")
    if not healthy_recs:
        raise ValueError("No healthy records for the adaptation regimes")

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
    print(f"  [split LOO] test={regime_key(target_regime)} "
          f"fit={len(fit_idx)} val={len(val_idx)} test={len(test_idx)} "
          f"(h={len(test_h)}, d={len(test_d)})")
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
    """Standardize all target subsets with statistics from healthy fit windows."""
    Xf, Xv, Xte, yte, mte = split_leave_one_regime_out(
        Xt_all, yt_all, meta_t, seed, regime, n_val_total=N_VAL, fit_frac=FIT_FRAC)
    Xf_n, mean_t, std_t = normalize_data_robust(Xf)
    Xv_n, _, _ = normalize_data_robust(Xv, mean_t, std_t)
    Xte_n, _, _ = normalize_data_robust(Xte, mean_t, std_t)
    return {"fit": Xf_n.astype(np.float32), "val": Xv_n.astype(np.float32),
            "test": Xte_n.astype(np.float32), "y_test": yte, "meta_test": mte}


def recalibrate_batchnorm_fixed(net, X_target_healthy, device, n_passes=5, batch_size=256):
    bn_layers = [m for m in net.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    dropout_layers = [m for m in net.modules() if isinstance(m, nn.Dropout)]
    if not bn_layers:
        net.eval()
        return net
    orig_mom = [bn.momentum for bn in bn_layers]
    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum = None
        bn.train()
    for d in dropout_layers:
        d.eval()
    Xh = core._as_float_tensor(X_target_healthy, device)
    with torch.no_grad():
        for _ in range(n_passes):
            perm = torch.randperm(Xh.shape[0], device=device)
            for i in range(0, Xh.shape[0], batch_size):
                idx = perm[i:i + batch_size]
                if len(idx) < 2:
                    continue
                net(Xh[idx])
    for bn, m in zip(bn_layers, orig_mom):
        bn.momentum = m
    net.eval()
    return net


def sigmoid_stable(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def ensemble_metrics_from_scores(scores_test, y_test, thr):
    """Evaluate median logits at the calibrated threshold."""
    from sklearn.metrics import accuracy_score, f1_score, recall_score
    y = np.asarray(y_test).reshape(-1).astype(int)
    pred = (scores_test >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    try:
        auc = float(roc_auc_score(y, scores_test)) if len(set(y)) > 1 else float("nan")
    except Exception:
        auc = float("nan")
    return {"acc": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "precision": float(precision),
            "recall_defect": float(recall_score(y, pred, pos_label=1, zero_division=0)),
            "fpr": float(fpr), "roc_auc": auc}


def ensemble_eval(L_fit, L_test, y_test, idx):
    """Aggregate logits from the selected models."""
    med_fit = np.median(L_fit[idx], axis=0)
    med_test = np.median(L_test[idx], axis=0)
    thr = float(np.quantile(med_fit, 1.0 - TARGET_FPR))
    m = ensemble_metrics_from_scores(med_test, y_test, thr)
    m["threshold"] = thr
    m["frac_abs_med_logit_gt20"] = float((np.abs(med_test) > 20).mean())
    return m


@torch.no_grad()
def logits_of_state(net, state, X):
    net.load_state_dict(state)
    net.eval()
    return core.get_logits(net, X, DEVICE)


def build_ensembles_for_regime(reg, data):
    """Evaluate each ensemble on the shared fold split."""
    key = regime_key(reg)
    y_test = data["y_test"]
    out_recs, out_diag = [], []
    net = BrbEncoder(latent_dim=16).to(DEVICE)
    for cfg in CONFIG_NAMES:
        for variant in VARIANTS:
            state_key = "state_post" if variant == "adabn" else "state_pre"
            Lf, Lv, Lt, seeds_ok = [], [], [], []
            for seed in SEEDS:
                p = os.path.join(MODELS_DIR, key, cfg, f"model_seed{seed}.pt")
                if not os.path.exists(p):
                    continue
                ck = torch.load(p, map_location=DEVICE, weights_only=False)
                st = ck[state_key]
                Lf.append(logits_of_state(net, st, data["fit"]))
                Lv.append(logits_of_state(net, st, data["val"]))
                Lt.append(logits_of_state(net, st, data["test"]))
                seeds_ok.append(seed)
            if len(seeds_ok) != len(SEEDS):
                raise RuntimeError(f"Incomplete ensemble for {key}, {cfg}, {variant}")
            Lf, Lv, Lt = np.array(Lf), np.array(Lv), np.array(Lt)
            K = len(seeds_ok)

            dev, corr = core.compute_disagreement_scores(sigmoid_stable(Lv))
            flagged, z = core.flag_outlier_models(
                dev, corr, dev_z_thresh=DISAGREEMENT_DEV_Z_THRESH,
                corr_thresh=DISAGREEMENT_CORR_THRESH)
            keep = np.where(~flagged)[0]
            for i, s in enumerate(seeds_ok):
                out_diag.append({"regime": key, "config": cfg, "variant": variant,
                                 "seed": s, "dev": float(dev[i]), "corr": float(corr[i]),
                                 "z": float(z[i]), "excluded": bool(flagged[i]),
                                 "var_test_logit": float(np.var(Lt[i]))})

            base_rec = {"regime": key, "config": cfg, "variant": variant,
                        "n_models_total": K, "n_models_kept": int(len(keep))}
            m_raw = ensemble_eval(Lf, Lt, y_test, np.arange(K))
            out_recs.append({**base_rec, "ensemble": "raw", "n_models": K, **m_raw})
            if len(keep) >= 3:
                m_f = ensemble_eval(Lf, Lt, y_test, keep)
                out_recs.append({**base_rec, "ensemble": "filtered", "n_models": int(len(keep)), **m_f})
                loo = [ensemble_eval(Lf, Lt, y_test, np.array([j for j in keep if j != k]))
                       for k in keep]
                loo_summary = {mk: [r[mk] for r in loo] for mk in METRIC_KEYS}
                out_recs.append({**base_rec, "ensemble": "filtered_loo_mean",
                                 "n_models": int(len(keep)) - 1,
                                 **{mk: float(np.nanmean(v)) for mk, v in loo_summary.items()},
                                 **{mk + "_std": float(np.nanstd(v, ddof=1)) for mk, v in loo_summary.items()}})
            print(f"  [ens] {key} {cfg:<11} {variant:<8} K={K} kept={len(keep)} "
                f"raw F1={m_raw['f1']:.3f} FPR={m_raw['fpr']:.3f} AUC={m_raw['roc_auc']:.3f} "
                f"| frac|med logit|>20 = {m_raw['frac_abs_med_logit_gt20']:.3f}")
    return out_recs, out_diag


def get_base(seed, Xs_tr_n, ys_tr, Xs_val_n, ys_val):
    p = os.path.join(BASE_DIR, f"base_seed{seed}.pt")
    base = BrbEncoder().to(DEVICE)
    if os.path.exists(p):
        ck = torch.load(p, map_location=DEVICE, weights_only=False)
        base.load_state_dict(ck["state"])
        base.eval()
        return base, ck["src_roc_auc"], ck["src_f1"]
    src_m = None
    for attempt in range(3):
        try_seed = seed * 1000 + attempt
        torch.manual_seed(try_seed); np.random.seed(try_seed); random.seed(try_seed)
        cand = core.train_baseline_safe(
            BrbEncoder(), Xs_tr_n, ys_tr, Xs_val_n, ys_val, DEVICE,
            epochs=PRETRAIN_EPOCHS, batch_size=BS, lr=1e-4,
            patience=PRETRAIN_PATIENCE, seed=try_seed,
            weight_decay=PRETRAIN_WEIGHT_DECAY, max_grad_norm=MAX_GRAD_NORM,
            min_delta=PRETRAIN_MIN_DELTA, logit_clip=LOGIT_CLIP)
        thr_chk = core.find_threshold(cand, Xs_tr_n[ys_tr == 0], DEVICE, target_fpr=0.05)
        m_chk = core.evaluate_metrics("chk", cand, Xs_val_n, ys_val, thr_chk, DEVICE)
        base, src_m = cand, m_chk
        if m_chk["f1"] >= 0.15:
            break
        print(f"  [retry] seed {seed} attempt {attempt}: F1_src_val={m_chk['f1']:.3f} < 0.15")
    torch.save({"state": base.state_dict(), "src_roc_auc": src_m["roc_auc"],
                "src_f1": src_m["f1"]}, p)
    return base, src_m["roc_auc"], src_m["f1"]


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(BASE_DIR, exist_ok=True)
    d_ieee = np.load(IEEE_FEAT_PATH, allow_pickle=True)
    d_susu = np.load(SUSU_FEAT_PATH, allow_pickle=True)
    Xs_all = d_ieee["X"].astype(np.float32)
    ys_all = d_ieee["y"].astype(np.float32)
    meta_s = d_ieee["meta"]
    Xt_all = d_susu["X"].astype(np.float32)
    yt_all = d_susu["y"].astype(np.float32)
    meta_t = d_susu["meta"]

    regimes = sorted({parse_regime_from_meta(m) for m in meta_t if parse_regime_from_meta(m)[0] is not None},
                     key=lambda r: (r[0], r[1]))
    REGIME_KEYS = [regime_key(r) for r in regimes]
    print(f"IEEE: {Xs_all.shape} | SUSU: {Xt_all.shape}")
    print(f"SUSU regimes: {len(regimes)}: {REGIME_KEYS}")
    if len(regimes) < 2:
        raise ValueError("At least two operating regimes are required")

    records = []
    if os.path.exists(SAVE_JSON):
        try:
            with open(SAVE_JSON, "r", encoding="utf-8") as f:
                records = json.load(f)
            print(f"Resume: {len(records)} records loaded")
        except Exception:
            records = []


    def done_cfgs(regime_k, seed):
        return {r["config"] for r in records
                if r.get("regime") == regime_k and r.get("seed") == seed and r.get("type") == "single"}


    def save_records():
        tmp = SAVE_JSON + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=1, default=str)
        os.replace(tmp, SAVE_JSON)


    for si, seed in enumerate(SEEDS):
        todo_regimes = [rk for rk in REGIME_KEYS if set(CONFIG_NAMES) - done_cfgs(rk, seed)]
        if not todo_regimes:
            print(f"seed {seed}: complete")
            continue
        print(f"\n##### SEED {seed} ({si + 1}/{len(SEEDS)}) | remaining regimes: {len(todo_regimes)}")
        try:
            torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
            Xs_tr, ys_tr, Xs_val, ys_val = group_split_source(Xs_all, ys_all, meta_s, seed, val_frac=0.2)
            Xs_tr_n, mean_s, std_s = normalize_data_robust(Xs_tr)
            Xs_val_n, _, _ = normalize_data_robust(Xs_val, mean_s, std_s)
            Xs_tr_n = Xs_tr_n.astype(np.float32)
            Xs_val_n = Xs_val_n.astype(np.float32)

            base, src_auc_base, src_f1_base = get_base(seed, Xs_tr_n, ys_tr, Xs_val_n, ys_val)
            print(f"  pretraining: src val ROC-AUC={src_auc_base:.3f} F1={src_f1_base:.3f}")

            for reg in regimes:
                rk = regime_key(reg)
                if rk not in todo_regimes:
                    continue
                records[:] = [r for r in records
                              if not (r.get("regime") == rk and r.get("seed") == seed)]
                data = prepare_target(Xt_all, yt_all, meta_t, reg, seed)
                os.makedirs(os.path.join(MODELS_DIR, rk), exist_ok=True)
                saved_models, saved_src_auc = {}, {}
                line = []

                for (cfg, use_align, use_gap, align_method) in CONFIGS:
                    try:
                        if cfg == "baseline":
                            net = copy.deepcopy(base)
                        else:
                            net, info = core.train_align_gap(
                                base, Xs_tr_n, ys_tr, Xs_val_n, ys_val, DEVICE,
                                data["fit"], data["val"],
                                use_align=use_align, use_gap=use_gap,
                                align_method=align_method,
                                gap_k=GAP_K, gap_radius_quantile=GAP_RADIUS_Q,
                                gap_weight=GAP_WEIGHT, epochs=ADAPT_EPOCHS,
                                batch_size=BS, lr=ADAPT_LR, align_batch_size=ALIGN_BS,
                                warmup=WARMUP, patience=ADAPT_PATIENCE,
                                min_epochs=MIN_EPOCHS, source_val_weight=SOURCE_VAL_WEIGHT,
                                shrinkage=SHRINKAGE, max_grad_norm=MAX_GRAD_NORM,
                                lr_warmup_epochs=LR_WARMUP, seed=seed,
                                logit_clip=LOGIT_CLIP, gap_ema_momentum=GAP_EMA_MOMENTUM,
                                cls_min_scale=CLS_MIN_SCALE)

                        saved_models[cfg] = copy.deepcopy(net)
                        net_pre = copy.deepcopy(net)
                        net = recalibrate_batchnorm_fixed(net, data["fit"], DEVICE)

                        src_thr_a = core.find_threshold(net, Xs_tr_n[ys_tr == 0], DEVICE, target_fpr=0.05)
                        src_m_a = core.evaluate_metrics(f"{cfg}_src", net, Xs_val_n, ys_val, src_thr_a, DEVICE)
                        saved_src_auc[cfg] = src_m_a["roc_auc"]

                        fallback, fallback_cfg = False, None
                        if cfg != "baseline" and src_m_a["roc_auc"] < src_auc_base - SAFETY_NET_THRESHOLD_DROP:
                            cand = FALLBACK_CANDIDATE.get(cfg)
                            if (cand is not None and cand in saved_models
                                    and saved_src_auc.get(cand, -1) >= src_auc_base - SAFETY_NET_THRESHOLD_DROP):
                                net = copy.deepcopy(saved_models[cand]); fallback_cfg = cand
                            else:
                                net = copy.deepcopy(base); fallback_cfg = "baseline"
                            net_pre = copy.deepcopy(net)
                            net = recalibrate_batchnorm_fixed(net, data["fit"], DEVICE)
                            fallback = True

                        thr_post = core.find_threshold(net, data["fit"], DEVICE, target_fpr=TARGET_FPR)
                        thr_pre = core.find_threshold(net_pre, data["fit"], DEVICE, target_fpr=TARGET_FPR)
                        m_post = core.evaluate_metrics(cfg, net, data["test"], data["y_test"], thr_post, DEVICE)
                        m_pre = core.evaluate_metrics(cfg, net_pre, data["test"], data["y_test"], thr_pre, DEVICE)

                        ck_dir = os.path.join(MODELS_DIR, rk, cfg)
                        os.makedirs(ck_dir, exist_ok=True)
                        torch.save({"seed": seed, "config": cfg, "regime": rk,
                                    "state_post": net.state_dict(),
                                    "state_pre": net_pre.state_dict(),
                                    "fallback_to": fallback_cfg},
                                   os.path.join(ck_dir, f"model_seed{seed}.pt"))

                        rec = {"type": "single", "regime": rk, "seed": int(seed), "config": cfg,
                               "fallback": fallback, "fallback_to": fallback_cfg,
                               "src_roc_auc_after": src_m_a["roc_auc"],
                               "src_roc_auc_baseline": src_auc_base}
                        for mk in METRIC_KEYS:
                            rec[f"{mk}_adabn"] = m_post[mk]
                            rec[f"{mk}_no_adabn"] = m_pre[mk]
                        records.append(rec)
                        save_records()
                        line.append(f"{cfg}: F1 {m_pre['f1']:.2f}->{m_post['f1']:.2f}"
                                    + ("[FB]" if fallback else ""))
                        print(f"  >> {rk} seed={seed} {cfg:<11} "
                            f"F1={m_post['f1']:.3f} (no_adabn {m_pre['f1']:.3f}) "
                            f"rec={m_post['recall_defect']:.3f} fpr={m_post['fpr']:.3f} "
                            f"auc={m_post['roc_auc']:.3f}" + (f" [FALLBACK->{fallback_cfg}]" if fallback else ""))
                    except Exception as e:
                        print(f"  [!] {rk} seed={seed} config {cfg} failed: {e}")
                        raise
                print(f"  {rk}: " + " | ".join(line))
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"[!] seed {seed} failed: {e}")
            raise

    print("\n" + "=" * 80)
    print("Evaluating ensembles")
    print("=" * 80)
    ens_records, ens_diag = [], []
    for reg in regimes:
        rk = regime_key(reg)
        data_fixed = prepare_target(Xt_all, yt_all, meta_t, reg, SEEDS[0])
        r_recs, r_diag = build_ensembles_for_regime(reg, data_fixed)
        ens_records += r_recs
        ens_diag += r_diag
        f = {(r["config"], r["variant"]): r for r in r_recs if r["ensemble"] == "filtered"}
        parts = []
        for cfg in ("baseline", "frechet_gap", "coral_gap"):
            a, b = f.get((cfg, "no_adabn")), f.get((cfg, "adabn"))
            if a and b:
                parts.append(f"{cfg}: F1 {a['f1']:.2f}/{b['f1']:.2f}")
        print(f"  {rk}: ensemble(filtered) F1 no_adabn/adabn | " + " | ".join(parts))

    with open(ENS_JSON, "w", encoding="utf-8") as f:
        json.dump({"records": ens_records, "diagnostics": ens_diag}, f,
                  ensure_ascii=False, indent=1, default=str)


    pd.DataFrame(records).to_csv(os.path.join(OUT_DIR, "all_regimes_single_records.csv"),
                                 index=False, encoding="utf-8-sig")
    pd.DataFrame(ens_records).to_csv(os.path.join(OUT_DIR, "all_regimes_ensembles.csv"),
                                     index=False, encoding="utf-8-sig")
    pd.DataFrame(ens_diag).to_csv(os.path.join(OUT_DIR, "all_regimes_ensemble_diagnostics.csv"),
                                  index=False, encoding="utf-8-sig")
    rows = []
    for rk in REGIME_KEYS:
        for cfg in CONFIG_NAMES:
            for variant in VARIANTS:
                sub = [r for r in records if r["regime"] == rk and r["config"] == cfg]
                if not sub:
                    continue
                row = {"regime": rk, "config": cfg, "adabn": variant == "adabn", "n_seeds": len(sub)}
                for mk in METRIC_KEYS:
                    v = np.array([r[f"{mk}_{variant}"] for r in sub], float)
                    row[f"{mk}_mean"] = float(np.nanmean(v))
                    row[f"{mk}_std"] = float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0
                rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "all_regimes_single_summary.csv"),
                              index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
