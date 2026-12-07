# -*- coding: utf-8 -*-
"""
Shared implementation of Fréchet alignment, CORAL, and GAP.

The Fréchet alignment and GAP terms are used by the proposed method.
CORAL is retained as a comparison baseline. This module also contains
the common training, thresholding, evaluation, and ensemble-filtering
utilities used in the Motor and SUSU experiments.
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                             roc_auc_score, average_precision_score)

# ============================================================
# 0. Constants
# ============================================================
DEFAULT_LOGIT_CLIP = 20.0
DEFAULT_CLS_MIN_SCALE = 0.001
ALIGN_METHODS = ("frechet", "coral")

# ============================================================
# 1. Fréchet distance
# ============================================================
def newton_schulz_sqrt(A, num_iters=20, eps=1e-12):
    """Approximate the matrix square root with Newton–Schulz iterations."""
    d = A.shape[0]
    normA = torch.norm(A, p="fro")
    if normA < eps:
        return torch.zeros_like(A)
    Y = A / normA
    I = torch.eye(d, device=A.device, dtype=A.dtype)
    Z = I.clone()
    for _ in range(num_iters):
        T = 0.5 * (3.0 * I - Z @ Y)
        Y = Y @ T
        Z = T @ Z
    return Y * torch.sqrt(normA)


def regularize_covariance(centered, shrinkage=0.1, eps_rel=1e-3, eps_floor=1e-6):
    """Apply fixed shrinkage toward an isotropic matrix and add ridge regularization."""
    d = centered.shape[1]
    C = (centered.T @ centered) / max(centered.shape[0] - 1, 1)
    iso = (torch.trace(C) / d) * torch.eye(d, device=C.device)
    C = (1.0 - shrinkage) * C + shrinkage * iso
    ridge = eps_rel * (torch.trace(C) / d).item() + eps_floor
    C = C + ridge * torch.eye(d, device=C.device)
    return 0.5 * (C + C.T)


def frechet_components(x, y, shrinkage=0.1, eps_rel=1e-3, eps_floor=1e-6):
    """Return the mean and covariance terms of the Fréchet alignment loss."""
    mu_x, mu_y = x.mean(0), y.mean(0)
    xc, yc = x - mu_x, y - mu_y
    d = x.shape[1]
    Cx = regularize_covariance(xc, shrinkage=shrinkage, eps_rel=eps_rel, eps_floor=eps_floor)
    Cy = regularize_covariance(yc, shrinkage=shrinkage, eps_rel=eps_rel, eps_floor=eps_floor)
    sqrt_Cx = newton_schulz_sqrt(Cx)
    M = sqrt_Cx @ Cy @ sqrt_Cx
    M = 0.5 * (M + M.T)
    trace_sqrt = torch.trace(newton_schulz_sqrt(M))
    mean_diff = torch.sum((mu_x - mu_y) ** 2) / d
    cov_diff = torch.clamp(
        (torch.trace(Cx) + torch.trace(Cy) - 2.0 * trace_sqrt) / d, min=0.0)
    return mean_diff, cov_diff, mu_x.detach(), Cx.detach()


# ============================================================
# 1b. CORAL baseline
# ============================================================
def coral_components(x, y, shrinkage=0.1, eps_rel=1e-3, eps_floor=1e-6):
    """
    Compute the mean and covariance terms used by the CORAL baseline.

    The mean term uses the same scaling as the Fréchet loss. The covariance
    term is ||Cx - Cy||_F^2 / (4 d^2). Both methods use the same covariance
    regularization.
    """
    mu_x, mu_y = x.mean(0), y.mean(0)
    xc, yc = x - mu_x, y - mu_y
    d = x.shape[1]
    Cx = regularize_covariance(xc, shrinkage=shrinkage, eps_rel=eps_rel, eps_floor=eps_floor)
    Cy = regularize_covariance(yc, shrinkage=shrinkage, eps_rel=eps_rel, eps_floor=eps_floor)
    mean_diff = torch.sum((mu_x - mu_y) ** 2) / d
    cov_diff = torch.sum((Cx - Cy) ** 2) / (4.0 * d * d)
    return mean_diff, cov_diff, mu_x.detach(), Cx.detach()


# ============================================================
# 2. GAP loss
# ============================================================
def l2_normalize(z, eps=1e-8):
    return z / (z.norm(dim=-1, keepdim=True) + eps)


def gap_loss(z_defect, mu_h, R, k):
    """Penalize source-defect embeddings that remain inside the healthy region."""
    dist_d = torch.norm(z_defect - mu_h, dim=1)
    return torch.clamp(R * (1.0 + k) - dist_d, min=0.0).mean()


# ============================================================
# 2b. GAP reference statistics
# ============================================================
def compute_frozen_anchor(net, Xs_healthy, Xs_defect, gap_radius_quantile=0.95, device=None):
    """Compute reference statistics used to monitor representation drift."""
    net.eval()
    with torch.no_grad():
        z_h = net.get_features(Xs_healthy.to(device) if device is not None else Xs_healthy)
        z_d = net.get_features(Xs_defect.to(device) if device is not None else Xs_defect)
        mu_h = z_h.mean(0)
        R = torch.quantile(torch.norm(z_h - mu_h, dim=1), gap_radius_quantile)
        ref_sq_norm = 0.5 * (z_h.pow(2).sum(1).mean() + z_d.pow(2).sum(1).mean())
    return mu_h.detach(), R.detach(), ref_sq_norm.detach()


# ============================================================
# 3. Training stabilizers
# ============================================================
class LossNormalizer:
    """Normalize loss terms using their running magnitudes."""

    def __init__(self, names, momentum=0.95, init_batches=10, min_scale=None):
        self.momentum = momentum
        self.scale = {n: None for n in names}
        self.init_count = {n: 0 for n in names}
        self.init_sum = {n: 0.0 for n in names}
        self.init_batches = init_batches
        self.min_scale = min_scale or {}

    def normalize(self, losses):
        out = {}
        for name, val in losses.items():
            v = val.item() if isinstance(val, torch.Tensor) else float(val)
            v = max(v, 1e-6)
            if self.init_count[name] < self.init_batches:
                self.init_sum[name] += v
                self.init_count[name] += 1
                if self.init_count[name] == self.init_batches:
                    self.scale[name] = self.init_sum[name] / self.init_batches
                    if name in self.min_scale:
                        self.scale[name] = max(self.scale[name], self.min_scale[name])
                prelim = max(self.init_sum[name] / max(self.init_count[name], 1), 1e-3)
                out[name] = val / prelim
            else:
                new_scale = self.momentum * self.scale[name] + (1.0 - self.momentum) * v
                if name in self.min_scale:
                    new_scale = max(new_scale, self.min_scale[name])
                self.scale[name] = new_scale
                out[name] = val / self.scale[name]
        return out


class SmoothedEarlyStopping:
    """Early stopping based on an exponentially smoothed validation score."""

    def __init__(self, patience=5, min_epochs=5, score_momentum=0.7):
        self.patience = patience
        self.min_epochs = min_epochs
        self.score_momentum = score_momentum
        self.smoothed_score = None
        self.best_score = float("inf")
        self.best_state = None
        self.best_epoch = None
        self.patience_counter = 0

    def step(self, epoch, raw_score, state_dict_fn, eligible=True):
        if self.smoothed_score is None:
            self.smoothed_score = raw_score
        else:
            m = self.score_momentum
            self.smoothed_score = m * self.smoothed_score + (1.0 - m) * raw_score
        is_best = False
        if eligible:
            if self.smoothed_score < self.best_score:
                self.best_score = self.smoothed_score
                self.best_state = state_dict_fn()
                self.best_epoch = epoch + 1
                self.patience_counter = 0
                is_best = True
            else:
                self.patience_counter += 1
        should_stop = ((epoch + 1 >= self.min_epochs)
                       and (self.patience_counter >= self.patience) and eligible)
        return should_stop, self.smoothed_score, is_best


def safe_optimizer_step(net, opt, total_loss, max_grad_norm=1.0):
    """Apply one optimizer step after checking the loss and gradients."""
    opt.zero_grad()
    if not torch.isfinite(total_loss):
        return False
    total_loss.backward()
    params = list(net.parameters())
    for p in params:
        if p.grad is not None and not torch.isfinite(p.grad).all():
            opt.zero_grad()
            return False
    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    opt.step()
    return True


# ============================================================
# 4. Helper functions
# ============================================================
def _as_float_tensor(X, device=None):
    t = X.float() if torch.is_tensor(X) else torch.tensor(np.asarray(X), dtype=torch.float32)
    return t.to(device) if device is not None else t


def _as_label_tensor(Y, device=None):
    t = (Y.float().reshape(-1) if torch.is_tensor(Y)
         else torch.tensor(np.asarray(Y).reshape(-1), dtype=torch.float32))
    t = t.unsqueeze(1)
    return t.to(device) if device is not None else t


def make_es_score(source_val_loss, target_val_loss, source_val_weight=1.0):
    return float(target_val_loss) + float(source_val_weight) * float(source_val_loss)


# ============================================================
# 5. Source-domain baseline
# ============================================================
def train_baseline_safe(model, Xs_tr, Ys_tr, Xs_val, Ys_val, device,
                        epochs=200, batch_size=256, lr=1e-4, patience=30, seed=42,
                        weight_decay=1e-4, max_grad_norm=5.0, min_delta=1e-4,
                        logit_clip=DEFAULT_LOGIT_CLIP):
    """Train the source-domain classifier with early stopping."""
    torch.manual_seed(seed)
    model = model.to(device)
    crit = nn.BCEWithLogitsLoss()
    train_loader = DataLoader(
        TensorDataset(torch.tensor(Xs_tr, dtype=torch.float32),
                      torch.tensor(Ys_tr, dtype=torch.float32).unsqueeze(1)),
        batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(
        TensorDataset(torch.tensor(Xs_val, dtype=torch.float32),
                      torch.tensor(Ys_val, dtype=torch.float32).unsqueeze(1)),
        batch_size=batch_size, shuffle=False)
    opt = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_vl, best_state, pat = float("inf"), None, 0
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            logits = model(xb).clamp(-logit_clip, logit_clip)
            loss = crit(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            opt.step()
        model.eval()
        vl = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb).clamp(-logit_clip, logit_clip)
                vl += crit(logits, yb).item()
        vl /= max(len(val_loader), 1)
        if vl < best_vl - min_delta:
            best_vl, best_state, pat = vl, copy.deepcopy(model.state_dict()), 0
        else:
            pat += 1
        if (epoch + 1) % 50 == 0:
            print(f"  ep {epoch + 1} | val={vl:.6f} (best={best_vl:.6f}, pat={pat})")
        if pat >= patience:
            print(f"  Early stop ep {epoch + 1} (best val={best_vl:.6f})")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# ============================================================
# 6. Thresholding and evaluation
# ============================================================
def recalibrate_batchnorm(net, X_target_healthy, device, n_passes=5, batch_size=256):
    """Re-estimate BatchNorm statistics using healthy target samples."""
    bn_layers = [m for m in net.modules()
                 if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d))]
    if not bn_layers:
        return net
    orig_momentum = [bn.momentum for bn in bn_layers]
    for bn in bn_layers:
        bn.reset_running_stats()
        bn.momentum = None
    Xh = _as_float_tensor(X_target_healthy, device)
    net.train()
    with torch.no_grad():
        for _ in range(n_passes):
            perm = torch.randperm(Xh.shape[0], device=device)
            for i in range(0, Xh.shape[0], batch_size):
                idx = perm[i:i + batch_size]
                if len(idx) < 2:
                    continue
                net(Xh[idx])
    for bn, m in zip(bn_layers, orig_momentum):
        bn.momentum = m
    net.eval()
    return net


def find_threshold(net, X_healthy, device, target_fpr=0.05):
    """Set the decision threshold from healthy validation scores."""
    net.eval()
    with torch.no_grad():
        logits = net(_as_float_tensor(X_healthy, device)).cpu().numpy().ravel()
    if not np.isfinite(logits).all():
        n_bad = int((~np.isfinite(logits)).sum())
        print(f"  [!] find_threshold: removed {n_bad}/{len(logits)} non-finite logits")
        logits = logits[np.isfinite(logits)]
    if len(logits) == 0:
        return float("inf")
    return float(np.quantile(logits, 1.0 - target_fpr))


def evaluate_metrics(name, net, X, Y, threshold, device, verbose=False):
    """Evaluate binary fault-detection metrics at a fixed threshold."""
    net.eval()
    X_arr = np.asarray(X)
    Y_arr = np.asarray(Y).reshape(-1).astype(int)
    with torch.no_grad():
        logits = net(_as_float_tensor(X_arr, device)).cpu().numpy().ravel()
    pred = (logits > float(threshold)).astype(int)
    acc = accuracy_score(Y_arr, pred)
    f1 = f1_score(Y_arr, pred, zero_division=0)
    recall_healthy = recall_score(Y_arr, pred, pos_label=0, zero_division=0)
    recall_defect = recall_score(Y_arr, pred, pos_label=1, zero_division=0)
    tp = int(np.logical_and(pred == 1, Y_arr == 1).sum())
    fp = int(np.logical_and(pred == 1, Y_arr == 0).sum())
    fn = int(np.logical_and(pred == 0, Y_arr == 1).sum())
    tn = int(np.logical_and(pred == 0, Y_arr == 0).sum())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    try:
        roc_auc = float(roc_auc_score(Y_arr, logits)) if len(set(Y_arr)) > 1 else float("nan")
        pr_auc = float(average_precision_score(Y_arr, logits)) if len(set(Y_arr)) > 1 else float("nan")
    except Exception:
        roc_auc, pr_auc = float("nan"), float("nan")
    return {"name": name, "threshold": float(threshold), "acc": float(acc),
            "f1": float(f1), "precision": float(precision),
            "recall_healthy": float(recall_healthy), "recall_defect": float(recall_defect),
            "fpr": float(fpr), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "roc_auc": roc_auc, "pr_auc": pr_auc,
            "n_test": int(len(Y_arr)),
            "n_test_healthy": int((Y_arr == 0).sum()),
            "n_test_defect": int((Y_arr == 1).sum())}


# ============================================================
# 7. Inference utilities
# ============================================================
@torch.no_grad()
def get_logits(net, X, device, bs=512):
    """Return model logits in batches."""
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = _as_float_tensor(X[i:i + bs], device)
        out.append(net(xb).cpu().numpy().ravel())
    return np.concatenate(out) if out else np.array([])


# ============================================================
# 7b. Ensemble disagreement filtering
# ============================================================
def compute_disagreement_scores(probs_stack):
    """
    Compute per-model disagreement on a shared held-out target-healthy set.

    Parameters
    ----------
    probs_stack : array of shape (n_models, n_samples)
        Predicted probabilities on the same validation samples.

    Returns
    -------
    dev : ndarray
        Mean absolute deviation from the ensemble median for each model.
    corr : ndarray
        Pearson correlation with the ensemble median for each model.
    """
    probs = np.asarray(probs_stack, dtype=np.float64)
    median = np.median(probs, axis=0)
    dev = np.mean(np.abs(probs - median), axis=1)
    corr = np.empty(probs.shape[0])
    med_std = np.std(median)
    for k in range(probs.shape[0]):
        pk_std = np.std(probs[k])
        if pk_std < 1e-9 or med_std < 1e-9:
            corr[k] = 0.0
        else:
            corr[k] = float(np.corrcoef(probs[k], median)[0, 1])
    return dev, corr


def flag_outlier_models(dev, corr, dev_z_thresh=2.0, corr_thresh=0.0):
    """
    Flag models with unusually large deviation or low correlation.

    Both criteria are computed from the ensemble predictions on the
    validation set; test labels are not used.
    """
    dev = np.asarray(dev, dtype=np.float64)
    corr = np.asarray(corr, dtype=np.float64)
    mu = float(np.mean(dev))
    sd = float(np.std(dev, ddof=1)) if len(dev) > 1 else 0.0
    z = (dev - mu) / (sd + 1e-9)
    flagged = (z > dev_z_thresh) | (corr <= corr_thresh)
    return flagged, z


# ============================================================
# 8. Main adaptation trainer
# ============================================================
def train_align_gap(base, Xs_tr, Ys_tr, Xs_val, Ys_val, device,
                    Xt_h_fit, Xt_h_val,
                    use_align=True, use_gap=True,
                    align_method="frechet",
                    gap_k=0.5, gap_radius_quantile=0.95, gap_weight=1.0,
                    epochs=200, batch_size=256, lr=1e-4, align_batch_size=512,
                    warmup=5, patience=30, min_epochs=10,
                    score_momentum=0.7, source_val_weight=1.0,
                    shrinkage=0.1, max_grad_norm=5.0,
                    lr_warmup_epochs=2, seed=42,
                    logit_clip=DEFAULT_LOGIT_CLIP,
                    gap_ema_momentum=0.9,
                    cls_min_scale=DEFAULT_CLS_MIN_SCALE):
    """
    Adapt a source-trained model using healthy target samples.

    `Xt_h_fit` is used for feature alignment, while `Xt_h_val` is used
    for early stopping. `align_method` selects Fréchet or CORAL alignment.
    """
    if align_method not in ALIGN_METHODS:
        raise ValueError(f"align_method must be one of {ALIGN_METHODS}, got {align_method}")

    torch.manual_seed(seed)
    net = copy.deepcopy(base).to(device)
    Xs_t = _as_float_tensor(Xs_tr, device)
    Ys_t = _as_label_tensor(Ys_tr, device)
    Xv = _as_float_tensor(Xs_val, device)
    Yv = _as_label_tensor(Ys_val, device)
    Xs_healthy = Xs_t[Ys_t.squeeze(1) == 0]
    Xs_defect = Xs_t[Ys_t.squeeze(1) == 1]
    n_s_healthy = int(Xs_healthy.shape[0])
    n_s_defect = int(Xs_defect.shape[0])

    if use_align and n_s_healthy == 0:
        raise ValueError("need source healthy")
    if use_gap and n_s_defect == 0:
        raise ValueError("need source defects for gap")

    Xt_fit_t, n_t_fit = None, 0
    if use_align:
        Xt_fit_t = _as_float_tensor(Xt_h_fit, device)
        n_t_fit = int(Xt_fit_t.shape[0])
        if n_t_fit == 0:
            raise ValueError("target fit empty")

    Xt_val_t = _as_float_tensor(Xt_h_val, device)
    Yt_val_t = torch.zeros((Xt_val_t.shape[0], 1), device=device)

    # Average the separately normalized mean and covariance terms.
    w = {"cls": 1.0, "frechet_mean": 0.5, "frechet_cov": 0.5, "gap": gap_weight}

    source_loader = DataLoader(TensorDataset(Xs_t, Ys_t), batch_size=batch_size,
                               shuffle=True, drop_last=False)
    steps_per_epoch = max(len(source_loader), 1)
    align_bs = max(2, min(int(align_batch_size), n_s_healthy, n_t_fit)) if use_align else 0
    gap_bs = max(1, min(int(align_batch_size), n_s_defect)) if use_gap else 0

    param_groups = [{"params": list(net.parameters()), "lr": lr}]
    base_lrs = [pg["lr"] for pg in param_groups]
    opt = optim.Adam(param_groups)
    crit = nn.BCEWithLogitsLoss()

    norm_names = ["cls"]
    if use_align:
        norm_names += ["mean", "cov"]
    if use_gap:
        norm_names.append("gap")
    min_scale = {"cls": cls_min_scale, "mean": 0.01, "cov": 0.01, "gap": 0.01}
    normalizer = LossNormalizer(norm_names, momentum=0.95, init_batches=10, min_scale=min_scale)

    stopper = SmoothedEarlyStopping(patience=patience, min_epochs=min_epochs,
                                    score_momentum=score_momentum)
    warmup_eff = max(1, int(warmup))
    lr_warmup_steps = (max(1, int(lr_warmup_epochs) * steps_per_epoch)
                       if lr_warmup_epochs and lr_warmup_epochs > 0 else 0)

    global_step, nan_cnt, stopped_epoch = 0, 0, 0
    history = []

    mu_h_ema, R_ema = None, None
    diag_ref_mu_h, diag_ref_sq_norm = None, None
    if use_gap:
        diag_ref_mu_h, _, diag_ref_sq_norm = compute_frozen_anchor(
            base.to(device), Xs_healthy, Xs_defect,
            gap_radius_quantile=gap_radius_quantile, device=device)
        _rng = np.random.default_rng(seed)
        diag_h_idx = torch.as_tensor(
            _rng.choice(n_s_healthy, size=min(2000, n_s_healthy), replace=False),
            device=device)
        diag_d_idx = torch.as_tensor(
            _rng.choice(n_s_defect, size=min(2000, n_s_defect), replace=False),
            device=device)

    for epoch in range(epochs):
        net.train()
        ramp = min(1.0, (epoch + 1) / warmup_eff)
        nan_break = False
        for xb, yb in source_loader:
            if lr_warmup_steps > 0:
                frac = min(1.0, (global_step + 1) / lr_warmup_steps)
                for pg, base_lr in zip(opt.param_groups, base_lrs):
                    pg["lr"] = base_lr * frac
            xb, yb = xb.to(device), yb.to(device)

            raw = {"cls": crit(net(xb).clamp(-logit_clip, logit_clip), yb)}

            z_s_align = None
            if use_align:
                idx_sh = torch.randperm(n_s_healthy, device=device)[:align_bs]
                idx_t = torch.randperm(n_t_fit, device=device)[:align_bs]
                z_s_align = net.get_features(Xs_healthy[idx_sh])
                z_t = net.get_features(Xt_fit_t[idx_t])

                if align_method == "frechet":
                    mean_diff, cov_diff, _, _ = frechet_components(z_s_align, z_t, shrinkage=shrinkage)
                    raw["mean"] = mean_diff
                    raw["cov"] = cov_diff
                elif align_method == "coral":
                    mean_diff, cov_diff, _, _ = coral_components(z_s_align, z_t, shrinkage=shrinkage)
                    raw["mean"] = mean_diff
                    raw["cov"] = cov_diff

            if use_gap:
                if z_s_align is not None:
                    z_sh = z_s_align
                else:
                    idx_hg = torch.randperm(n_s_healthy, device=device)[:max(2, min(int(align_batch_size), n_s_healthy))]
                    z_sh = net.get_features(Xs_healthy[idx_hg])
                z_sh_n = l2_normalize(z_sh)
                with torch.no_grad():
                    mu_h_batch = z_sh_n.detach().mean(0)
                    dists_h = torch.norm(z_sh_n.detach() - mu_h_batch, dim=1)
                    R_batch = torch.quantile(dists_h, gap_radius_quantile)
                    if mu_h_ema is None:
                        mu_h_ema, R_ema = mu_h_batch.clone(), R_batch.clone()
                    else:
                        mu_h_ema = gap_ema_momentum * mu_h_ema + (1.0 - gap_ema_momentum) * mu_h_batch
                        R_ema = gap_ema_momentum * R_ema + (1.0 - gap_ema_momentum) * R_batch
                idx_d = torch.randperm(n_s_defect, device=device)[:gap_bs]
                z_d = net.get_features(Xs_defect[idx_d])
                z_d_n = l2_normalize(z_d)
                raw["gap"] = gap_loss(z_d_n, mu_h_ema, R_ema, gap_k)

            normed = normalizer.normalize(raw)

            total = w["cls"] * normed["cls"]
            if use_align:
                total = total + ramp * (w["frechet_mean"] * normed["mean"]
                                        + w["frechet_cov"] * normed["cov"])
            if use_gap:
                total = total + ramp * w["gap"] * normed["gap"]

            ok = safe_optimizer_step(net, opt, total, max_grad_norm=max_grad_norm)
            global_step += 1
            if not ok:
                nan_cnt += 1
                if nan_cnt > 20:
                    stopped_epoch = epoch + 1
                    nan_break = True
                    break
                continue
            nan_cnt = 0

        if nan_break:
            break

        net.eval()
        with torch.no_grad():
            vl = crit(net(Xv).clamp(-logit_clip, logit_clip), Yv).item()
            tvl = crit(net(Xt_val_t).clamp(-logit_clip, logit_clip), Yt_val_t).item()
        score = make_es_score(vl, tvl, source_val_weight=source_val_weight)
        if not np.isfinite(score):
            score = 1e9

        if use_gap:
            with torch.no_grad():
                z_h_diag = net.get_features(Xs_healthy[diag_h_idx])
                z_d_diag = net.get_features(Xs_defect[diag_d_idx])
                mu_h_diag = z_h_diag.mean(0)
                anchor_drift = torch.norm(mu_h_diag - diag_ref_mu_h).item()
                norm_ratio = (0.5 * (z_h_diag.pow(2).sum(1).mean()
                                     + z_d_diag.pow(2).sum(1).mean())
                              / (diag_ref_sq_norm + 1e-8)).item()
            history.append({"epoch": epoch + 1, "anchor_drift": anchor_drift,
                            "norm_ratio": norm_ratio})

        eligible = (epoch + 1) >= warmup_eff
        should_stop, smoothed, is_best = stopper.step(
            epoch, score, lambda: copy.deepcopy(net.state_dict()), eligible=eligible)
        stopped_epoch = epoch + 1
        if should_stop:
            break

    if stopper.best_state is not None:
        net.load_state_dict(stopper.best_state)

    info = {"stopped_epoch": stopped_epoch, "best_epoch": stopper.best_epoch,
            "use_align": use_align, "use_gap": use_gap,
            "align_method": align_method if use_align else None,
            "gap_k": gap_k if use_gap else None,
            "gap_ema_momentum": gap_ema_momentum if use_gap else None,
            "logit_clip": logit_clip,
            "cls_min_scale": cls_min_scale}
    if use_gap and history:
        info["history"] = history
        info["final_anchor_drift"] = history[-1]["anchor_drift"]
        info["max_anchor_drift"] = float(max(h["anchor_drift"] for h in history))
        info["final_norm_ratio"] = history[-1]["norm_ratio"]
        info["max_norm_ratio"] = float(max(h["norm_ratio"] for h in history))
    return net, info