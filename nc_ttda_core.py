"""NC-TTDA adaptation with source-trained convolutional networks and kNN scoring."""
import copy
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.neighbors import NearestNeighbors

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAVE_OPTUNA = True
except Exception:  # pragma: no cover
    optuna = None
    HAVE_OPTUNA = False


# ============================================================
# 0. Utilities
# ============================================================
def sync_device(device):
    if device is not None and getattr(device, "type", "cpu") == "cuda":
        torch.cuda.synchronize()


HP_SPACE = {
    "n_blocks": (1, 5),
    "filters_base": [8, 16, 32, 64],
    "filter_growth": [1, 2],
    "kernel": [3, 5, 7, 9, 15],
    "stride": [1, 2, 4],
    "conv_dropout": (0.0, 0.5),
    "head": ["gap", "fc"],         # Global Pooling OR Fully Connected (Fig. 1)
    "fc_units": [16, 32, 64, 128],
    "head_dropout": (0.0, 0.5),
    "lr": (1e-4, 1e-2),            # Logarithmic scale.
}
MAX_FILTERS = 128
MAX_FLAT_FOR_FC = 16384


def conv_out_len(L, k, s):
    return (L + 2 * (k // 2) - k) // s + 1


def hp_is_valid(hp, input_len):
    """Reject invalid architectures before training, without consuming the HPO budget."""
    L, c = input_len, hp["filters_base"]
    for b in range(hp["n_blocks"]):
        L = conv_out_len(L, hp["kernel"], hp["stride"])
        c = min(hp["filters_base"] * (hp["filter_growth"] ** b), MAX_FILTERS)
    if L < 2:
        return False
    if hp["head"] == "fc" and c * L > MAX_FLAT_FOR_FC:
        return False
    return True


def sample_hp_optuna(trial):
    S = HP_SPACE
    return {
        "n_blocks": trial.suggest_int("n_blocks", *S["n_blocks"]),
        "filters_base": trial.suggest_categorical("filters_base", S["filters_base"]),
        "filter_growth": trial.suggest_categorical("filter_growth", S["filter_growth"]),
        "kernel": trial.suggest_categorical("kernel", S["kernel"]),
        "stride": trial.suggest_categorical("stride", S["stride"]),
        "conv_dropout": trial.suggest_float("conv_dropout", *S["conv_dropout"]),
        "head": trial.suggest_categorical("head", S["head"]),
        "fc_units": trial.suggest_categorical("fc_units", S["fc_units"]),
        "head_dropout": trial.suggest_float("head_dropout", *S["head_dropout"]),
        "lr": trial.suggest_float("lr", *S["lr"], log=True),
    }


def sample_hp_random(rng):
    S = HP_SPACE
    lo, hi = S["lr"]
    return {
        "n_blocks": int(rng.integers(S["n_blocks"][0], S["n_blocks"][1] + 1)),
        "filters_base": int(rng.choice(S["filters_base"])),
        "filter_growth": int(rng.choice(S["filter_growth"])),
        "kernel": int(rng.choice(S["kernel"])),
        "stride": int(rng.choice(S["stride"])),
        "conv_dropout": float(rng.uniform(*S["conv_dropout"])),
        "head": str(rng.choice(S["head"])),
        "fc_units": int(rng.choice(S["fc_units"])),
        "head_dropout": float(rng.uniform(*S["head_dropout"])),
        "lr": float(math.exp(rng.uniform(math.log(lo), math.log(hi)))),
    }


def hp_str(hp):
    return (f"B{hp['n_blocks']} f{hp['filters_base']}x{hp['filter_growth']} k{hp['kernel']} "
            f"s{hp['stride']} do{hp['conv_dropout']:.2f} {hp['head']}"
            f"{hp['fc_units'] if hp['head'] == 'fc' else ''} lr{hp['lr']:.1e}")


class HPConvNet(nn.Module):
    """Build the 1D ConvNet shown in Fig. 1. Input shape is (N, L); source normalization
    statistics are stored in the model and reused for target inputs."""

    def __init__(self, hp, input_len, n_classes=2, in_mean=0.0, in_std=1.0):
        super().__init__()
        self.hp = dict(hp)
        self.register_buffer("in_mean", torch.tensor(float(in_mean)))
        self.register_buffer("in_std", torch.tensor(float(max(in_std, 1e-8))))
        layers, c_in, L = [], 1, input_len
        c = hp["filters_base"]
        for b in range(hp["n_blocks"]):
            c = min(hp["filters_base"] * (hp["filter_growth"] ** b), MAX_FILTERS)
            k, s = hp["kernel"], hp["stride"]
            layers += [nn.Conv1d(c_in, c, k, stride=s, padding=k // 2),
                       nn.BatchNorm1d(c), nn.ReLU(), nn.Dropout(hp["conv_dropout"])]
            c_in = c
            L = conv_out_len(L, k, s)
        self.conv = nn.Sequential(*layers)
        self.head_type = hp["head"]
        if self.head_type == "gap":
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.fc1 = None
            feat_dim = c_in
        else:
            self.pool = None
            self.fc1 = nn.Sequential(nn.Linear(c_in * L, hp["fc_units"]), nn.ReLU())
            feat_dim = hp["fc_units"]
        self.drop = nn.Dropout(hp["head_dropout"])
        self.out = nn.Linear(feat_dim, n_classes)   # Softmax is applied when computing the loss or score.

    def _parts(self, x):
        x = (x.unsqueeze(1) - self.in_mean) / self.in_std
        h = self.conv(x)
        h = self.pool(h).flatten(1) if self.head_type == "gap" else self.fc1(h.flatten(1))
        h = self.drop(h)
        return h, self.out(h)

    def forward(self, x):
        return self._parts(x)[1]

    def features_at(self, x, layer="logits"):
        pen, lg = self._parts(x)
        return lg if layer == "logits" else pen


# ============================================================
# 3. Single-model training and source-only HPO
# ============================================================
@torch.no_grad()
def _eval_loss_acc(model, X, y, bs=2048):
    model.eval()
    ce = nn.CrossEntropyLoss(reduction="sum")
    tot, correct = 0.0, 0
    for i in range(0, X.shape[0], bs):
        out = model(X[i:i + bs])
        tot += ce(out, y[i:i + bs]).item()
        correct += int((out.argmax(1) == y[i:i + bs]).sum().item())
    n = max(X.shape[0], 1)
    return tot / n, correct / n


def train_hp_model(hp, Xtr_t, ytr_t, Xva_t, yva_t, device, in_mean, in_std,
                   max_epochs=30, patience=5, batch_size=128, seed=0):
    """Train with Adam and cross-entropy; early stopping uses source-validation loss."""
    torch.manual_seed(seed)
    model = HPConvNet(hp, Xtr_t.shape[1], 2, in_mean, in_std).to(device)
    opt = optim.Adam(model.parameters(), lr=hp["lr"], weight_decay=1e-5)
    ce = nn.CrossEntropyLoss()
    n = Xtr_t.shape[0]
    best_vl, best_acc, best_state, best_ep, pat = float("inf"), 0.0, None, 0, 0
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if idx.numel() < 2:
                continue
            opt.zero_grad()
            loss = ce(model(Xtr_t[idx]), ytr_t[idx])
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        vl, acc = _eval_loss_acc(model, Xva_t, yva_t)
        if np.isfinite(vl) and vl < best_vl - 1e-4:
            best_vl, best_acc, best_ep, pat = vl, acc, ep + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            pat += 1
            if pat >= patience:
                break
    if best_state is None:
        return None
    model.load_state_dict(best_state)
    model.eval()
    return model, {"val_loss": float(best_vl), "val_acc": float(best_acc), "epochs": int(best_ep)}


def hpo_objective(val_acc, val_loss):
    """Minimize source-validation error, using a small loss term to break accuracy ties."""
    return float((1.0 - val_acc) + 0.01 * min(val_loss, 10.0))


def run_hpo(Xtr, ytr, Xva, yva, device, n_trials=30, top_m=5, backend="optuna_tpe",
            seed=0, max_epochs=30, patience=5, batch_size=128,
            time_budget_s=None, log=print):
    """
    Run Bayesian optimization of HP-ConvNet on source data only.
    ``n_trials`` counts valid training runs; invalid architectures are rejected
    before training. The best ``top_m`` models by source-validation performance
    are retained. Target data are not used during HPO.
    """
    t_start = time.perf_counter()
    Xtr_t = torch.as_tensor(np.asarray(Xtr, dtype=np.float32), device=device)
    Xva_t = torch.as_tensor(np.asarray(Xva, dtype=np.float32), device=device)
    ytr_t = torch.as_tensor(np.asarray(ytr).reshape(-1).astype(np.int64), device=device)
    yva_t = torch.as_tensor(np.asarray(yva).reshape(-1).astype(np.int64), device=device)
    in_mean, in_std = float(np.mean(Xtr)), float(np.std(Xtr))
    L = int(Xtr_t.shape[1])

    top, trial_log = [], []
    n_valid, n_attempt = 0, 0
    max_attempt = max(10, n_trials * 20)

    use_optuna = backend.startswith("optuna") and HAVE_OPTUNA
    if backend.startswith("optuna") and not HAVE_OPTUNA:
        raise ImportError("Install optuna to run the source hyperparameter search.")
    rng = np.random.default_rng(seed)
    study = None
    if use_optuna:
        if backend == "optuna_gp":
            try:
                sampler = optuna.samplers.GPSampler(seed=seed)
            except Exception:
                log("  [hpo] GPSampler is unavailable; falling back to TPE.")
                sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(10, max(2, n_trials // 3)))
        else:
            sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(10, max(2, n_trials // 3)))
        study = optuna.create_study(direction="minimize", sampler=sampler)

    while n_valid < n_trials and n_attempt < max_attempt:
        if time_budget_s is not None and (time.perf_counter() - t_start) > time_budget_s:
            log(f"  [hpo] time budget of {time_budget_s}s reached after {n_valid} valid trials.")
            break
        n_attempt += 1
        trial = None
        if use_optuna:
            trial = study.ask()
            hp = sample_hp_optuna(trial)
        else:
            hp = sample_hp_random(rng)
        if not hp_is_valid(hp, L):
            if trial is not None:
                study.tell(trial, 1.5)    # Penalize an invalid architecture without training.
            continue
        res = train_hp_model(hp, Xtr_t, ytr_t, Xva_t, yva_t, device, in_mean, in_std,
                             max_epochs=max_epochs, patience=patience,
                             batch_size=batch_size, seed=seed * 10007 + n_attempt)
        if res is None:
            if trial is not None:
                study.tell(trial, 2.0)
            continue
        model, info = res
        obj = hpo_objective(info["val_acc"], info["val_loss"])
        if trial is not None:
            study.tell(trial, obj)
        n_valid += 1
        trial_log.append({"trial": n_valid, "obj": obj, **info, "hp": hp})
        top.append({"hp": hp, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "val_acc": info["val_acc"], "val_loss": info["val_loss"], "obj": obj,
                    "epochs": info["epochs"]})
        top.sort(key=lambda e: e["obj"])
        del top[top_m:]
        del model
    sync_device(device)
    dt = time.perf_counter() - t_start
    log(f"  [hpo] {backend}: trained {n_valid} models in {n_attempt} attempts; top-{len(top)} "
        f"val_acc={[round(e['val_acc'], 4) for e in top]} | {dt:.1f}s")
    return {"top": top, "in_mean": in_mean, "in_std": in_std, "input_len": L,
            "hpo_time_s": float(dt), "n_trained": int(n_valid), "n_attempts": int(n_attempt),
            "backend": backend if use_optuna else "random", "trial_log": trial_log}


def load_top_models(cache, device):
    models = []
    for e in cache["top"]:
        m = HPConvNet(e["hp"], cache["input_len"], 2, cache["in_mean"], cache["in_std"]).to(device)
        m.load_state_dict(e["state"])
        m.eval()
        models.append(m)
    return models


# ============================================================
# 4. NC-TTDA: Z-score -> PCA -> concatenation -> kNN (healthy target data only)
# ============================================================
def make_extractor(net, device, layer="logits", bs=2048):
    """Map NumPy input (N, L) to features (N, d), using the requested HPConvNet layer
    or ``get_features`` for other encoders."""
    net = net.to(device).eval()

    @torch.no_grad()
    def f(X):
        X = np.asarray(X, dtype=np.float32)
        out = []
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(device)
            z = net.features_at(xb, layer) if hasattr(net, "features_at") else net.get_features(xb)
            out.append(z.detach().cpu().numpy())
        return np.concatenate(out, 0).astype(np.float64)
    return f


class NCTTDA:
    """
    ``extractors`` contains one NumPy feature extractor per base model.
    ``adapt`` uses healthy target data only and does not update network weights.
    ``score`` returns anomaly scores; larger values indicate stronger anomalies.
    """

    def __init__(self, extractors, n_components=2, k=5, score_mode="mean"):
        assert score_mode in ("mean", "kth")
        self.extractors = list(extractors)
        self.n_components = int(n_components)
        self.k = int(k)
        self.score_mode = score_mode
        self.mu, self.sd, self.comps = [], [], []
        self.nn = None
        self.t_adapt_s = None
        self.index_bytes = 0

    def _embed(self, X):
        parts = []
        for f, mu, sd, W in zip(self.extractors, self.mu, self.sd, self.comps):
            parts.append(((f(X) - mu) / sd) @ W.T)
        return np.concatenate(parts, axis=1)

    def adapt(self, X_norm):
        t0 = time.perf_counter()
        self.mu, self.sd, self.comps = [], [], []
        embs = []
        for f in self.extractors:
            F = f(X_norm)
            mu = F.mean(0)
            sd = F.std(0, ddof=1) if len(F) > 1 else np.ones(F.shape[1])
            sd = np.where(sd < 1e-8, 1.0, sd)
            Z = (F - mu) / sd
            _, _, Vt = np.linalg.svd(Z, full_matrices=False)
            nc = min(self.n_components, Vt.shape[0])
            W = Vt[:nc]
            self.mu.append(mu)
            self.sd.append(sd)
            self.comps.append(W)
            embs.append(Z @ W.T)
        E = np.concatenate(embs, axis=1)
        k = min(self.k, len(E))
        self.nn = NearestNeighbors(n_neighbors=k).fit(E)
        self._k_eff = k
        self.index_bytes = int(E.nbytes)
        self.t_adapt_s = time.perf_counter() - t0
        return self

    def score(self, X):
        E = self._embed(X)
        d, _ = self.nn.kneighbors(E, n_neighbors=self._k_eff)
        return d.mean(1) if self.score_mode == "mean" else d[:, -1]
