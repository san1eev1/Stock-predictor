"""Shared LightGBM training: early stopping + a small seed ensemble.

1. Early stopping: hold out the most recent 15% of dates (after a gap so no
   label overlaps), grow trees until the held-out error stops improving, and
   remember how many trees were useful.
2. Refit on all data with that number of trees (+10% for the extra data).
3. Train `n_seeds` models with different random seeds and average them:
   steadier predictions for a few seconds of extra training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MAX_ROUNDS = 1500
PATIENCE = 50
HOLDOUT = 0.15
ENGINE_KEYS = ("num_rounds", "early_stopping", "n_seeds", "rank_objective", "top_features",
               "horizon", "linear_blend", "es_metric", "windows", "select")
RIDGE_ALPHA = 0.01      # ridge penalty per training row (features are standardised)
RANK_BINS = 10          # relevance levels for the ranking objective
# Regularisation floor for noisy market data (research report "Improving model accuracy and
# labelling"; Numerai / Kaggle finance practice): a split must be backed by at least
# MIN_LEAF rows (one day has only ~250 stocks) and each tree sees at most MAX_FEATURE_FRACTION
# of the features. Tuned or saved settings looser than this are tightened.
MIN_LEAF = 1000
MAX_FEATURE_FRACTION = 0.5


def regularised(params: dict) -> dict:
    """`params` with the regularisation floor applied."""
    p = dict(params)
    p["min_data_in_leaf"] = max(int(p.get("min_data_in_leaf", MIN_LEAF)), MIN_LEAF)
    p["feature_fraction"] = min(float(p.get("feature_fraction", MAX_FEATURE_FRACTION)),
                                MAX_FEATURE_FRACTION)
    return p


class Ensemble:
    """Average of one or more LightGBM boosters, with one interface for all callers."""

    def __init__(self, boosters: list, rounds: int | None = None, used: list[str] | None = None,
                 linear: dict | None = None, short: list | None = None):
        self.boosters = boosters
        self.short = short or []  # two-sided ranking: rankers of the WORST stocks (subtracted)
        self.rounds = rounds
        self.used = used          # feature subset the boosters were trained on (None = all)
        self.linear = linear      # optional ridge model mixed in (different kind of model)

    def _select(self, X, all_cols: list[str] | None = None):
        if self.used is None or not hasattr(X, "columns"):
            return X
        return X[self.used]

    def predict(self, X, pred_contrib: bool = False):
        Xs = self._select(X)
        preds = [b.predict(Xs, pred_contrib=pred_contrib) for b in self.boosters]
        out = np.mean(preds, axis=0)
        if self.short:
            out = out - np.mean([b.predict(Xs, pred_contrib=pred_contrib) for b in self.short],
                                axis=0)
        if self.linear and not pred_contrib:
            out = mix(out, ridge_predict(self.linear, Xs), self.linear)
        if pred_contrib and self.used is not None and hasattr(X, "columns"):
            # Expand contributions back to all columns (unused features contribute 0).
            full = np.zeros((out.shape[0], X.shape[1] + 1))
            idx = [list(X.columns).index(c) for c in self.used]
            full[:, idx] = out[:, :-1]
            full[:, -1] = out[:, -1]
            return full
        return out

    def feature_importance(self, all_cols: list[str] | None = None) -> np.ndarray:
        imp = np.sum([b.feature_importance(importance_type="gain")
                      for b in self.boosters + self.short], axis=0)
        if self.used is None or all_cols is None:
            return imp
        full = np.zeros(len(all_cols))
        for c, v in zip(self.used, imp):
            full[all_cols.index(c)] = v
        return full

    def save(self, path: Path) -> None:
        import json

        path.mkdir(parents=True, exist_ok=True)
        for old in [*path.glob("model_*.txt"), *path.glob("short_*.txt")]:
            old.unlink()
        for i, b in enumerate(self.boosters):
            b.save_model(str(path / ("model.txt" if i == 0 else f"model_{i}.txt")))
        for i, b in enumerate(self.short):
            b.save_model(str(path / f"short_{i}.txt"))
        (path / "used_features.json").write_text(json.dumps(self.used))
        lin = path / "linear.json"
        if self.linear:
            lin.write_text(json.dumps(self.linear))
        elif lin.exists():
            lin.unlink()

    @classmethod
    def load(cls, path: Path) -> "Ensemble":
        import json

        import lightgbm as lgb

        files = [path / "model.txt", *sorted(path.glob("model_*.txt"))]
        used_file = path / "used_features.json"
        used = json.loads(used_file.read_text()) if used_file.exists() else None
        lin = path / "linear.json"
        linear = json.loads(lin.read_text()) if lin.exists() else None
        short = [lgb.Booster(model_file=str(f)) for f in sorted(path.glob("short_*.txt"))]
        return cls([lgb.Booster(model_file=str(f)) for f in files], used=used, linear=linear,
                   short=short)

    @property
    def booster_(self):   # backwards compatibility
        return self.boosters[0]


def ridge_fit(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict:
    """Weighted ridge regression on standardised features (missing values -> the mean)."""
    mean = np.nanmean(X, axis=0)
    std = np.nanstd(X, axis=0)
    std[~(std > 0)] = 1.0
    mean = np.nan_to_num(mean)
    Z = np.nan_to_num((X - mean) / std)
    sw = np.sqrt(w)[:, None]
    A = (Z * sw).T @ (Z * sw) + RIDGE_ALPHA * len(Z) * np.eye(Z.shape[1])
    ym = float(np.average(y, weights=w))
    coef = np.linalg.solve(A, (Z * sw).T @ ((y - ym) * sw[:, 0]))
    return {"mean": mean.tolist(), "std": std.tolist(), "coef": coef.tolist(), "intercept": ym}


def ridge_predict(lin: dict, X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    Z = np.nan_to_num((X - np.array(lin["mean"])) / np.array(lin["std"]))
    return Z @ np.array(lin["coef"]) + lin["intercept"]


def mix(gbm: np.ndarray, lin: np.ndarray, info: dict) -> np.ndarray:
    """(1 - blend) x LightGBM + blend x ridge, each on its training scale (z-scores)."""
    zg = (gbm - info["gbm_mean"]) / info["gbm_std"]
    zl = (lin - info["lin_mean"]) / info["lin_std"]
    return (1 - info["blend"]) * zg + info["blend"] * zl


def _dataset(lgb, X, y, w, dates, rank: bool, reference=None):
    """Regression dataset, or a ranking dataset with one query group per date."""
    if not rank:
        return lgb.Dataset(X, y, weight=w, reference=reference, free_raw_data=False)
    # relevance = the stock's rank within its day (any label scale), in RANK_BINS levels
    pct = pd.Series(y).groupby(pd.Series(dates)).rank(pct=True).to_numpy()
    labels = np.minimum((pct * RANK_BINS).astype(int), RANK_BINS - 1)
    _, groups = np.unique(dates, return_counts=True)       # dates are sorted
    # Sample weights (recency / feedback) are not used with the ranking objective.
    return lgb.Dataset(X, labels, group=groups, reference=reference, free_raw_data=False)


def _ic_eval(dates: np.ndarray):
    """LightGBM eval: mean daily Spearman rank IC of the predictions (higher is better),
    the measure the books are judged on, instead of squared error or NDCG."""
    d = pd.Series(dates)

    def feval(preds, data):
        y = data.get_label()
        df = pd.DataFrame({"d": d.values, "p": preds, "y": y})
        r = df.groupby("d")[["p", "y"]].rank()
        ic = r.groupby(df["d"]).corr().xs("p", level=1)["y"].mean()
        return "rank_ic", float(ic if ic == ic else 0.0), True
    return feval


def _train_set(lgb, params, X, y, w, d, rank, early, gap_days, rounds, es_metric, side=1):
    """Rounds by early stopping on the newest HOLDOUT of dates, then a refit on everything.
    side=-1 trains the ranker of the worst stocks (reversed relevance)."""
    yy = y if side == 1 else -y
    dates = np.unique(d)
    if early and len(dates) >= 40:
        cut = dates[int(len(dates) * (1 - HOLDOUT))]
        fit_mask = d < cut - np.timedelta64(gap_days, "D")
        val_mask = d >= cut
        if fit_mask.sum() > 1000 and val_mask.sum() > 200:
            dfit = _dataset(lgb, X[fit_mask], yy[fit_mask], w[fit_mask], d[fit_mask], rank)
            dval = _dataset(lgb, X[val_mask], yy[val_mask], w[val_mask], d[val_mask], rank,
                            reference=dfit)
            p, extra = dict(params), {}
            if es_metric == "ic" and not rank:
                p["metric"] = "None"
                extra["feval"] = _ic_eval(d[val_mask])
            probe = lgb.train(p, dfit, num_boost_round=MAX_ROUNDS, valid_sets=[dval],
                              callbacks=[lgb.early_stopping(PATIENCE, verbose=False)], **extra)
            rounds = max(PATIENCE, int((probe.best_iteration or rounds) * 1.1))
    return _dataset(lgb, X, yy, w, d, rank), rounds


def fit(train: pd.DataFrame, cols: list[str], params: dict, weights: np.ndarray | None = None,
        gap_days: int = 0, default_rounds: int = 400) -> Ensemble:
    """Train with early stopping and a seed ensemble.

    rank_objective=True learns the order of stocks within each date directly (LambdaRank):
    one ranker for the best stocks and one for the worst (the sells come from the bottom,
    which a single top-of-list ranker barely learns); the score is their difference.
    es_metric="ic": early stopping on the daily rank IC instead of squared error.
    windows=[0, 750, 250]: members trained on all days / the last 750 / the last 250 days,
    averaged (no single window length is right in every period).
    select="perm": choose top_features by clustered permutation importance, not gain.
    """
    import lightgbm as lgb

    params = dict(params)
    params.pop("horizon", None)
    top_k = int(params.pop("top_features", 0) or 0)
    select = params.pop("select", "gain") or "gain"
    if top_k and top_k < len(cols):
        cols = (select_features_perm(train, cols, params, weights, top_k) if select == "perm"
                else select_features(train, cols, params, weights, top_k))
    rounds0 = int(params.pop("num_rounds", default_rounds))
    early = params.pop("early_stopping", True)
    seeds = int(params.pop("n_seeds", 1))
    rank = bool(params.pop("rank_objective", False))
    linear_blend = float(params.pop("linear_blend", 0) or 0)
    es_metric = params.pop("es_metric", "l2") or "l2"
    windows = list(params.pop("windows", None) or [0])
    params.setdefault("verbose", -1)
    params.setdefault("force_col_wise", True)
    if "min_data_in_leaf" in params:      # never more than 5% of the rows (small data, tests)
        params["min_data_in_leaf"] = int(min(params["min_data_in_leaf"],
                                             max(20, len(train) // 20)))
    if rank:
        params.update(objective="lambdarank", metric="ndcg", eval_at=[10],
                      label_gain=list(range(RANK_BINS)))
    order = np.argsort(train["date"].to_numpy(), kind="stable")
    train = train.iloc[order]
    X_all = train[cols].astype(np.float32).to_numpy()
    y_all = train["target"].to_numpy().astype(float)
    w_all = (np.ones(len(train)) if weights is None else np.asarray(weights)[order])
    d_all = train["date"].to_numpy()
    all_dates = np.unique(d_all)
    base_seed = params.pop("seed", 42)
    boosters, short, rounds = [], [], rounds0
    for win in windows:
        m = d_all >= all_dates[-int(win)] if win and int(win) < len(all_dates) else \
            np.ones(len(d_all), bool)
        X, y, w, d = X_all[m], y_all[m], w_all[m], d_all[m]
        for side, out in ((1, boosters), (-1, short)) if rank else ((1, boosters),):
            data, rounds = _train_set(lgb, params, X, y, w, d, rank, early, gap_days, rounds0,
                                      es_metric, side)
            out += [lgb.train({**params, "seed": base_seed + i}, data, num_boost_round=rounds)
                    for i in range(max(1, seeds))]
    linear = None
    if linear_blend > 0:
        X, y, w = X_all, y_all, w_all
        linear = ridge_fit(X, y, w)
        g = np.mean([b.predict(X) for b in boosters], axis=0)
        if short:
            g = g - np.mean([b.predict(X) for b in short], axis=0)
        r = ridge_predict(linear, X)
        linear.update(blend=linear_blend, gbm_mean=float(g.mean()), gbm_std=float(g.std() or 1),
                      lin_mean=float(r.mean()), lin_std=float(r.std() or 1))
    return Ensemble(boosters, rounds, cols, linear, short=short)


def select_features(train: pd.DataFrame, cols: list[str], params: dict,
                    weights: np.ndarray | None, k: int) -> list[str]:
    """Keep the k most useful features, judged by a quick model on the training data only."""
    import lightgbm as lgb

    p = {k_: v for k_, v in params.items() if k_ not in ENGINE_KEYS}
    p.update(verbose=-1, force_col_wise=True, learning_rate=0.1)
    data = lgb.Dataset(train[cols].astype(np.float32).to_numpy(), train["target"].to_numpy(),
                       weight=weights)
    gain = lgb.train(p, data, num_boost_round=100).feature_importance(importance_type="gain")
    keep = set(np.argsort(gain)[::-1][:k])
    return [c for i, c in enumerate(cols) if i in keep]


def select_features_perm(train: pd.DataFrame, cols: list[str], params: dict,
                         weights: np.ndarray | None, k: int, corr_limit: float = 0.8) -> list[str]:
    """Keep the k most useful features by CLUSTERED permutation importance on a time split:
    a quick model on the older 80% of dates, then on the newest 20% each cluster of strongly
    correlated features (|corr| > corr_limit) is shuffled together and the drop in daily rank
    IC measured. Gain importance credits a feature for fitting the training data, and
    shuffling one of two near-copies shows no loss; both mislead (Lopez de Prado 2018)."""
    import lightgbm as lgb

    dates = np.sort(train["date"].unique())
    if len(dates) < 50:
        return select_features(train, cols, params, weights, k)
    cut = dates[int(len(dates) * 0.8)]
    old, new = train[train["date"] < cut], train[train["date"] >= cut]
    p = {k_: v for k_, v in params.items() if k_ not in ENGINE_KEYS}
    p.update(verbose=-1, force_col_wise=True, learning_rate=0.1)
    w = None if weights is None else np.asarray(weights)[(train["date"] < cut).to_numpy()]
    model = lgb.train(p, lgb.Dataset(old[cols].astype(np.float32).to_numpy(),
                                     old["target"].to_numpy(), weight=w), num_boost_round=100)
    Xn = new[cols].astype(np.float32).to_numpy()
    dn = new["date"].to_numpy()

    def ic(X):
        df = pd.DataFrame({"d": dn, "p": model.predict(X), "y": new["target"].to_numpy()})
        r = df.groupby("d")[["p", "y"]].rank()
        return float(r.groupby(df["d"]).corr().xs("p", level=1)["y"].mean())

    base = ic(Xn)
    corr = new[cols].astype(np.float32).corr().abs().fillna(0).to_numpy()
    clusters, seen = [], set()
    for i in np.argsort(-np.nan_to_num(np.diag(corr))):
        if i in seen:
            continue
        members = [j for j in range(len(cols)) if j not in seen and corr[i, j] > corr_limit]
        members = members or [i]
        seen.update(members)
        clusters.append(members)
    rng = np.random.default_rng(0)
    drop = np.zeros(len(cols))
    for members in clusters:
        Xp = Xn.copy()
        idx = rng.permutation(len(Xp))
        Xp[:, members] = Xn[idx][:, members]
        loss = base - ic(Xp)
        drop[members] = loss          # a cluster's members share its importance
    keep = set(np.argsort(-drop)[:k])
    return [c for i, c in enumerate(cols) if i in keep]


def trained_time(meta: dict, from_github: bool) -> "datetime":
    """When a model was trained, in UTC. Timestamps are written without a time zone: GitHub's
    runners use UTC, the Mac its local time (IST), so the two can be compared fairly."""
    from datetime import datetime, timezone

    try:
        t = datetime.fromisoformat(meta.get("trained_at") or "")
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc) if from_github else t.astimezone()
    return t.astimezone(timezone.utc)


def model_inputs(feats: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """The model's input columns as float32. An input missing here (e.g. a data file the
    model was trained with is not on this machine yet) becomes blank (NaN, which the trees
    handle) with a warning, instead of stopping the predictions."""
    missing = [c for c in cols if c not in feats.columns]
    if missing:
        import logging

        logging.getLogger(__name__).warning("model inputs missing here, left blank: %s",
                                            ", ".join(missing[:8]))
    return feats.reindex(columns=cols).astype(np.float32)

