#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import warnings
import numpy as np
from scipy.stats import rankdata
from sklearn.feature_selection import (chi2, f_regression,
                                       mutual_info_classif,
                                       mutual_info_regression)
from sklearn.metrics import mutual_info_score, r2_score
from sklearn.preprocessing import MinMaxScaler
from ReliefF import ReliefF


OPTIONS = {
    "topk": 10,                     # features kept by each filter for seeding
    "mutation_param": 6,            # % of bits mutated
    "shared_mutation_indices": False,
    "elitist_survival": True,
}


# =============================================================================
# Filter methods (every score: higher = better feature)
# =============================================================================
def _norm(v):
    v = np.nan_to_num(np.asarray(v, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    span = v.max() - v.min()
    return np.zeros_like(v) if span == 0 else (v - v.min()) / span


def _combine(relevance, redundancy_matrix, w_class=0.7, w_feat=0.3):
    """Original MI/SCC/PCC scheme: 0.7 * relevance + 0.3 * (-redundancy)."""
    red = -np.abs(redundancy_matrix).sum(axis=1)
    return w_class * _norm(relevance) + w_feat * _norm(red)


def _corr_with(X, y):
    Xc = X - X.mean(axis=0)
    yc = y - y.mean()
    num = Xc.T @ yc
    den = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def _corr_matrix(X):
    if X.shape[1] < 2:
        return np.ones((1, 1))
    return np.nan_to_num(np.atleast_2d(np.corrcoef(X, rowvar=False)))


def _bin(X, bins=10):
    """Quantile-bin each column to integer codes in [0, bins)."""
    codes = np.zeros(X.shape, dtype=np.int64)
    qs = np.linspace(0, 1, bins + 1)[1:-1]
    for j in range(X.shape[1]):
        edges = np.unique(np.quantile(X[:, j], qs))
        codes[:, j] = np.searchsorted(edges, X[:, j], side="right")
    return codes


def _mi_matrix(codes, bins=10):
    """Pairwise mutual information (bits) between binned features."""
    N, n = codes.shape
    O = np.zeros((N, n * bins), dtype=np.float32)
    O[np.arange(N)[:, None], codes + bins * np.arange(n)[None, :]] = 1.0
    marg = O.mean(axis=0).reshape(n, bins)
    M = np.zeros((n, n))
    for i in range(n):
        J = (O[:, i * bins:(i + 1) * bins].T @ O) / N      # (bins, n*bins)
        J = J.reshape(bins, n, bins)                        # [a, j, b]
        denom = marg[i][:, None, None] * marg[None, :, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(J > 0, J * np.log2(J / denom), 0.0)
        M[i] = t.sum(axis=(0, 2))
    return M


def _fisher(X, yc):
    mu = X.mean(axis=0)
    num = np.zeros(X.shape[1])
    den = np.zeros(X.shape[1])
    for c in np.unique(yc):
        Xc = X[yc == c]
        num += len(Xc) * (Xc.mean(axis=0) - mu) ** 2
        den += len(Xc) * Xc.var(axis=0)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def _luukka_entropy_score(X01, yc, p=1, delta=1e-10):
    """Similarity classifier + De Luca fuzzy entropy; low entropy = good."""
    n = X01.shape[1]
    classes = np.unique(yc)
    ideal = np.stack([X01[yc == c].mean(axis=0) for c in classes])      # (l, n)
    sim = (1 - np.abs(ideal[None, :, :] ** p - X01[:, None, :]) ** p) ** (1 / p)
    sim = np.clip(sim.reshape(-1, n).T, delta, 1 - delta)               # (n, N*l)
    H = (-sim * np.log(sim) - (1 - sim) * np.log(1 - sim)).sum(axis=1)
    return -H


def _filter_scores(X, y, regression, seed):
    """Returns a list of (name, scores). Failing filters are skipped."""
    N, n = X.shape
    X01 = MinMaxScaler().fit_transform(X)
    out = []

    if regression:
        y = y.astype(float)
        y_bin = _bin(y.reshape(-1, 1))[:, 0]
        y_num = y
    else:
        y_cls = np.unique(y, return_inverse=True)[1]
        y_bin = y_cls
        y_num = y_cls.astype(float)

    def add(name, fn):
        try:
            s = np.nan_to_num(np.asarray(fn(), dtype=float), nan=0.0,
                              posinf=0.0, neginf=0.0)
            if s.shape == (n,):
                out.append((name, s))
        except Exception as e:
            warnings.warn(f"HFMOEA filter '{name}' skipped: {e!r}")

    codes = _bin(X)
    add("MI", lambda: _combine(
        [mutual_info_score(codes[:, j], y_bin) for j in range(n)],
        _mi_matrix(codes)))
    Xr = rankdata(X, axis=0)
    add("SCC", lambda: _combine(np.abs(_corr_with(Xr, rankdata(y_num))),
                                _corr_matrix(Xr)))
    add("PCC", lambda: _combine(np.abs(_corr_with(X, y_num)), _corr_matrix(X)))
    add("MAD", lambda: np.abs(X - X.mean(axis=0)).mean(axis=0))
    # arithmetic/geometric mean on [0,1]-scaled data; log form avoids the
    # overflow of np.prod over thousands of rows in the original
    add("Dispersion", lambda: (X01.mean(axis=0) + 1e-6) /
        np.exp(np.log(X01 + 1e-6).mean(axis=0)))

    if regression:
        add("InfoGain", lambda: mutual_info_regression(X, y, random_state=seed))
        add("F-test", lambda: f_regression(X, y)[0])
    else:
        add("InfoGain", lambda: mutual_info_classif(X, y_cls, random_state=seed))
        add("ChiSq", lambda: chi2(X01, y_cls)[0])      # min-max, not clip(min=0)
        add("Fisher", lambda: _fisher(X, y_cls))       # per-feature global mean
        add("FuzzyEntropy", lambda: _luukka_entropy_score(X01, y_cls))
        if ReliefF is not None:
            def relief():
                r = ReliefF(n_neighbors=5, n_features_to_keep=n)
                r.fit_transform(X, y_cls)
                return r.feature_scores
            add("Relief", relief)
    return out


# =============================================================================
# NSGA-II machinery (minimisation, vectorised)
# =============================================================================
def _nd_sort(F):
    dom = (F[:, None, :] <= F[None, :, :]).all(2) & (F[:, None, :] < F[None, :, :]).any(2)
    cnt = dom.sum(axis=0)                        # how many dominate j
    remaining = np.ones(len(F), dtype=bool)
    fronts = []
    current = np.where(cnt == 0)[0]
    while current.size:
        fronts.append(current)
        remaining[current] = False
        cnt = cnt - dom[current].sum(axis=0)
        current = np.where((cnt == 0) & remaining)[0]
    return fronts


def _crowding(F):
    m = len(F)
    d = np.zeros(m)
    if m <= 2:
        d[:] = np.inf
        return d
    for k in range(F.shape[1]):
        o = np.argsort(F[:, k], kind="stable")
        span = F[o[-1], k] - F[o[0], k]
        d[o[0]] = d[o[-1]] = np.inf
        if span > 0:
            d[o[1:-1]] += (F[o[2:], k] - F[o[:-2], k]) / span
    return d


def _survivors(F, N):
    chosen = []
    for front in _nd_sort(F):
        order = np.argsort(-_crowding(F[front]), kind="stable")
        chosen.extend(front[order][:N - len(chosen)])
        if len(chosen) >= N:
            break
    return np.array(chosen, dtype=int)


def _repair(pop, rng):
    for i in np.where(pop.sum(axis=1) == 0)[0]:
        pop[i, rng.integers(pop.shape[1])] = 1


def _evaluate(pop, data, evaluator):
    F = np.empty((len(pop), 2))
    for i, c in enumerate(pop):
        F[i] = [-evaluator.score(data, c.astype(bool)), c.sum()]
    return F


# =============================================================================
# Main entry point
# =============================================================================
def run_hfmoea(data, model_evaluator, params, seed):
    from individual import Individual   
    from population import Population
    opt = OPTIONS
    rng = np.random.default_rng(seed)
    N = int(params["population_size"])
    T = int(params["generations"])
    n = data.n

    X = np.asarray(data.X_train, dtype=float)
    y = np.asarray(data.y_train).ravel()
    regression = model_evaluator.scoring_func is r2_score

    # ---- initial population: filter-based seeds + random ------------------
    seeds_ = _filter_scores(X, y, regression, int(seed) % (2 ** 31))
    k = min(opt["topk"], n)
    pop = np.zeros((N, n), dtype=np.int8)
    n_seed = min(len(seeds_), N)
    for i in range(n_seed):
        pop[i, np.argsort(-seeds_[i][1], kind="stable")[:k]] = 1
    pop[n_seed:] = rng.integers(0, 2, size=(N - n_seed, n))
    _repair(pop, rng)
    F = _evaluate(pop, data, model_evaluator)

    cut = n // 2
    num_mut = int(N * n * opt["mutation_param"] / 100)

    # ---- evolution -----------------------------------------------------
    for _ in range(T):
        nxt = np.roll(pop, -1, axis=0)                 # parent k with k+1
        off = np.concatenate([pop[:, :cut], nxt[:, cut:]], axis=1)

        if opt["shared_mutation_indices"]:
            cols = np.unique(rng.integers(0, n, size=num_mut))
            off[:, cols] ^= 1
        else:
            flips = rng.random(off.shape) < opt["mutation_param"] / 100
            off = off ^ flips.astype(np.int8)
        _repair(off, rng)
        F_off = _evaluate(off, data, model_evaluator)

        if opt["elitist_survival"]:
            allpop = np.vstack([pop, off])
            allF = np.vstack([F, F_off])
            idx = _survivors(allF, N)
            pop, F = allpop[idx], allF[idx]
        else:
            idx = _survivors(F_off, N)
            pop, F = off[idx], F_off[idx]

    # ---- final non-dominated set (unique objective vectors) ----------------
    best = _nd_sort(F)[0]
    _, uniq = np.unique(F[best], axis=0, return_index=True)
    best = best[uniq]

    inds = []
    for i in best:
        ind = Individual(pop[i].copy())
        ind.fitness = [float(F[i, 0]), float(F[i, 1])]
        inds.append(ind)

    nd = Population()
    nd.population = inds
    nd.fitness
    return nd
