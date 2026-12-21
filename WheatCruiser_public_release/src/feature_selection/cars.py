from ..data_io import np, CONFIG

CARS_ITER = CONFIG["cars_iterations"]
PLS_COMPONENTS = CONFIG["cars_pls_components"]


def pls_coef(x, y, ncomp=5):
    # Mean-centered PLS1 / NIPALS deflation; no variable autoscaling in CARS.
    e = x - x.mean(0)
    f = y - y.mean()
    ws = []
    ps = []
    qs = []
    for k in range(min(ncomp, x.shape[1], x.shape[0] - 1)):
        w = e.T @ f
        norm = np.linalg.norm(w)
        if norm < 1e-12:
            break
        w = w / norm
        t = e @ w
        tt = float(t @ t)
        if tt < 1e-16:
            break
        p = e.T @ t / tt
        q = float(f @ t / tt)
        e = e - np.outer(t, p)
        f = f - t * q
        ws.append(w)
        ps.append(p)
        qs.append(q)
    if not ws:
        return np.zeros(x.shape[1])
    W = np.array(ws).T
    P = np.array(ps).T
    return W @ np.linalg.pinv(P.T @ W) @ np.array(qs)


def cars(x, y, groups, seed):
    rng = np.random.default_rng(seed)
    p = x.shape[1]
    active = np.arange(p)
    unique = np.unique(groups)
    ns = max(2, int(np.floor(0.8 * len(unique))))
    path = []
    for t in range(CARS_ITER):
        sample_groups = rng.choice(unique, ns, replace=False)
        rows = np.isin(groups, sample_groups)
        coef = abs(pls_coef(x[rows][:, active], y[rows], PLS_COMPONENTS))
        nominal = max(2, int(np.rint(p * np.exp(-np.log(p / 2) * t / (CARS_ITER - 1)))))
        keep = np.argsort(-coef, kind="stable")[: min(nominal, len(active))]
        weights = coef[keep]
        if weights.sum() < 1e-20:
            weights = np.ones(len(keep))
        # Original ARS: draw p weighted variables with replacement; duplicates collapse.
        draw = rng.choice(len(keep), size=p, replace=True, p=weights / weights.sum())
        active = np.sort(active[keep[np.unique(draw)]])
        path.append(active.copy())
    return path
