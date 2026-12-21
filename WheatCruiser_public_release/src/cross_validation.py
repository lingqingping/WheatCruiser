from .data_io import np, pd, CONFIG
from .models.ridge import ridge_path, ALPHAS
from .models.plsr import pls, PCS
from .feature_selection.mrmr import mrmr, KS
from .feature_selection.cars import cars


def split(m, outer, inner, cv, r, f):
    o = outer[(outer.cv == cv) & (outer.repeat == r)].set_index(
        "pair_id", verify_integrity=True
    )
    assert set(o.index) == set(m.pair_id) and set(o.outer_fold) == set(range(1, 11))
    tr = m.pair_id.map(o.outer_fold).values != f
    i = inner[
        (inner.cv == cv) & (inner.repeat == r) & (inner.outer_fold == f)
    ].set_index("pair_id", verify_integrity=True)
    assert set(i.index) == set(m.pair_id[tr]) and set(i.inner_fold) == set(range(1, 6))
    k = m.pair_id[tr].map(i.inner_fold).values
    unit = m.group_id if cv == "Genotype-blocked" else m.pair_id
    assert not set(unit[tr]) & set(unit[~tr])
    for j in range(1, 6):
        assert not set(unit[tr][k == j]) & set(unit[tr][k != j])
    return tr, k


def fold(bundle, cv, r, f):
    m, mats, o, i = bundle
    tr, k = split(m, o, i, cv, r, f)
    y = m.DI.values[tr]
    pairs = m.pair_id.values[tr]
    rows = []
    for (name, key), matrix in mats.items():
        if cv == "Plot-pair" and name != "NPSD":
            continue
        x, t = matrix[tr], matrix[~tr]
        select = name == "NPSD" and key != "UAV-MS"
        use_pls = name == "NPSD" and key == "VNIR-SWIR" and cv == "Genotype-blocked"
        seed = CONFIG["cars_seed_base"] + r * 100000 + f * 1000
        losses = {}
        for j in range(1, 6):
            v = k == j

            def score(label, p):
                losses[label] = (
                    losses.get(label, 0)
                    + np.sqrt(np.mean((p - y[v, None]) ** 2, axis=0)) / 5
                )

            score("Full", ridge_path(x[~v], y[~v], x[v]))
            if use_pls:
                score("PLSR", pls(x[~v], y[~v], x[v], PCS))
            if select:
                rank = mrmr(x[~v], y[~v])
                for n in KS:
                    cols = rank[:n]
                    score(("mRMR", n), ridge_path(x[~v][:, cols], y[~v], x[v][:, cols]))
                for step, cols in enumerate(cars(x[~v], y[~v], pairs[~v], seed + j)):
                    label = ("CARS", step)
                    if 5 <= len(cols) <= 30:
                        score(label, ridge_path(x[~v][:, cols], y[~v], x[v][:, cols]))
                    else:
                        losses[label] = np.full(len(ALPHAS), np.inf)
        choices = [("Full", np.arange(x.shape[1]))]
        if use_pls:
            choices.append(("PLSR", np.arange(x.shape[1])))
        if select:
            rank = mrmr(x, y)
            paths = cars(x, y, pairs, seed)
            n = min(KS, key=lambda n: losses["mRMR", n].min())
            step = min(
                (h for h, u in enumerate(paths) if 5 <= len(u) <= 30),
                key=lambda h: losses["CARS", h].min(),
            )
            choices.extend([(("mRMR", n), rank[:n]), (("CARS", step), paths[step])])
        for label, cols in choices:
            h = losses[label].argmin()
            assert np.isfinite(losses[label][h])
            alg = "PLSR" if label == "PLSR" else "Ridge"
            param = PCS[h] if alg == "PLSR" else ALPHAS[h]
            pred = (
                pls(x, y, t, [param])[:, 0]
                if alg == "PLSR"
                else ridge_path(x[:, cols], y, t[:, cols])[:, h]
            )
            assert np.isfinite(pred).all()
            model = key + ("-" + label[0] if isinstance(label, tuple) else "")
            rows.append(
                pd.DataFrame(
                    dict(
                        cv=cv,
                        repeat=r,
                        fold=f,
                        sample_id=m.sample_id[~tr],
                        algorithm=alg,
                        input=name,
                        model=model,
                        parameter=param,
                        count=len(cols),
                        prediction=pred,
                    )
                )
            )
    return pd.concat(rows)
