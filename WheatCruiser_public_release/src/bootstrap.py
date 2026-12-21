from .data_io import np, pd, CONFIG


def weighted(y, err, w):
    n = w.sum(1)
    ss = w @ (y * y) - (w @ y) ** 2 / n
    assert (ss > 0).all()
    se = w @ (err**2).T
    return np.stack(
        [1 - se / ss[:, None], np.sqrt(se / n[:, None]), (w @ abs(err).T) / n[:, None]],
        axis=-1,
    )


def bootstrap(d, m, names, out):
    base = d[
        (d.cv == "Genotype-blocked")
        & (d.algorithm == "Ridge")
        & (d.model == "VNIR-SWIR")
    ]
    inputs = ["NPSD", "S-only", "PreCorr"]
    y = m.DI.values
    err = (
        np.vstack(
            [
                base[base.input == k]
                .pivot(index="repeat", columns="sample_id", values="prediction")[
                    m.sample_id
                ]
                .values
                for k in inputs
            ]
        )
        - y
    )
    ci = []
    for unit in ["group_id", "pair_id"]:
        codes, labels = pd.factorize(m[unit], sort=True)
        n = len(labels)
        w = np.random.default_rng(CONFIG["bootstrap_seed"]).multinomial(
            n, np.full(n, 1 / n), size=CONFIG["bootstrap_draws"]
        )
        vals = (
            weighted(y, err, w[:, codes].astype(float))
            .reshape(CONFIG["bootstrap_draws"], 3, 5, 3)
            .mean(2)
        )
        for label, v in zip(
            inputs + ["NPSD minus S-only"],
            [*vals.transpose(1, 0, 2), vals[:, 0] - vals[:, 1]],
        ):
            for metric, bounds in zip(names, np.quantile(v, [0.025, 0.975], axis=0).T):
                ci.append([unit, label, metric, *bounds])
    pd.DataFrame(ci, columns=["unit", "input", "metric", "lower", "upper"]).to_csv(
        out / "bootstrap.csv", index=False
    )
