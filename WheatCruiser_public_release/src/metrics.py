from .data_io import np, pd
from .bootstrap import bootstrap
from pathlib import Path
import sys


def metrics(y, p):
    e = p - y
    return [
        1 - e @ e / np.sum((y - y.mean()) ** 2),
        np.sqrt(np.mean(e**2)),
        np.mean(abs(e)),
    ]


def evaluate(out):
    root = Path(__file__).resolve().parents[1]
    m = pd.read_csv(root / "data/sample_metadata.csv", float_precision="round_trip")
    d = pd.read_csv(out / "oof.csv", float_precision="round_trip").merge(
        m, on="sample_id", validate="many_to_one", how="left"
    )
    assert len(d) == 604 * 5 * 21 and not d.isna().any().any()
    a = d.merge(
        pd.read_csv(root / "data/cv_outer_folds.csv"),
        on=["cv", "repeat", "pair_id"],
        validate="many_to_one",
    )
    assert len(a) == len(d) and a.fold.eq(a.outer_fold).all()
    keys = ["cv", "algorithm", "input", "model"]
    names = ["R2", "RMSE", "MAE"]
    records = []
    for key, t in d.groupby(keys + ["repeat"]):
        assert (
            len(t) == 604 and t.sample_id.is_unique and np.isfinite(t.prediction).all()
        )
        records.append([*key, *metrics(t.DI.values, t.prediction.values)])
    scores = pd.DataFrame(records, columns=keys + ["repeat"] + names)
    assert len(scores) == 105 and scores.groupby(keys).size().eq(5).all()
    scores.to_csv(out / "repeats.csv", index=False)
    summary = scores.groupby(keys)[names].agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(out / "summary.csv")
    bootstrap(d, m, names, out)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    evaluate(Path(sys.argv[1]))
