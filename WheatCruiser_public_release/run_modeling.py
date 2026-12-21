from src.data_io import pd, load
from src.cross_validation import fold
from joblib import Parallel, delayed
from pathlib import Path
import argparse

if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    data = load()
    jobs = Parallel(n_jobs=args.workers, verbose=10)(
        delayed(fold)(data, c, r, f)
        for c in ["Genotype-blocked", "Plot-pair"]
        for r in range(1, 6)
        for f in range(1, 11)
    )
    output = pd.concat(jobs, ignore_index=True)
    output.to_csv(args.out / "oof.csv", index=False)
    from src.metrics import evaluate

    evaluate(args.out)
