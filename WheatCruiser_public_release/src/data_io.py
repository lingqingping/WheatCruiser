import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/modeling.json").read_text())


def aligned(frame, ids, columns):
    x = frame.set_index("sample_id", verify_integrity=True)
    assert set(x.index) == set(ids) and ids.is_unique
    assert set(x.columns) == set(columns)
    assert np.isfinite(x.values).all()
    return x.loc[ids]


def load():
    m = pd.read_csv(ROOT / "data/sample_metadata.csv", float_precision="round_trip")
    assert len(m) == 604 and m.sample_id.is_unique and not m.isna().any().any()
    assert m.DI.between(0, 100).all() and m.group_id.nunique() == 146
    assert (
        m.pair_id.nunique() == 151
        and m.groupby("pair_id").group_id.nunique().eq(1).all()
    )
    assert (
        m.assessment_date.nunique() == 4
        and m.groupby("pair_id").assessment_date.nunique().eq(4).all()
    )
    sets = json.loads((ROOT / "configs/feature_sets.json").read_text())
    a, b, c = [set(sets[k]) for k in ["UAV-MS", "VNIR", "VNIR-SWIR"]]
    assert [len(a), len(b), len(c)] == [5, 260, 609] and b < c and not a & c
    mats = {}
    for name in ["S-only", "NPSD", "PreCorr"]:
        sources = {}
        for folder, group in [("UAV-MS", "UAV-MS"), ("WheatCruiser", "VNIR-SWIR")]:
            frame = pd.read_csv(
                ROOT / "data" / folder / (name + ".csv"), float_precision="round_trip"
            )
            sources[group] = aligned(frame, m.sample_id, sets[group])
        for key, cols in sets.items():
            assert len(cols) == len(set(cols))
            source = sources["UAV-MS" if key == "UAV-MS" else "VNIR-SWIR"]
            mats[name, key] = source[cols].to_numpy()
    return (
        m,
        mats,
        pd.read_csv(ROOT / "data/cv_outer_folds.csv"),
        pd.read_csv(ROOT / "data/cv_inner_folds.csv"),
    )
