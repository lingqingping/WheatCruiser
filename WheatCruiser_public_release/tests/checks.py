from src.data_io import ROOT, aligned, load, np, pd
from src.cross_validation import split
from src.models.plsr import pls, PCS, PLSRegression
from src.models.ridge import ALPHAS, ridge_path, scale
from src.metrics import metrics
from src.bootstrap import weighted
from sklearn.linear_model import Ridge
import hashlib

for line in (ROOT / "MANIFEST.sha256").read_text().splitlines():
    digest, name = line.split("  ", 1)
    if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
        raise ValueError(name)
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
m, x, o, i = load()
for cv in o.cv.unique():
    for r in range(1, 6):
        for f in range(1, 11):
            split(m, o, i, cv, r, f)
import json

sets = json.loads((ROOT / "configs/feature_sets.json").read_text())
for sensor, key in [("UAV-MS", "UAV-MS"), ("WheatCruiser", "VNIR-SWIR")]:
    frame = pd.read_csv(
        ROOT / "data" / sensor / "NPSD.csv", float_precision="round_trip"
    )
    cols = sets[key]
    assert np.array_equal(
        aligned(frame.iloc[::-1], m.sample_id, cols)[cols].values, x["NPSD", key]
    )
    for bad in [
        pd.concat([frame, frame.iloc[:1]]),
        frame.rename(columns={cols[0]: "DI"}),
        frame.rename(columns={cols[0]: "group_id"}),
    ]:
        try:
            aligned(bad, m.sample_id, cols)
        except (ValueError, AssertionError):
            continue
        raise ValueError("Bad input accepted")
for name in ["S-only", "NPSD", "PreCorr"]:
    ix = [sets["VNIR-SWIR"].index(c) for c in sets["VNIR"]]
    assert np.array_equal(x[name, "VNIR"], x[name, "VNIR-SWIR"][:, ix])
y = np.array([0.0, 1.0, 2.0])
assert np.allclose(metrics(y, y + 1), [-0.5, 1, 1])
w = np.array([[2, 0, 1]])
assert np.allclose(
    weighted(y, y[None, :], w)[0, 0], metrics(y[[0, 0, 2]], 2 * y[[0, 0, 2]])
)
a = np.arange(10.0)[:, None]
t = np.array([[-10.0], [110.0]])
pred = ridge_path(a, a[:, 0], t)[:, 0]
assert pred[0] < 0 and pred[1] > 100
mu, sd, z = scale(a)
assert np.allclose(pred, Ridge(alpha=ALPHAS[0]).fit(z, a[:, 0]).predict((t - mu) / sd))
b = x["NPSD", "VNIR-SWIR"]
tr, k = split(m, o, i, "Genotype-blocked", 1, 1)
xx = b[tr][k != 1]
yy = m.DI.values[tr][k != 1]
test = b[tr][k == 1]
path = pls(xx, yy, test, PCS)
mu, sd, z = scale(xx)
for j, h in enumerate(PCS):
    ref = (
        PLSRegression(n_components=h, scale=False).fit(z, yy).predict((test - mu) / sd)
    )
    assert np.allclose(path[:, j], ref.ravel(), atol=1e-7)
print("Checks passed")
