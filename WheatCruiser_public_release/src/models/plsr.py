from ..data_io import np, CONFIG
from .ridge import scale
from sklearn.cross_decomposition import PLSRegression

PCS = CONFIG["pls_components"]


def pls(x, y, t, pcs):
    mu, sd, z = scale(x)
    model = PLSRegression(n_components=max(pcs), scale=False, max_iter=1000, tol=1e-8)
    model.fit(z, (y - y.mean()) / y.std())
    scores = ((t - mu) / sd - z.mean(0)) @ model.x_rotations_
    return (
        np.cumsum(scores * model.y_loadings_.ravel(), axis=1)[:, np.array(pcs) - 1]
        * y.std()
        + y.mean()
    )
