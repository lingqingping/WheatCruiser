from ..data_io import np, CONFIG

ALPHAS = np.logspace(*CONFIG["ridge_logspace"])


def scale(x):
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-14] = 1
    return mu, sd, (x - mu) / sd


def ridge_path(x, y, t):
    mu, sd, z = scale(x)
    u, s, v = np.linalg.svd(z, full_matrices=False)
    return (((t - mu) / sd) @ v.T) @ (
        (s[:, None] / (s[:, None] ** 2 + ALPHAS[None, :]))
        * (u.T @ (y - y.mean()))[:, None]
    ) + y.mean()
