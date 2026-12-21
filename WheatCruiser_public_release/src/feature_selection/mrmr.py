from ..data_io import np, CONFIG

KS = CONFIG["subset_sizes"]


def disc(x):
    mu = x.mean(0)
    sd = x.std(0)
    return (x > mu - sd).astype(np.int8) + (x > mu + sd).astype(np.int8)


def mi_all(a, b):
    # empirical mutual information, natural logarithm, three discrete states.
    joint = np.stack(
        [
            np.mean((a == i) & (b[:, None] == j), axis=0)
            for i in range(3)
            for j in range(3)
        ]
    ).reshape(3, 3, a.shape[1])
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    den = pa * pb
    mask = joint > 0
    z = np.zeros_like(joint)
    z[mask] = joint[mask] * np.log(joint[mask] / den[mask])
    return z.sum(axis=(0, 1))


def mrmr(x, y, k=30):
    a = disc(x)
    b = disc(y)
    rel = mi_all(a, b)
    redund = np.zeros(x.shape[1])
    chosen = []
    used = np.zeros(x.shape[1], bool)
    for step in range(k):
        score = rel if step == 0 else rel - redund / step
        score = score.copy()
        score[used] = -np.inf
        j = int(np.argmax(score))
        chosen.append(j)
        used[j] = True
        redund += mi_all(a, a[:, j])
    return np.array(chosen)
