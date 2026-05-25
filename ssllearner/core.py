import numpy as np

def augment(x, noise=0.1, seed=None):
    rng = np.random.default_rng(seed)
    return x + noise * rng.normal(size=x.shape)

def contrastive_loss(z1, z2, temperature=0.5) -> float:
    z1 = z1 / (np.linalg.norm(z1) + 1e-9)
    z2 = z2 / (np.linalg.norm(z2) + 1e-9)
    pos = np.exp(np.dot(z1, z2) / temperature)
    neg = np.sum(np.exp(z1 @ z2.T / temperature))
    return float(-np.log(pos / (neg + 1e-9)))

def train_ssl(n_samples=64, dim=6, steps=100, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(scale=0.1, size=(dim, dim))
    base = rng.normal(size=(n_samples, dim))
    losses = []
    for _ in range(steps):
        i = rng.integers(0, n_samples)
        x = base[i]
        a = augment(x, seed=int(rng.integers(1e6)))
        b = augment(x, seed=int(rng.integers(1e6)))
        z1 = W @ a
        z2 = W @ b
        loss = contrastive_loss(z1, z2)
        losses.append(loss)
        grad = 0.01 * np.outer(z1 - z2, a - b)
        W -= grad
    return {"final_loss": losses[-1], "weights": W}
