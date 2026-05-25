import numpy as np
from ssllearner.core import augment, contrastive_loss, train_ssl

def test_augment_shape():
    x = np.ones(5)
    assert augment(x, seed=1).shape == x.shape

def test_loss_finite():
    assert contrastive_loss(np.ones(4), np.ones(4) * 2) < 10

def test_train_returns():
    r = train_ssl(steps=30, seed=2)
    assert "final_loss" in r

def test_weights_square():
    assert train_ssl(dim=4, steps=10)["weights"].shape == (4, 4)

def test_loss_positive():
    assert contrastive_loss(np.array([1,0]), np.array([0,1])) > 0
