import numpy as np


def zscore_normalize_features(X):
    """
    Z-score normalization of features in X.
    Args:
        X: numpy array of shape (m, n) where m is the number of samples and n is the number of features
    Returns:
        X_norm: normalized features
        mu: mean of each feature
        sigma: standard deviation of each feature
    """
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)
    X_norm = (X - mu) / sigma
    return X_norm, mu, sigma



