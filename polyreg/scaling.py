import numpy as np
import matplotlib.pyplot as plt

from multiple_base import run_gradient_descent
from scaling_base import zscore_normalize_features

x = np.arange(0, 20 ,1)
y = x**2
X = np.c_[x, x**2, x**3]
print(f"x: {x}, shape: {x.shape}, size: {x.size}")
print(f"X: \n{X}, shape: {X.shape}, size: {X.size}")

print(f"Peak to Peak range by column in Raw: {np.ptp(X, axis=0)}")


X_train, mean, sigma  = zscore_normalize_features(X)
print(f"X_train: \n{X_train}, shape: {X_train.shape}, size: {X_train.size}")
print(f"Peak to Peak range by column in Normalized: {np.ptp(X_train, axis=0)}")


model_w, model_b, J_history = run_gradient_descent(X_train, y, alpha=1e-1, num_iters=10000)
print(f"model_w: {model_w}, model_b: {model_b}, J_history length: {len(J_history)}")

plt.scatter(x, y, marker='x', c='r', label="Actual Value")
plt.title("Normalized x x**2, x**3 feature")
plt.plot(x,X_train@model_w + model_b, label="Predicted Value")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()