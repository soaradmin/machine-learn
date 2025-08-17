import numpy as np
import matplotlib.pyplot as plt

from multiple_base import run_gradient_descent
from scaling_base import zscore_normalize_features


x = np.arange(0, 20 ,1)
y = np.cos(x/2)

X = np.c_[x, x**2, x**3, x**4, x**5, x**6,  x**7, x**8, x**9, x**10,   x**11, x**12, x**13]
print(f"x: {x}, shape: {x.shape}, size: {x.size}")

X_train, mean, sigma = zscore_normalize_features(X)
print(f"X_train: \n{X_train}, shape: {X_train.shape}, size: {X_train.size}")

model_w, model_b, J_history = run_gradient_descent(X_train, y, alpha=1e-1, num_iters=10000)


plt.scatter(x, y, marker='x', c='r', label="Actual Value")
plt.title("Normalized x x**2, x**3 feature")
plt.plot(x,X_train@model_w + model_b, label="Predicted Value")
plt.xlabel("x") 
plt.ylabel("y")
plt.legend() 
plt.show()