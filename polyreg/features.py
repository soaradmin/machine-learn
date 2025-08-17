import numpy as np
import matplotlib.pyplot as plt

import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from multiple_base import run_gradient_descent

x = np.arange(0, 20 ,1)
y = x**2

X = np.c_[x, x**2, x**3]
print(f"x: {x}, shape: {x.shape}, size: {x.size}")

model_w, model_b, J_history = run_gradient_descent(X, y, alpha=1e-7, num_iters=10000)
print(f"model_w: {model_w}, model_b: {model_b}, J_history length: {len(J_history)}")

plt.scatter(x, y, marker='x', c='r', label="Actual Value")
plt.title("x, x^2, x^3 features")

plt.plot(x, X@model_w + model_b, label="Predicted Value")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()


