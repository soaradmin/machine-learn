import numpy as np
import matplotlib.pyplot as plt

from multiple_base import run_gradient_descent

np.set_printoptions(precision=2)


x = np.arange(0, 20 ,1)
y = 1 + x**2
X = x.reshape(-1, 1)
print(f"x: {x}, shape: {x.shape}, size: {x.size}")
print(f"y: {y}, shape: {y.shape}, size: {y.size}")  
print(f"X: \n{X}, shape: {X.shape}, size: {X.size}")

model_w, model_b, J_history = run_gradient_descent(X, y, alpha=0.01, num_iters=1000)
print(f"model_w: {model_w}, model_b: {model_b}, J_history length: {len(J_history)}")

plt.scatter(x, y, marker='x', c='r', label="Actual Value"); plt.title("no feature engineering")
plt.plot(x,X@model_w + model_b, label="Predicted Value");  plt.xlabel("X"); plt.ylabel("y")
plt.legend()
plt.show()


X_train = x ** 2
X_train = X_train.reshape(-1, 1)
print(f"X_train: \n{X_train}, shape: {X_train.shape}, size: {X_train.size}")

model_w_train, model_b_train, J_history_train = run_gradient_descent(X_train, y, alpha=1e-5, num_iters=10000)
print(f"model_w_train: {model_w_train}, model_b_train: {model_b_train}, J_history_train length: {len(J_history_train)}")

plt.scatter(x, y, marker='x', c='r', label="Actual Value"); plt.title("no feature engineering")
plt.plot(x,X_train@model_w_train + model_b_train, label="Predicted Value");  plt.xlabel("X"); plt.ylabel("y")
plt.legend()
plt.show()