import math, copy
import numpy as np
import matplotlib.pyplot as plt


x_train = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
y_train = np.array([300.0, 500.0, 700.0, 850.0, 1000.0])


def verify_result(x, y, w, b):
    calculated = w * x + b
    print(f"calculated: {calculated}, expected: {y}")


def compute_cost(x, y , w, b):
    m = x.shape[0]
    cost = 0
    for i in range(m):
        f_wb = w * x[i] + b
        cost = cost + (f_wb - y[i]) ** 2
    total_cost = 1 / (2 * m ) * cost

    return total_cost


def compute_gradient(x, y, w, b):
    """
    Computes the gradient of the cost function with respect to w and b.
    Args:
        x: numpy array of input features
        y: numpy array of target values
        w: weight parameter
        b: bias parameter
    Returns:
        dw: gradient with respect to w
        db: gradient with respect to b
    """
    m = x.shape[0]
    dw = 0
    db = 0
    for i in range(m):
        f_wb = w * x[i] + b
        dw = dw + (f_wb - y[i]) * x[i]
        db = db + (f_wb - y[i])
    dw = dw / m 
    db = db / m
    return dw, db


def gradient_descent(x, y, w_init, b_init, alpha, num_iters, cost_function, gradient_function):
    J_history = []
    p_history = []

    w = w_init
    b = b_init

    for i in range(num_iters):
        dw, db = gradient_function(x, y, w, b)
        w = w - alpha * dw
        b = b - alpha * db

        cost = cost_function(x, y, w, b)
        J_history.append(cost)
        p_history.append([w, b])

        if i % math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i}: Cost = {cost}, w = {w}, b = {b}")

    return w, b, J_history, p_history


w_init = 0.0
b_init = 0.0
alpha = 1.0e-2
w_final, b_final, J_history, p_history = gradient_descent(x=x_train, y=y_train, w_init=w_init, b_init=b_init, alpha=alpha, num_iters=10000, cost_function=compute_cost, gradient_function=compute_gradient)

print(f"Final parameters: w = {w_final}, b = {b_final}")


verify_result(x=x_train, y=y_train, w=w_final, b=b_final)





fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12,4))
ax1.plot(J_history[:100])
ax2.plot(1000 + np.arange(len(J_history[1000:])), J_history[1000:])
ax1.set_title("Cost vs. iteration(start)");  ax2.set_title("Cost vs. iteration (end)")
ax1.set_ylabel('Cost')            ;  ax2.set_ylabel('Cost') 
ax1.set_xlabel('iteration step')  ;  ax2.set_xlabel('iteration step') 
plt.show()


# 画 J(w, b) 的等高线图
w_range = np.linspace(w_final - 100, w_final + 100, 100)
b_range = np.linspace(b_final - 100, b_final + 100, 100)
W, B = np.meshgrid(w_range, b_range)
Z = np.zeros_like(W)

for i in range(W.shape[0]):
    for j in range(W.shape[1]):
        Z[i, j] = compute_cost(x_train, y_train, W[i, j], B[i, j])

plt.figure(figsize=(8,6))
cp = plt.contour(W, B, Z, levels=30)
plt.clabel(cp, inline=True, fontsize=8)
plt.xlabel('w')
plt.ylabel('b')
plt.title('Cost Function J(w, b) Contour')
plt.scatter(w_final, b_final, color='red', label='Final (w, b)')
plt.legend()
plt.show()