import numpy as np
import copy, math
import matplotlib.pyplot as plt

from multiple_base import compute_cost, compute_gradient, gradient_descent, b_init, w_init

X_train = np.array([[2104,5,1,45], [1416, 3,2, 40], [852,2,1,35]])
y_train = np.array([460, 232, 178])

print(f"X_train: \n{X_train}, shape: {X_train.shape}, size: {X_train.size}")
print(f"y_train: {y_train}, shape: {y_train.shape}, size: {y_train.size}")

print(f"w_init shape: {w_init.shape}, b_init type: {type(b_init)}")


cost = compute_cost(X_train, y_train, w_init, b_init)
print(f"cost: {cost}")

gradient_w, gradient_b = compute_gradient(X_train, y_train, w_init, b_init)
print(f"gradient_w: {gradient_w}, shape: {gradient_w.shape}")
print(f"gradient_b: {gradient_b}, type: {type(gradient_b)}")


initial_w = np.zeros_like(w_init)
initial_b = 0.0
learning_rate = 5.0e-7
num_iterations = 1000
final_w, final_b, J_history = gradient_descent(
	X=X_train, y=y_train,
	w_in=initial_w, b_in=initial_b,
	learning_rate=learning_rate, num_iterations=num_iterations
)
print(f"Final w: {final_w}, Final b: {final_b}")

for i in range(X_train.shape[0]):
	y_pred = np.dot(X_train[i], final_w) + final_b
	print(f"Predicted value for {X_train[i]}: {y_pred}, Actual value: {y_train[i]}")


# plot cost versus iteration  
fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12, 4))
ax1.plot(J_history)
ax2.plot(100 + np.arange(len(J_history[100:])), J_history[100:])
ax1.set_title("Cost vs. iteration");  ax2.set_title("Cost vs. iteration (tail)")
ax1.set_ylabel('Cost')             ;  ax2.set_ylabel('Cost') 
ax1.set_xlabel('iteration step')   ;  ax2.set_xlabel('iteration step') 
plt.show()