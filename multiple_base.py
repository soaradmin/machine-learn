import numpy as np
import copy, math
import matplotlib.pyplot as plt

b_init = 785.1811367994083
w_init = np.array([ 0.39133535, 18.75376741, -53.36032453, -26.42131618])

def compute_cost(X, y, w, b):
	m = X.shape[0]
	cost = 0.0
	for i in range (m):
		y_pred = np.dot(X[i], w) + b
		print(f"predicted value: {y_pred}, actual value: {y[i]}")
		cost += (y_pred - y[i]) ** 2
	cost = cost / (2 * m)
	return cost

def gradient_descent(X, y, w_in, b_in, learning_rate, num_iterations):
	J_history = []
	w = copy.deepcopy(w_in)
	b = b_in
	for i in range(num_iterations):
		gradient_w, gradient_b = compute_gradient(X, y, w, b)
		w -= learning_rate * gradient_w
		b -= learning_rate * gradient_b
		cost = compute_cost(X, y, w, b)
		J_history.append(cost)
		if i % math.ceil(num_iterations / 10) == 0:
			print(f"Iteration {i}, cost: {cost}, w: {w}, b: {b}")
	return w, b, J_history

def compute_gradient(X, y, w, b):
	m, n = X.shape
	gradient_w = np.zeros(n)
	gradient_b = 0.0
	for i in range(m):
		y_pred = np.dot(X[i], w) + b
		err = y_pred - y[i]
		for j in range(n):
			gradient_w[j] += err * X[i][j]
		gradient_b += err

	return gradient_w / m, gradient_b / m

def run_gradient_descent(X, y, alpha=0.01, num_iters=1000):
	m, n = X.shape
	w_init = np.zeros(n)
	b_init = 0.0
	w, b, J_history = gradient_descent(X, y, w_init, b_init, alpha, num_iters)
	return w, b, J_history

def plot_cost(J_history):
    # plot cost versus iteration  
    fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12, 4))
    ax1.plot(J_history)
    ax2.plot(100 + np.arange(len(J_history[100:])), J_history[100:])
    ax1.set_title("Cost vs. iteration");  ax2.set_title("Cost vs. iteration (tail)")
    ax1.set_ylabel('Cost')             ;  ax2.set_ylabel('Cost') 
    ax1.set_xlabel('iteration step')   ;  ax2.set_xlabel('iteration step') 
    plt.show()
	

def plot_cost_i_w(X_train, y_train, J_history): 
    fig, ax = plt.subplots(1, 2, constrained_layout=True, figsize=(12, 4))
    ax[0].plot(J_history)
    ax[0].set_title("Cost vs. iteration")
    ax[0].set_ylabel('Cost')             
    ax[0].set_xlabel('iteration step')   

    ax[1].scatter(X_train[:,0],y_train)
    ax[1].set_xlabel("Size (sqft)")
    ax[1].set_ylabel("Price (1000's)")
    plt.show()