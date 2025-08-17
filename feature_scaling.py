import numpy as np
import matplotlib.pyplot as plt

from multiple_base import compute_cost, compute_gradient, gradient_descent, b_init, plot_cost, plot_cost_i_w, w_init
from scaling_base import zscore_normalize_features

np.set_printoptions(precision=4, suppress=True)


X_train = np.array([[952,2,1,65], [1244,3,2,64], [1947,3,2,17]])
X_features = ['size(sqft)', 'bedrooms', 'floors', 'age(years)']
y_train = np.array([271.5, 232, 509.8])

print(f"X_train: \n{X_train}, shape: {X_train.shape}, size: {X_train.size}")
print(f"y_train: {y_train}, shape: {y_train.shape}, size: {y_train.size}")


initial_w = np.zeros_like(w_init)
initial_b = 0.0
learning_rate = 1.0e-7
num_iterations = 1000
final_w, final_b, J_history = gradient_descent(
	X=X_train, y=y_train,
	w_in=initial_w, b_in=initial_b,
	learning_rate=learning_rate, num_iterations=num_iterations
)


print(f"Final w: {final_w}, Final b: {final_b}")


mu = np.mean(X_train, axis=0)
sigma = np.std(X_train, axis=0)
print(f"mu: {mu}, sigma: {sigma}")
X_mean = X_train - mu
X_norm = X_mean / sigma
print(f"X_norm: \n{X_norm}")

X_norm, mu, sigma = zscore_normalize_features(X_train)
print(f"X_norm: \n{X_norm}, mu: {mu}, sigma: {sigma}")
print(f"Peak to peak range by column in Raw X: {np.ptp(X_train, axis=0)}")
print(f"Peak to peak range by column in Normalized X: {np.ptp(X_norm, axis=0)}")

learning_rate = 1.0e-1
w_norm, b_norm, J_history_norm = gradient_descent(
    X=X_norm, y=y_train,   
    w_in=initial_w, b_in=initial_b,
    learning_rate=learning_rate, num_iterations=num_iterations
)
print(f"Final w (normalized): {w_norm}, Final b (normalized): {b_norm}")


x_house = np.array([1200, 3, 1, 40])
x_house_norm = (x_house - mu) / sigma
y_house_pred = np.dot(x_house_norm, w_norm) + b_norm
print(f"Predicted price for house {x_house}: {y_house_pred}")




#predict target using normalized features
m = X_norm.shape[0]
yp = np.zeros(m)
for i in range(m):
    yp[i] = np.dot(X_norm[i], w_norm) + b_norm

    # plot predictions and targets versus original features    
fig,ax=plt.subplots(1,4,figsize=(12, 3),sharey=True)
for i in range(len(ax)):
    ax[i].scatter(X_train[:,i],y_train, label = 'target')
    ax[i].set_xlabel(X_features[i])
    ax[i].scatter(X_train[:,i],yp,color="red", label = 'predict')
ax[0].set_ylabel("Price"); ax[0].legend();
fig.suptitle("target versus prediction using z-score normalized model")
plt.show()




fig,ax=plt.subplots(1, 3, figsize=(12, 3))
ax[0].scatter(X_train[:,0], X_train[:,3])
ax[0].set_xlabel(X_features[0]); ax[0].set_ylabel(X_features[3]);
ax[0].set_title("unnormalized")
ax[0].axis('equal')

ax[1].scatter(X_mean[:,0], X_mean[:,3])
ax[1].set_xlabel(X_features[0]); ax[0].set_ylabel(X_features[3]);
ax[1].set_title(r"X - $\mu$")
ax[1].axis('equal')

ax[2].scatter(X_norm[:,0], X_norm[:,3])
ax[2].set_xlabel(X_features[0]); ax[0].set_ylabel(X_features[3]);
ax[2].set_title(r"Z-score normalized")
ax[2].axis('equal')
plt.tight_layout(rect=[0, 0.03, 1, 0.95])
fig.suptitle("distribution of features before, during, after normalization")
plt.show()










plot_cost_i_w(X_train=X_train, y_train=y_train, J_history=J_history)

plot_cost(J_history)


fig,ax=plt.subplots(1, 4, figsize=(12, 3), sharey=True)
for i in range(len(ax)):
    ax[i].scatter(X_train[:,i],y_train)
    ax[i].set_xlabel(X_features[i])
ax[0].set_ylabel("Price (1000's)")
plt.show()

