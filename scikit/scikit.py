import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler

from dataset import load_house_data

np.set_printoptions(precision=2)

X_train, y_train = load_house_data()
X_features = ["size", "bedrooms", "floors", "age"]

scaler = StandardScaler()
X_norm = scaler.fit_transform(X_train)
print(f"X_train: \n{X_train}, shape: {X_train.shape}, size: {X_train.size}")
print(f"X_norm: \n{X_norm}, shape: {X_norm.shape}, size: {X_norm.size}")
print(f"Peak to Peak range by column in Raw X:{np.ptp(X_train, axis=0)}")
print(f"Peak to Peak range by column in Normalized X:{np.ptp(X_norm, axis=0)}")



sgdr = SGDRegressor(max_iter=100000)
sgdr.fit(X_norm, y_train)
print(sgdr)
print(f"number of iterations: {sgdr.n_iter_}, number of weight updates: {sgdr.t_}")

w_norm = sgdr.coef_
b_norm = sgdr.intercept_
print(f"model parameters: w: {w_norm}, b: {b_norm}")


y_pred_sgd = sgdr.predict(X_norm)
y_pred = np.dot(X_norm, w_norm) + b_norm
print(f"y_pred_sgd: {y_pred_sgd}, shape: {y_pred_sgd.shape}, size: {y_pred_sgd.size}")
print(f"y_pred: {y_pred}, shape: {y_pred.shape}, size: {y_pred.size}")
print(f"prediction using np.dot() and sgdr.predict() are equal: {(y_pred  == y_pred_sgd).all()}")

print(f"Prediction on training set:\n{y_pred[:4]}")
print(f"Target values:\n{y_train[:4]}")


# plot predictions and targets vs original features    
fig,ax=plt.subplots(1,4,figsize=(12,3),sharey=True)
for i in range(len(ax)):
    ax[i].scatter(X_train[:,i],y_train, label = 'target')
    ax[i].set_xlabel(X_features[i])
    ax[i].scatter(X_train[:,i],y_pred,color="orange", label = 'predict')
ax[0].set_ylabel("Price"); ax[0].legend();
fig.suptitle("target versus prediction using z-score normalized model")
plt.show()