import numpy as np
import matplotlib.pyplot as plt

x = np.arange(0, 20 ,1)
y = x**2

X = np.c_[x, x**2, x**3]
X_features = ["x", "x^2", "x^3"]
print(f"x: {x}, shape: {x.shape}, size: {x.size}")


fig,ax=plt.subplots(1, 3, figsize=(12, 3), sharey=True)
for i in range(len(ax)):
    ax[i].scatter(X[:,i],y)
    ax[i].set_xlabel(X_features[i])
ax[0].set_ylabel("y")
plt.show()