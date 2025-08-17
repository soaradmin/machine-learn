import numpy as np
import matplotlib.pyplot as plt

from plot.plot_common import sigmoid

np.set_printoptions(precision=2)

input_array = np.array([1,2,3])
exp_array = np.exp(input_array)
print(f"input_array: {input_array}")
print(f"output_array: {exp_array}")


z_tmp = np.arange(-10, 10)
y = sigmoid(z_tmp)
print(f"Input (z) Output (sigmoid(z))")
print(np.c_[z_tmp, y])


x_train = np.array([0., 1, 2, 3, 4, 5])
y_train = np.array([0,  0, 0, 1, 1, 1])

w_in = np.zeros((1))
b_in = 0.0

plt.close('all') 
addpt = plt_one_addpt_onclick( x_train,y_train, w_in, b_in, logistic=True)