import numpy as np  
import os

def load_house_data():
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'houses.txt')
    data = np.loadtxt(data_path, delimiter=',')
    X = data[:,:4]
    y = data[:,4]
    return X, y


if __name__ == "__main__":
    X_train, y_train = load_house_data()
    print(f"X_train: \n{X_train}, shape: {X_train.shape}, size: {X_train.size}")
    print(f"y_train: \n{y_train}, shape: {y_train.shape}, size: {y_train.size}")
    print(f"Peak to Peak range by column in X:{np.ptp(X_train, axis=0)}")
    print(f"Peak to Peak range by column in y:{np.ptp(y_train, axis=0)}")