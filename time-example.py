import numpy as np
import time


def my_dot(a, b):
    """
    Computes the dot product of two vectors a and b.
    Args:
        a: numpy array
        b: numpy array
    Returns:
        result: dot product of a and b
    """
    result = 0
    for i in range(a.shape[0]):
        result += a[i] * b[i]
    return result


np.random.seed(42)
a = np.random.rand(1000000)
b = np.random.rand(1000000)
start_time = time.time()
result = my_dot(a, b)
end_time = time.time()
print(f"Dot product using custom function: {result}, Time taken: {end_time - start_time:.3f} ms")

start_time = time.time()
result_np = np.dot(a, b)
end_time = time.time()
print(f"Dot product using numpy: {result_np}, Time taken: {end_time - start_time:.3f} ms")