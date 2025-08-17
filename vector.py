import numpy as np

"""
Vector vector operations and examples
"""
X = np.array([[1], [2], [3], [4]])
print(f"X: {X}, X shape: {X.shape}")
print(f"X[1]: {X[1]}, X[1].shape: {X[1].shape}, X[1] type: {type(X[1])}")

w = np.array([2])
print(f"w: {w}, w shape: {w.shape}")

c = np.dot(X[1], w)
print(f"c: {c}, c shape: {c.shape}")


"""
Matrix Creation
"""
d = np.zeros((2, 3))
print(f"d: {d}, d shape: {d.shape}, d size: {d.size}, d dtype: {d.dtype}")

e = np.zeros((3, 2))
print(f"e: {e}, e shape: {e.shape}, e size: {e.size}, e dtype: {e.dtype}")

f = np.random.random_sample((2, 3))
print(f"f: {f}, f shape: {f.shape}, f size: {f.size}, f dtype: {f.dtype}")

"""
Indexing
"""
z = np.arange(6)
g = z.reshape(-1, 2)
print(f"g: {g}, g shape: {g.shape}, g size: {g.size}")

print(f"g[2].shape: {g[2].shape if hasattr(g[2], 'shape') else 'scalar'}, g[2:4].shape: {g[2:4].shape}, g[:3].shape: {g[:3].shape}, g[2:].shape: {g[2:].shape}, g[-3:].shape: {g[-3:].shape}, g[:-3].shape: {g[:-3].shape}")

h = z.reshape(3, 2)
print(f"h: {h}, h shape: {h.shape}, h size: {h.size}")

print(f"h[2].shape: {h[2].shape if hasattr(h[2], 'shape') else 'scalar'}, h[2:4].shape: {h[2:4].shape}, h[:3].shape: {h[:3].shape}, h[2:].shape: {h[2:].shape}, h[-3:].shape: {h[-3:].shape}, h[:-3].shape: {h[:-3].shape}")