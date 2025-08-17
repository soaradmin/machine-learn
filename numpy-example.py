import numpy as np

a = np.zeros(4)
print(f"a: {a}, type: {type(a)}, dtype: {a.dtype}, a shape: {a.shape}, a size: {a.size}")


b = np.zeros((4,))
print(f"b: {b}, type: {type(b)}, dtype: {b.dtype}, b shape: {b.shape}, b size: {b.size}")

c = np.random.random_sample(4)
print(f"c: {c}, type: {type(c)}, dtype: {c.dtype}, c shape: {c.shape}, c size: {c.size}")

d = np.arange(4)
print(f"d: {d}, type: {type(d)}, dtype: {d.dtype}, d shape: {d.shape}, d size: {d.size}")

f = np.random.rand(4)
print(f"f: {f}, type: {type(f)}, dtype: {f.dtype}, f shape: {f.shape}, f size: {f.size}")


"""
Indexing
"""

g = np.arange(10)
print(g)

print(f"g[2:5]: {g[2:5]}, g[:5]: {g[:5]}, g[2:]: {g[2:]}, g[-3:]: {g[-3:]}, g[:-3]: {g[:-3]}")
print(f"g[2].shape: {g[2].shape if hasattr(g[2], 'shape') else 'scalar'}, g[2:5].shape: {g[2:5].shape}, g[:5].shape: {g[:5].shape}, g[2:].shape: {g[2:].shape}, g[-3:].shape: {g[-3:].shape}, g[:-3].shape: {g[:-3].shape}")


"""
Slicing
"""
h = np.arange(10)
print(f"h: {h}")

h1 = h[2:5]
print(f"h1: {h1}, h1 shape: {h1.shape}")

h2 = h[2:7:2]
print(f"h2: {h2}, h2 shape: {h2.shape}")

h3 = h[:3]
print(f"h3: {h3}, h3 shape: {h3.shape}")

h4 = h[3:]
print(f"h4: {h4}, h4 shape: {h4.shape}")

h5 = h[:]
print(f"h5: {h5}, h5 shape: {h5.shape}")

"""
Single vector operations
"""
j = np.array([1, 2, 3, 4])
print(f"j: {j}, j shape: {j.shape}")

j1 = -j
print(f"j1: {j1}, j1 shape: {j1.shape}")

j2 = np.sum(j)
print(f"j2: {j2}, j2 shape: {j2.shape if hasattr(j2, 'shape') else 'scalar'}, dtype: {j2.dtype}")

j3 = np.mean(j)
print(f"j3: {j3}, j3 shape: {j3.shape if hasattr(j3, 'shape') else 'scalar'}, dtype: {j3.dtype}")

j4 = j ** 2
print(f"j4: {j4}, j4 shape: {j4.shape}")
