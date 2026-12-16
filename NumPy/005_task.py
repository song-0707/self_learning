import numpy as np

# softmax(x)
def softmax(x):
	x = np.asarray(x)
	max_val = x.max(axis=-1, keepdims=True)
	exp_val = np.exp(x - max_val)
	return exp_val / np.sum(exp_val, axis=-1, keepdims=True)

res = softmax([1000, 1001, 1002])
print(res)  # [0.09003057 0.24472847 0.66524096]
print(np.sum(res, axis=-1, keepdims=True))  # [1.]


# cosine_sim
def cosine_sim(a, b):
	a, b = np.asarray(a), np.asarray(b)
	a = a / np.linalg.norm(a, axis=-1, keepdims=True)
	b = b / np.linalg.norm(b, axis=-1, keepdims=True)
	return np.dot(a, b.T)


print(cosine_sim([1, 2], [2, 4]))

A = np.array([
    [1, 0, 0],
    [2, 0, 0],
    [0, 3, 0],
    [-1, 0, 0],
])

C = np.array([
    [1, 1, 0],
    [0, 0, 5],
])

print(cosine_sim(A, A))
"""
[[ 1.  1.  0. -1.]
 [ 1.  1.  0. -1.]
 [ 0.  0.  1.  0.]
 [-1. -1.  0.  1.]]
"""
print(cosine_sim(A, C))
"""
[[ 0.70710678  0.        ]
 [ 0.70710678  0.        ]
 [ 0.70710678  0.        ]
 [-0.70710678  0.        ]]
"""


# find linear equation
rng = np.random.default_rng(0)
x = np.linspace(0, 10, 50)
noise = rng.normal(scale=1.0, size=50)
y = 2 * x + 1 + noise

ones = np.ones(50)
X = np.column_stack([x, ones])
result = np.linalg.lstsq(X, y, rcond=None)
coef = result[0]
slope, intercept = coef[0], coef[1]
print(slope, intercept)  # 2.1160302021096102 0.5488454603482879

XtX = X.T @ X
Xty = X.T @ y
coef2 = np.linalg.inv(XtX) @ Xty
print(coef, coef2)  # [2.1160302  0.54884546] [2.1160302  0.54884546]
print(np.allclose(coef, coef2))  # True
