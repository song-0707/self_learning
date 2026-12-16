import numpy as np
from pymysql.constants.ER import WRONG_OUTER_JOIN


def project(v, u):
    v, u = np.asarray(v), np.asarray(u)
    return ((u @ v) / (u @ u)) * u

v, u = [2, 3], [1, 0]
print(project(v, u))  # [2. 0.]
P = np.outer(u, u) / np.dot(u, u)
print(P)
"""
[[1. 0.]
 [0. 0.]]"""
print(P @ v)  # [2. 0.]
print(np.linalg.det(P))  # 0.0
# det(P) = 0 because P squashes the whole 2D plane onto a line (rank 1), so every area becomes 0

u = [1, 1]
P = np.outer(u, u) / np.dot(u, u)
print(P)
"""
[[0.5 0.5]
 [0.5 0.5]]
 """
print(P @ v)  # [2.5 2.5]
print(project(v, u))  # [2.5 2.5]
print(np.linalg.det(P))  # 0.0

b1, b2 = np.array([2, 1]), np.array([-1, 1])
A = np.column_stack([b1, b2])
print(A @ [-1, 2])  # [-4  1]
print((-1 * b1) + (2 * b2))  # [-4  1]

A_inv = np.linalg.inv(A)
w = [3, 2]
w_jen = A_inv @ w
print(w_jen)  # [1.66666667 0.33333333]
res = A @ w_jen
print(res)  # [3. 2.]
print(np.allclose(w, res))  # True


