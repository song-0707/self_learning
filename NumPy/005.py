import numpy as np

# np.dot(a, b)  dot product

# 1D arrays: Vector dot product
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
print("1D dot product:", np.dot(v1, v2))  # 1*4 + 2*5 + 3*6 = 32

# 2D arrays: Matrix multiplication
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print("2D dot product:\n", np.dot(A, B))
# [[1*5 + 2*7, 1*6 + 2*8],
#  [3*5 + 4*7, 3*6 + 4*8]] -> [[19, 22], [43, 50]]


# np.linalg.norm(x, ord=None, axis=None, keepdims=False)
# calculate norm or distance of matrix
# 1: Manhattan  2: Euclidean  inf: max
# Vector norms
v = np.array([3.0, -4.0])

print("L2 (Euclidean) norm:", np.linalg.norm(v))        # sqrt(3^2 + (-4)^2) = 5.0
print("L1 (Manhattan) norm:", np.linalg.norm(v, ord=1))  # |3| + |-4| = 7.0
print("L-infinity norm:     ", np.linalg.norm(v, ord=np.inf))  # max(|3|, |-4|) = 4.0

# Along a specific axis (e.g., normalize each row independently)
matrix = np.array([[3.0, 4.0],
                   [1.0, 1.0]])

row_norms = np.linalg.norm(matrix, axis=1, keepdims=True)
normalized_matrix = matrix / row_norms
print("Row-normalized:\n", normalized_matrix)


# np.linalg.lstsq(a, b, rcond='warn')  least-squares solution
# solve the linear equation when system is overdetermined or underdetermined
# return 4 elements
# x: least-squares solution
# residuals: sum of squared residuals
# rank: effective rank of matrix a
# s: singular values of a
# Sample data points: (x, y)
x_pts = np.array([0, 1, 2, 3])
y_pts = np.array([-1, 0.2, 0.9, 2.1])

# Construct the design matrix A = [[x_0, 1], [x_1, 1], ...]
A = np.vstack([x_pts, np.ones(len(x_pts))]).T

# Solve for parameters [m, c]
# Note: rcond=None uses machine precision cutoff to suppress future warnings
solution, residuals, rank, s = np.linalg.lstsq(A, y_pts, rcond=None)

m, c = solution
print(f"Fitted line: y = {m:.2f}x + {c:.2f}")
print("Squared residuals:", residuals)
print("Effective rank:   ", rank)