import numpy as np
import matplotlib.pyplot as plt

# the determinant of matrix can be described as the factor of the original area after the linear transformation represented by matrix is applied
# A negative determinant means the plane gets flipped (its orientation is reversed). The absolute value still tells you how much the area is scaled.

A = np.array([[3, 1], [2, 4]])
det_A = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
print(det_A)  # 10

print(np.linalg.det(A))  # 10.000000000000002

adj_A = np.array([[A[1, 1], -A[0, 1]], [-A[1, 0], A[0, 0]]])
A_inv = (1 / det_A) * adj_A
print(A_inv)
"""
[[ 0.4 -0.1]
 [-0.2  0.3]]
"""
print(A @ A_inv)
"""
[[1. 0.]
 [0. 1.]]
"""

B = np.array([[2, 4], [1, 2]])
print(np.linalg.det(B))  # 0.0
print(np.linalg.matrix_rank(B))  # 1
# B has no inverse because the rank is 1, which means that the whole plane is squashed into a line, which is 1D after linear transformation
# Many different points land on the same point, so it is impossible to tell which point it came from

sqr = np.array([[0, 1, 1, 0], [0, 0, 1, 1]])
new_sqr = A @ sqr
plt.fill(sqr[0], sqr[1], alpha=0.4, label="square")
plt.fill(new_sqr[0], new_sqr[1], alpha=0.4, label="square after transformation", color="red")
plt.xlim(-6, 6)
plt.ylim(-6, 6)
plt.gca().set_aspect("equal")
plt.grid(True)
plt.axhline(0, color='black', linewidth=1.0)
plt.axvline(0, color='black', linewidth=1.0)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Unit square under A = [[3,1],[2,4]]")
plt.legend()
plt.show()

# The area of red parallelogram is equal to 10, which is 10 times of the original area of unit square
# The determinant is 10, and that’s why the area becomes 10 times bigger.
