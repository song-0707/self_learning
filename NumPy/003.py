import numpy as np

# Broadcasting
"""
element-wise operations require both arrays to have identical shapes
In broadcasting, the smaller array is broadcasted or stretched across larger array
NumPy compares the shapes from right to left (starting from trailing dimension
Rule of broadcasting:
1. the dimensions are equal
2. one of the dimension is 1
If any pair of dimensions fails both conditions, NumPy raises ValueError: operands could not be broadcast together
"""

# 1D array
a = np.array([1.0, 2.0, 3.0])  # Shape: (3,)
b = 2.0  # Scalar (0-D)

# Scalar 2.0 is conceptually stretched to [2.0, 2.0, 2.0]
result = a * b
print(result)
# Output: [2.  4.  6.]

# 1D array and 2D array
# Shape: (4, 3)
A = np.array([
    [0.0, 0.0, 0.0],
    [10.0, 10.0, 10.0],
    [20.0, 20.0, 20.0],
    [30.0, 30.0, 30.0],
])

# Shape: (3,)
b = np.array([1.0, 2.0, 3.0])

# Dimension alignment check:
# A: (4, 3)
# b: (   3) -> padded to (1, 3) -> stretched to (4, 3)
result = A + b
print(result)
# Output:
# [[ 1.  2.  3.]
#  [11. 12. 13.]
#  [21. 22. 23.]
#  [31. 32. 33.]]

# outer operations using np.newaxis
a = np.array([0.0, 10.0, 20.0, 30.0])  # Shape: (4,)
b = np.array([1.0, 2.0, 3.0])  # Shape: (3,)

# Turn 'a' into a column vector of shape (4, 1) using np.newaxis
a_col = a[:, np.newaxis]

# Dimension alignment check:
# a_col: (4, 1) -> stretched to (4, 3)
# b:     (   3) -> padded to (1, 3) -> stretched to (4, 3)
result = a_col + b
print(result)
# Output:
# [[ 1.  2.  3.]
#  [11. 12. 13.]
#  [21. 22. 23.]
#  [31. 32. 33.]]