import numpy as np

# axis parameter
# 2D array
# axis=0 -> first axis (row)
# axis=1 -> second axis (column)
# when an operation accepts axis=k, the axis k will be collapsed
a = np.array([[1, 2, 3], [4, 5, 6]])
print(a.shape)  # (2, 3)

# aggregation function
# aggregate over the entire array
print(np.sum(a))  # 21

# aggregate along axis 0 (collapses rows)
print(np.sum(a, axis=0))  # [5 7 9]

# aggregate along axis 1 (collapses columns)
print(np.sum(a, axis=1))  # [ 6 15]


# sorting
# np.sort(a, axis=-1, kind=None) -> returns a sorted copy of an array
# ndarray.sort(axis=-1, kind=None) -> sorts an array in-place
# the default axis is -1, which sorts along the last axis

data = np.array([
    [9, 2, 7],
    [5, 8, 1]
])
# sort along last axis
sorted_row = np.sort(data, axis=-1)
print(sorted_row)
"""
[[2 7 9]
 [1 5 8]]
"""

# sort along axis 0
sorted_cols = np.sort(data, axis=0)
print(sorted_cols)
"""
[[5 2 1]
 [9 8 7]]
"""

# sort flattened copy
print(np.sort(data, axis=None))  # [1 2 5 7 8 9]

# np.argsort() returns the indices that would sort an array
print(np.argsort(data, axis=1))
"""
[[1 2 0]
 [2 0 1]]
"""


# conditional selection
# ternary operator  np.where(condition, x, y)
# similar to "x if condition else y"
# where condition is True, take element from x
# where condition is False, take element from y
x = np.array([10, 20, 30, 40, 50])

result = np.where(x > 25, 999, x)
print(result)  # [ 10  20 999 999 999]

# use two separate arrays
evens = np.array([0, 2, 4, 6, 8])
odds = np.array([1, 3, 5, 7, 9])
flags = np.array([True, False, True, False, True])

print(np.where(flags, evens, odds))  # [0 3 4 7 8]

# index finder  np.where(condition)
# np.where() returns a tuple of coordinate arrays containing indices where condition is True

matrix = np.array([
    [10, 50, 15],
    [60, 20, 70]
])

coords = np.where(matrix > 25)
print(coords)  # (array([0, 1, 1], dtype=int64), array([1, 0, 2], dtype=int64))
# elements are at (0, 1), (1, 0), (1, 2)

print(list(zip(coords[0], coords[1])))  # [(0, 1), (1, 0), (1, 2)]

print(matrix[coords])  # [50 60 70]
