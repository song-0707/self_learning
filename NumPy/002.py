import numpy as np

# accessing / changing specific elements, rows, columns
a = np.array([[1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14]])
print(a)

# get a specific element [row, column]
print(a[1, 5])

# get a specific row
print(a[0, :])

# get specific column
print(a[:, 2])

# getting a little more fancy [start, end, step]
print(a[0, 1:6:2])

a[1, 5] = 20
print(a)

a[:, 2] = [1, 2]
print(a)

# 3D example
b = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
print(b)

# get specific element (work outside in)
print(b[0, 1, 1])

# replace
b[:, 1, :] = [[9, 9], [8, 8]]
print(b)
