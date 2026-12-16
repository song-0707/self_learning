import numpy as np

# part 1
def info(name, n):
	print(name, n.shape, n.ndim, n.dtype)


array_1 = np.arange(8)
info("array_1", array_1)
# (8, )
# 1
# int32

array_2 = np.arange(8).reshape(2, 4)
info("array_2", array_2)
# (2, 4)
# 2
# int32

array_3 = np.linspace(1, 10, 10)
info("array_3", array_3)
# (10, )
# 1
# float64

array_4 = np.linspace(0, 1, 5).reshape(5, 1)
info("array_4", array_4)
# (5, 1)
# 2
# float64

array_5 = np.zeros((2, 2))
info("array_5", array_5)
# (2, 2)
# 2
# float64

array_6 = np.zeros((3, 3, 3))
info("array_6", array_6)
# (3, 3, 3)
# 3
# float64

array_7 = np.ones((3, 3))
info("array_7", array_7)
# (3, 3)
# 2
# float64

array_8 = np.ones((2, 2, 2))
info("array_8", array_8)
# (2, 2, 2)
# 3
# float64

array_9 = np.eye(3)
info("array_9", array_9)
# (3, 3)
# 2
# float64
# this array supposed to be 2 dimensions
# the mistake is I saw the number 3 and thought it is 3 dimensions

array_10 = np.random.rand(3, 2, 2)
info("array_10", array_10)
# (3, 2, 2)
# 3
# float64

# part 2
a = array_4.astype(int)
print(a)
print(a.dtype)
print(array_4)
# all the number such as 0.x become 0

b = array_10.astype(int)
print(b)
print(b.dtype)
print(array_10)
# after converted into int, all the elements become zero as all the numbers are smaller than one and the decimal values are truncated

# the decimal values are truncated

# part 3
array_11 = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
array_12 = array_11.reshape(3, 4)
print(array_12)
array_13 = array_11.reshape(2, 2, 3)
print(array_13)
# array_14 = array_11.reshape(5, 3)
# print(array_14)  # ValueError: cannot reshape array of size 12 into shape (5,3)
# This is because 5 times 3 equals to 15, reshape is functionable when the result of the shape is equal to the total elements inside the array

array_15 = array_11.reshape(3, -1)
print(array_15)
print(array_15.shape)
# the shape remain the same as (3, 4)
# -1 in reshape means that let the numpy program to calculate by its own to get the unknown dimension, but can only specify one unknown dimension