import numpy as np

np.random.seed(0)

array1 = np.arange(25).reshape(5, 5)
print(array1)

# part 1
# access 11
print(array1[2, 1])
# result
# 11

# access fourth row
print(array1[3, :])
# result
# [15 16 17 18 19]

# access second column
print(array1[:, 1])
# result
# [ 1  6 11 16 21]

# use continuous accessing to access array of second to third row, third to fourth column
print(array1[1:3, 2:4])
# result
"""
[[ 7  8]
 [12 13]]
"""

# use negative index to access first to third row, first to second column
print(array1[:-2, :-3])
# result
"""
[[ 0  1]
 [ 5  6]
 [10 11]]
"""

# part 2
# access row with even index
print(array1[::2])
# result
"""
[[ 0  1  2  3  4]
 [10 11 12 13 14]
 [20 21 22 23 24]]
"""

# access row with odd index
print(array1[1::2])
# result
"""
[[ 5  6  7  8  9]
 [15 16 17 18 19]]
"""

# invert the index of whole array
print(array1[::-1])
# result
"""
[[20 21 22 23 24]
 [15 16 17 18 19]
 [10 11 12 13 14]
 [ 5  6  7  8  9]
 [ 0  1  2  3  4]]
"""

# invert the index of whole array and access the array by step size of 2
print(array1[::-2])
# result
"""
[[20 21 22 23 24]
 [10 11 12 13 14]
 [ 0  1  2  3  4]]
"""

# invert the index, access the array from second row to fourth row with step size of 2
# since the step size is negative, the start and stop value should be exchanged
print(array1[4:1:-2])
# result
"""
[[20 21 22 23 24]
 [10 11 12 13 14]]
"""

# part 3
# show the values which greater than 5
print(array1[array1 > 5])
# result
# [ 6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24]

# change the even number in the array to zero
array1[array1 % 2 == 0] = 0
print(array1)
# result
"""
[[ 0  1  0  3  0]
 [ 5  0  7  0  9]
 [ 0 11  0 13  0]
 [15  0 17  0 19]
 [ 0 21  0 23  0]]
"""

# change the zeros into ones
array1[array1 == 0] = 1
print(array1)
# result
"""
[[ 1  1  1  3  1]
 [ 5  1  7  1  9]
 [ 1 11  1 13  1]
 [15  1 17  1 19]
 [ 1 21  1 23  1]]
"""

array1 = np.arange(25).reshape(5, 5)
# change the multiple of 3 into zeros
array1[array1 % 3 == 0] = 0
print(array1)
# result
"""
[[ 0  1  2  0  4]
 [ 5  0  7  8  0]
 [10 11  0 13 14]
 [ 0 16 17  0 19]
 [20  0 22 23  0]]
"""

# change all the zeros into ones then convert into 100
array1[array1 == 0] = 100
print(array1)
# result
"""
[[100   1   2 100   4]
 [  5 100   7   8 100]
 [ 10  11 100  13  14]
 [100  16  17 100  19]
 [ 20 100  22  23 100]]
"""

# part 4 complex problem
# q1
# 6 * 6 matrix representing the scores of 6 students in 6 tests
scores = np.random.randint(0, 101, size=(6, 6))
print(scores)
# result
"""
[[44 47 64 67 67  9]
 [83 21 36 87 70 88]
 [88 12 58 65 39 87]
 [46 88 81 37 25 77]
 [72  9 20 80 69 79]
 [47 64 82 99 88 49]]
"""

# calculate the average score of each student
avg = scores.mean(axis=1)
print(avg)

# boolean index
fail_mask = avg < 60

# using boolean index to choose row, fancy indexing to choose column
result = scores[fail_mask][:, [0, 2, 4]]
print(result)
# similar way for indexing
# print(scores[np.ix_(fail_mask, [0, 2, 4])])
"""
[[44 64 67]
 [88 58 39]
 [46 81 25]
 [72 20 69]]
"""

# q2
temps = np.array([28, 31, 25, 33, 29, 35, 27, 30])

# calculate the average temperature
avg = temps.mean()
print(avg)  # 29.75

# find the temperatures that greater than the average temperature and assign to a new variable
temp_higher_than_avg = temps[temps > avg]
print(temp_higher_than_avg)  # [31 33 35 30]

# list the index of these temperatures
idx = np.where(temps > avg)[0]
print(idx)  # [1 3 5 7]

result = temps[idx[[0, 2]]]
print(result)  # [31 35]

# q3
sales = np.random.randint(50, 200, size=(5, 4))

# calculate the total sales of each item
total_sales_of_each_item = sales.sum(axis=1)
print(total_sales_of_each_item)  # [665 400 407 642 466]

# find the item which total sales greater than 500
items_sales_greater_than_500 = sales[total_sales_of_each_item > 500]
print(items_sales_greater_than_500)
"""
[[ 79 197 197 192]
 [178 178 103 183]]
"""

# list the sales of last two months of the items which total sales greater than 500
print(items_sales_greater_than_500[:, -2:])
"""
[[197 192]
 [103 183]]
"""

# q4
students = np.array([[1, 65, 72], [2, 80, 85], [3, 55, 60], [4, 90, 95], [5, 72, 88], [6, 68, 59]])
# first column -> student ID
# second column -> mid term test marks
# third column -> final marks

# print the condition array
print((students[:, 1] > 70) & (students[:, 2] > 70))  # [False  True False  True  True False]

# list the students with both test higher than 70
students_with_high_achievement = students[(students[:, 1] > 70) & (students[:, 2] > 70)]
print(students_with_high_achievement)
"""
[[ 2 80 85]
 [ 4 90 95]
 [ 5 72 88]]
"""

# print the students ID and final marks
print(students_with_high_achievement[:, [0, 2]])
"""
[[ 2 85]
 [ 4 95]
 [ 5 88]]
"""

# q5
arr = np.random.randint(-10, 10, size=(5, 5))
print(arr)
"""
[[ -1   0  -9  -9  -3]
 [ -1  -7  -4   1   4]
 [  8 -10   4  -7   2]
 [  0   1  -6  -4  -6]
 [  5  -7   2  -6  -2]]
"""

# rearrange according to this [4,0,3,1,2]
new_arr = arr[[4, 0, 3, 1, 2]]
print(new_arr)
"""
[[  5  -7   2  -6  -2]
 [ -1   0  -9  -9  -3]
 [  0   1  -6  -4  -6]
 [ -1  -7  -4   1   4]
 [  8 -10   4  -7   2]]
"""

# replace negative integer into zeros
new_arr[new_arr < 0] = 0
print(new_arr)
"""
[[5 0 2 0 0]
 [0 0 0 0 0]
 [0 1 0 0 0]
 [0 0 0 1 4]
 [8 0 4 0 2]]
"""
