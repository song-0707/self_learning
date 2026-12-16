import numpy as np

# random generator
rng = np.random.default_rng(seed=42)
# np.random.seed() will modify hidden global states
# if multiple parts of large program modify this global state, it can lead to unpredictable behaviors and hard to fix the bugs

# rng.random(size=None, dtype=np.float64, out=None)
# generate continuous random floating-point numbers uniformly distributed in half-open interval [0, 1)

# single float
val = rng.random()
print(val)  # 0.7739560485559633

# 2 * 3 array of random floats
arr = rng.random(size=(2, 3))
print(arr)
"""
[[0.43887844 0.85859792 0.69736803]
 [0.09417735 0.97562235 0.7611397 ]]
"""


# rng.normal(loc=0.0, scale=1.0, size=None)
# loc = mean of the distribution
# scale = standard deviation of distribution
# size = output shape
samples = rng.normal(loc=100.0, scale=15.0, size=(5, 5))
print(samples)
"""
[[ 95.25636111  99.74798264  87.20434109 113.19096962 111.66687903]
 [100.99046046 116.9086181  107.01264013  87.11061306 105.53126176]
 [ 85.61676099 113.17675452  99.25111134  97.22706455  89.78605683]
 [118.33812008  97.68205777  93.57508267  94.71799674 107.98463778]
 [105.48166097 106.19098917 106.46231505 132.12471401  93.90377475]]
"""


# rng.integers(low, high=None, size=None, dtype=np.int64, endpoint=False)
# if only one positional argument is given, it is treated as high, and low defaults to 0

# simulate five dice rolls
dice_rolls = rng.integers(1, 6, size=5, endpoint=True)
print(dice_rolls)  # [3 2 6 3 1]

# generate a 3 * 3 matrix of values in [0, 100)
matrix = rng.integers(0, 100, size=(3, 3))
print(matrix)
"""
[[46 79 18]
 [46 12 68]
 [47 33 22]]
"""


# rng.choice(a, size=None, replace=True, p=None, axis=0, shuffle=True)
# a: if a is an array / list, it samples from the elements. If a is an integerN, it samples from np.arange(N)
# replace: True -> with replacement, False -> without replacement
# p: probabilities associated with each enter in a, sum to 1. if omitted, sampling is uniform
# axis: axis along which the selection is performed
# shuffle: shuffle=False will preserve the relative order of selected elements from the input array

items = np.array(['rock', 'paper', 'scissors'])

# Uniform sampling with replacement
round_choices = rng.choice(items, size=5)
print(round_choices)  # ['paper' 'scissors' 'scissors' 'paper' 'rock']

# Weighted sampling (non-uniform probabilities)
weighted_draw = rng.choice(
    items,
    size=10,
    p=[0.6, 0.3, 0.1]
)
print(weighted_draw)  # ['paper' 'rock' 'paper' 'paper' 'rock' 'rock' 'paper' 'rock' 'rock' 'rock']

# Sampling WITHOUT replacement (e.g., picking 3 unique cards)
deck = np.arange(1, 53)
hand = rng.choice(deck, size=3, replace=False)
print(hand)  # [42 41 52]

