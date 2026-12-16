import numpy as np
import time
import matplotlib.pyplot as plt
"""
# 1
rng = np.random.default_rng(seed=42)

x = rng.random(1000000)
def loop(a):
	total = 0
	for i in a:
		total += (i ** 2) + (3 * i) + 1
	return total


def vectorized(a):
	return np.sum((a ** 2) + (3 * a) + 1)

def benchmark(data, func, repeats=5):
	times = []
	for _ in range(repeats):
		start = time.perf_counter()
		func(data)
		times.append(time.perf_counter() - start)
	return np.mean(times)


avg_time_loop = benchmark(x, loop)
print(f"Average time taken for loop: {avg_time_loop} s")
# Average time taken for loop: 0.173477579979226 s

avg_time_vectorized = benchmark(x, vectorized)
print(f"Average time taken for vectorized: {avg_time_vectorized} s")
# Average time taken for vectorized: 0.0073415399994701145 s

multiple = avg_time_loop / avg_time_vectorized
print(f"Vectorized method is {multiple} times faster than looping method")
# Vectorized method is 23.629589975910637 times faster than looping method

print(np.isclose(loop(x), vectorized(x)))  # True
"""


"""
# 2
def generate_normally_distributed_num(seed):
	rng = np.random.default_rng(seed)
	num = rng.normal(size=10)
	return num


seed_42_1 = generate_normally_distributed_num(42)
seed_42_2 = generate_normally_distributed_num(42)
print(np.array_equal(seed_42_1, seed_42_2))  # True
seed_43 = generate_normally_distributed_num(43)
print(np.array_equal(seed_42_1, seed_43))  # False

rng = np.random.default_rng(42)
arr = np.arange(100)
elements = rng.choice(arr, replace=False, size=10)
# if replace=True, there might be duplicated elements appear in the result, and to make this scenario more obvious, we can increase the number of elements chosen from the original array
print(elements)  # [96 71  8 60 41 94 68  9 19 82]
print(len(set(elements)) == 10)  # True
# the reason for setting the seed is to ensure the experiment can be redone by others and get the same result
# by fixing the seed, the randomness of experiment will be eliminated and we can know which part of the program contains bugs
"""


# 3
rng = np.random.default_rng(42)
def estimate_pi(n, rng):
	coordinates = rng.random(size=(n, 2))
	return np.mean(coordinates[:, 0] ** 2 + coordinates[:, 1] ** 2 <= 1) * 4

estimated_pi = estimate_pi(1000000, rng)
print(estimated_pi)  # 3.14298
print(np.pi - estimated_pi)  # -0.001387346410206991


# 4
rng = np.random.default_rng(42)
ns = [10**2, 10**3, 10**4, 10**5, 10**6]
mean_errors = []

for n in ns:
	errors = []
	for _ in range(20):
		est = estimate_pi(n, rng)
		errors.append(abs(np.pi - est))
	mean_errors.append(np.mean(errors))

print(mean_errors)  # [0.13000000000000003, 0.03700000000000001, 0.018142938564082778, 0.003055999999999992, 0.001472730717958659]

plt.loglog(ns, mean_errors)
plt.xlabel("N")
plt.ylabel("mean absolute error")
plt.show()

slope, intercept = np.polyfit(np.log10(ns), np.log10(mean_errors), 1)
print(slope, intercept)  # -0.49746883880729564 0.10870123554652326
# when N increased 100 times, the error decreases around 10 times