import numpy as np
import matplotlib.pyplot as plt
import scipy

p = np.linspace(0.01, 0.99, 99)
likelihood = p ** 14 * (1 - p) ** 6
plt.plot(p, likelihood)
plt.xlabel("Probability of Head")
plt.ylabel("Likelihood")
plt.title("Likelihood of The Probability of Head")
plt.show()

print(f"Best p: {p[np.argmax(likelihood)]} compare with {14 / 20}")  # Best p: 0.6900000000000001 compare with 0.7
# The best p is about 0.7, which equals to 14 / 20

log_L = 14 * np.log(p) + 6 * np.log(1 - p)
print(f"Best p: {p[np.argmax(log_L)]} compare with {14 / 20}")

likelihood = p ** 7000 * (1 - p) ** 3000
print(likelihood.max())  # 0.0
print(f"Best p: {p[np.argmax(likelihood)]} compare with {7000 / 10000}")  # Best p: 0.01 compare with 0.7

log_L = 7000 * np.log(p) + 3000 * np.log(1 - p)
print(f"Best p: {p[np.argmax(log_L)]} compare with {7000 / 10000}")  # Best p: 0.7000000000000001 compare with 0.7

# With 10000 flips, the plain likelihood becomes 0.0, so argmax gives 0.01. Log fixes this because log converts the
# tiny number that cannot be stored by computer into normal-sized number, while keeping the same maximum likelihood

weights = np.array([4.9, 5.1, 4.8, 4.7, 5.0, 4.9, 4.8, 5.0, 4.7, 4.9])
mean_val, std_val = weights.mean(), weights.std(ddof=1)
print(f"Mean: {mean_val}, Standard Deviation: {std_val}")  # Mean: 4.880000000000001, Standard Deviation: 0.1316561177208766
t = (mean_val - 5.0) / (std_val / np.sqrt(weights.shape[0]))
print(t)  # -2.882306768491551
t_scipy, p_scipy = scipy.stats.ttest_1samp(weights, 5.0)
print(f"t: {t_scipy}, p: {p_scipy}")  # t: -2.882306768491551, p: 0.018109821663251018

# If the true average were really 5.0 kg, the chance of getting a sample mean at least this far from 5.0 is about 1.81%.
# This is smaller than 5%, so we reject the factory’s claim of 5.0 kg.

t_scipy, p_scipy = scipy.stats.ttest_1samp(weights, 4.9)
print(f"t: {t_scipy}, p: {p_scipy}")  # t: -0.48038446141525143, p: 0.6424151377207961
# If the true average were really 4.9 kg, the chance of getting a sample mean at least this far from 4.9 is about 64.24%%.
# This is larger than 5%, so we do not reject the factory’s claim of 4.9 kg.
