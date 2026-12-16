import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

rolls = rng.integers(1, 7, size=100_000)
faces = np.arange(1, 7)
print(f"Mean: {rolls.mean():.3f}")  # Mean: 3.498
print(f"Mean (Theory): {faces.mean():.3f}")  # Mean (Theory): 3.500
print(f"Variance: {rolls.var():.3f}")  # Variance: 2.910
print(f"Variance (Theory): {faces.var():.3f}")  # Variance (Theory): 2.917

bins = np.arange(0.5, 7.5, 1)
print(bins)  # [0.5 1.5 2.5 3.5 4.5 5.5 6.5]
plt.hist(rolls, bins=bins, rwidth=0.8)
plt.xlabel("Face")
plt.ylabel("Count")
plt.title("Count of Each Face In 100,000 Rolls")
plt.show()
# The histogram looks uniformly distributed, and the mean and variance were within about 0.01 of the theory

rolls_2_dice = rng.integers(1, 7, size=(100_000, 2))

print(rolls_2_dice.shape)  # (100000, 2)
avg_2_dice = rolls_2_dice.mean(axis=1)
print(avg_2_dice.shape)  # (100000,)
print(f"Mean of The Average of Two Dice: {avg_2_dice.mean():.3f}")  # Mean of The Average of Two Dice: 3.501
print(f"Mean of The Average of Two Dice (Theory): {faces.mean():.3f}")  # Mean of The Average of Two Dice (Theory): 3.500

bins = np.arange(0.25, 7.25, 0.5)
plt.hist(avg_2_dice, bins=bins, rwidth=0.8)
plt.xlabel("Average of 2 Dice")
plt.ylabel("Count")
plt.title("Average of 2 Dice in 100,000 Rounds")
plt.show()
# The shape looks like triangle

def cal_mean_variance(arr):
    dice_num = arr.shape[1]
    avg = arr.mean(axis=1)
    print(f"Mean of The Average of {dice_num} Dice: {avg.mean():.3f}")
    print(f"Variance of The Average of {dice_num} Dice: {avg.var():.3f}")

ns = [1, 2, 5, 30]
for n in ns:
    dice = rng.integers(1, 7, size=(100_000, n))
    cal_mean_variance(dice)
    print()
"""
Mean of The Average of 2 Dice: 3.500
Variance of The Average of 2 Dice: 1.469

Mean of The Average of 5 Dice: 3.503
Variance of The Average of 5 Dice: 0.588

Mean of The Average of 30 Dice: 3.500
Variance of The Average of 30 Dice: 0.097
"""

def cal_bin(arr):
    avg = arr.mean(axis=1)
    bin_min = avg.min()
    bin_max = avg.max()
    step = 1 / arr.shape[1]
    return avg, np.arange(bin_min - step / 2, bin_max + step, step)

fig, axes = plt.subplots(2, 2, sharex=True)
count = 0
for i in range(0, 2):
    for j in range(0, 2):
        dice = rng.integers(1, 7, size=(100_000, ns[count]))
        avg, bins = cal_bin(dice)
        axes[i, j].hist(avg, bins=bins, rwidth=0.8)
        axes[i, j].set_xlabel(f"Average of {ns[count]} Dice")
        axes[i, j].set_ylabel("Count")
        axes[i, j].set_title(f"N = {ns[count]}")
        count += 1
plt.tight_layout()
plt.show()
# As n grows, the shape becomes bell-shaped and the width decreases.

for n in ns:
    dice = rng.integers(1, 7, size=(100_000, n))
    avg = dice.mean(axis=1)
    print(f"Variance of {n} Dice (Theory): {faces.var() / n:.3f}")
    print(f"Variance of {n} Dice: {avg.var():.3f}")
    print(f"Standard Deviation of {n} Dice (Theory): {faces.std() / np.sqrt(n):.3f}")
    print(f"Standard Deviation of {n} Dice: {avg.std():.3f}", end="\n\n")

"""
Variance of 1 Dice (Theory): 2.917
Variance of 1 Dice: 2.917
Standard Deviation of 1 Dice (Theory): 1.708
Standard Deviation of 1 Dice: 1.708

Variance of 2 Dice (Theory): 1.458
Variance of 2 Dice: 1.457
Standard Deviation of 2 Dice (Theory): 1.208
Standard Deviation of 2 Dice: 1.207

Variance of 5 Dice (Theory): 0.583
Variance of 5 Dice: 0.587
Standard Deviation of 5 Dice (Theory): 0.764
Standard Deviation of 5 Dice: 0.766

Variance of 30 Dice (Theory): 0.097
Variance of 30 Dice: 0.097
Standard Deviation of 30 Dice (Theory): 0.312
Standard Deviation of 30 Dice: 0.312
"""