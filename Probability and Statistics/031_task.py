# num_of_sick = 1000 * 0.01 = 10
# true_positive = 10 * 0.9 = 9
# false_positive = 1000 * 0.99 * 0.09 = 89.1
# p_sick_given_positive = (9 / (9 + 89.1)) * 100 = 9.17%

import numpy as np
import matplotlib.pyplot as plt

def bayes(prior, sens, fpr):
    true_positive = prior * sens
    false_positive = (1 - prior) * fpr
    return true_positive / (true_positive + false_positive)

print(bayes(0.01, 0.9, 0.09))  # 0.09174311926605506

rng = np.random.default_rng(0)
N = 1_000_000
sick = rng.random(N) < 0.01
print(sick.mean())  # 0.009996
chance = np.where(sick, 0.9, 0.09)
print(chance)  # [0.09 0.09 0.09 ... 0.09 0.09 0.09]

positive = rng.random(N) < chance
print(positive.mean())  # 0.09785

sick_among_pos = sick[positive]
print(sick_among_pos.mean())  # 0.09161982626469085
print(bayes(0.01, 0.9, 0.09))  # 0.09174311926605506

p1 = bayes(0.01, 0.9, 0.09)
p2 = bayes(p1, 0.9, 0.09)
print(f"{p2:.2%}")
# the chance increases from 9.17% to 50.25%. After one positive test, the person probably healthy, but he or she has half of the chance to be sick after second positive test

# P(S) = 0.2  P(S') = 0.8  P(F|S) = 0.6  P(F|S') = 0.05
# prior = 0.2, sens = 0.6, fpr = 0.05
print(f"{bayes(0.2, 0.6, 0.05):.2%}")  # 75.00%

# P(U) = 0.55  P(U') = 0.45  P(A|U) = 0.7  P(A|U') = 0.4
# prior = 0.55, sens = 0.7, fpr = 0.4
print(f"{bayes(0.55, 0.7, 0.4):.2%}")  # 68.14%
# The analyst is a bit more useful than just guessing "up" every day because 68.14% is higher than 55%

# prior = 0.5, sens = 1, fpr = 0.5
print(f"{bayes(0.5, 1, 0.5):.2%}")  # 66.67%

priors = np.linspace(0.001, 0.5, 200)
y = bayes(priors, 0.9, 0.09)

plt.plot(priors, y)
plt.scatter(0.01, bayes(0.01, 0.9, 0.09), color="red", zorder=3, label="prior = 1% (our test)")
plt.xlabel("Prior")
plt.ylabel("Probability of Disease Given Positive")
plt.title("Study on probability of disease")
plt.legend()
plt.show()

for p in [0.01, 0.1, 0.5]:
    print(p, f"{bayes(p, 0.9, 0.09):.2%}")
