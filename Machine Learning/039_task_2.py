import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
class_0 = rng.normal([-1, -1], 1, (100, 2))
class_1 = rng.normal([1.5, 1.5], 1, (100, 2))
X = np.vstack([class_0, class_1])
y = np.hstack([np.zeros(100), np.ones(100)])

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def compute_cost(X, y, w, b, lambda_=0):
    p = sigmoid(X @ w + b)
    m = len(X)
    cost = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    reg = (lambda_ / (2 * m)) * np.sum(w ** 2)
    return cost + reg

def compute_gradient(X, y, w, b, lambda_=0):
    p = sigmoid(X @ w + b)
    m = len(X)
    dj_dw = np.mean(X.T * (p - y), axis=1) + (lambda_ / m) * w
    dj_db = np.mean(p - y)
    return dj_dw, dj_db


w = np.array([1., 1.])
b = 0
cost = compute_cost(X, y, w, b)
dj_dw, dj_db = compute_gradient(X, y, w, b)
print(f"cost (lambda = 0) = {np.round(cost, 4)}")  # cost (lambda = 0) = 0.19
print(f"dj/dw (lambda = 0) = {np.round(dj_dw, 4)}")  # dj/dw (lambda = 0) = [-0.0723 -0.0594]
print(f"dj/db (lambda = 0) = {np.round(dj_db, 4)}")  # dj/db (lambda = 0) = 0.0433
print()

cost = compute_cost(X, y, w, b, 10)
dj_dw, dj_db = compute_gradient(X, y, w, b, 10)
print(f"cost (lambda = 10) = {np.round(cost, 4)}")  # cost (lambda = 10) = 0.24
print(f"dj/dw (lambda = 10) = {np.round(dj_dw, 4)}")  # dj/dw (lambda = 10) = [-0.0223 -0.0094]
print(f"dj/db (lambda = 10) = {np.round(dj_db, 4)}")  # dj/db (lambda = 10) = 0.0433

plt.scatter(class_0[:, 0], class_0[:, 1], label="Class 0")
plt.scatter(class_1[:, 0], class_1[:, 1], label="Class 1")
plt.title("Two-class synthetic data with decision boundary")
plt.xlabel("x1")
plt.ylabel("x2")

for lambda_ in [0, 10, 100, 1000]:
    w = np.zeros(2)
    b = 0
    iters = 1000
    lr = 0.1
    for i in range(iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b, lambda_)
        w = w - lr * dj_dw
        b = b - lr * dj_db
    x_1 = np.linspace(-3.5, 4.5)
    x_2 = -(w[0] * x_1 + b) / w[1]
    p = sigmoid(X @ w + b)
    accuracy = np.mean((p >= 0.5) == y)
    print(f"lambda = {lambda_}: w = {np.round(w, 4)}, b = {b:.4f}, acc = {accuracy}, mean p(class 1) = {p[y == 1].mean():.4f}")
    plt.plot(x_1, x_2, label=f"lambda = {lambda_}")

"""
lambda = 0: w = [2.1856 2.0999], b = -0.9101, acc = 0.95, mean p(class 1) = 0.9259
lambda = 10: w = [1.1488 1.0755], b = -0.4925, acc = 0.95, mean p(class 1) = 0.8699
lambda = 100: w = [0.4768 0.451 ], b = -0.1985, acc = 0.95, mean p(class 1) = 0.7341
lambda = 1000: w = [0.1026 0.0982], b = -0.0426, acc = 0.95, mean p(class 1) = 0.5596
"""
plt.legend()
plt.show()
# When lambda increases from 0 to 1000, the decision boundary remains almost unchanged, because w and b are scaled down proportionally
# The mean p becomes smaller when lambda is increasing, which means that the model is less confident

lambda_ = 0
w0 = np.zeros(2)
b0 = 0
lr = 0.1
iters = 1000
for i in range(iters):
    dj_dw, dj_db = compute_gradient(X, y, w0, b0, lambda_)
    w0 = w0 - lr * dj_dw
    b0 = b0 - lr * dj_db
p = sigmoid(X @ w0 + b0)
idx = np.where((y == 1) & (p < 0.5))[0]
print(idx)  # [118 119 142 145 151]
x = X[idx[0]]
z = x @ w0 + b0
print(f"x = {np.round(x, 4)}, z = {z:.4f}, p = {p[idx[0]]:.4f}")
# x = [-0.2685  0.5361], z = -0.3711, p = 0.4083

delta_x1 = -z / w0[0]
x_new = x.copy()
x_new[0] = x_new[0] + delta_x1
p_new = sigmoid(x_new @ w0 + b0)
print(f"delta_x1 = {delta_x1:.4f}, p_new = {p_new:.4f}")  # delta_x1 = 0.1698, p_new = 0.5000

x_new[0] = x_new[0] + 0.01
p_new = sigmoid(x_new @ w0 + b0)
print(f"p_new = {p_new:.4f}, prediction = {p_new >= 0.5}")  # p_new = 0.5055, prediction = True
