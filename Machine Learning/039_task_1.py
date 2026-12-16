import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
class_0 = rng.normal([-1, -1], 1, (100, 2))
class_1 = rng.normal([1.5, 1.5], 1, (100, 2))
X = np.vstack([class_0, class_1])
print(X.shape)  # (200, 2)

y = np.hstack([np.zeros(100), np.ones(100)])
print(y.shape)  # (200,)

plt.scatter(class_0[:, 0], class_0[:, 1], label="Class 0")
plt.scatter(class_1[:, 0], class_1[:, 1], label="Class 1")
plt.title("Two-class synthetic data")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.show()

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

print(np.round(sigmoid(np.array([-5, 0, 5])), 4))  # [0.0067 0.5    0.9933]

def compute_cost(X, y, w, b):
    p = sigmoid(X @ w + b)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

def compute_gradient(X, y, w, b):
    p = sigmoid(X @ w + b)
    dj_dw = np.mean(X.T * (p - y), axis=1)
    dj_db = np.mean(p - y)
    return dj_dw, dj_db

w = np.zeros(2)
b = 0
J = compute_cost(X, y, w, b)
dj_dw, dj_db = compute_gradient(X, y, w, b)
print(f"cost = {np.round(J, 4)}")  # cost = 0.6931
print(f"dj/dw = {np.round(dj_dw, 4)}")  # dj/dw = [-0.6114 -0.5867]
print(f"dj/db = {np.round(dj_db, 4)}")  # dj/db = 0.0

w = np.zeros(2)
b = 0
lr = 0.1
iters = 1000
costs = np.zeros(iters + 1)
for i in range(iters):
    dj_dw, dj_db = compute_gradient(X, y, w, b)
    costs[i] = compute_cost(X, y, w, b)
    w = w - lr * dj_dw
    b = b - lr * dj_db

costs[-1] = compute_cost(X, y, w, b)
print(f"w = {np.round(w, 4)}")  # w = [2.1856 2.0999]
print(f"b = {np.round(b, 4)}")  # b = -0.9101
print(f"cost = {np.round(costs[-1], 4)}")  # cost = 0.1213

plt.plot(costs)
plt.xlabel("Number of Iteration")
plt.ylabel("Loss Value")
plt.title("Loss Curve of Logistic Regression")
plt.show()

p = sigmoid(X @ w + b)
accuracy = np.mean((p >= 0.5) == y)
print(f"accuracy: {accuracy}")  # accuracy: 0.95

x_1 = np.linspace(-3.5, 4.5)
x_2 = -(w[0] * x_1 + b) / w[1]

plt.scatter(class_0[:, 0], class_0[:, 1], label="Class 0")
plt.scatter(class_1[:, 0], class_1[:, 1], label="Class 1")
plt.plot(x_1, x_2, label="Decision Boundary")
plt.title("Two-class synthetic data with decision boundary")
plt.xlabel("x1")
plt.ylabel("x2")
plt.legend()
plt.show()

