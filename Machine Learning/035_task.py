import numpy as np
import matplotlib.pyplot as plt

def predict(x, w, b):
    return w * x + b

def mse(y_pred, y):
    return np.mean((y_pred - y) ** 2)

def cost(x, y, w, b):
    error = predict(x, w, b) - y
    cost_val = (1 / (2 * len(x))) * (error ** 2).sum()
    return cost_val


x = np.array([1, 2, 3])
y = np.array([2, 4, 6])
b = 0
ws = np.array([1, 2, 3])
for w in ws:
    y_hat = predict(x, w, b)
    J = cost(x, y, w, b)
    mse_val = mse(y_hat, y)
    print(f"w={w}: J={J}, MSE={mse_val}")
"""
w=1: J=2.333333333333333, MSE=4.666666666666667
w=2: J=0.0, MSE=0.0
w=3: J=2.333333333333333, MSE=4.666666666666667
"""

b = 0
ws = np.linspace(-1, 5, 61)
J_list = np.zeros(len(ws))
for idx, w in enumerate(ws):
    J = cost(x, y, w, b)
    J_list[idx] = J

plt.plot(ws, J_list, color="blue")
plt.xlabel("weight")
plt.ylabel("cost")
plt.title("Cost for Weight in the range(-1, 5)")

smallest_J_idx = np.argmin(J_list)
w_smallest_J = ws[smallest_J_idx]
print(w_smallest_J)  # 2.0
plt.scatter(w_smallest_J, J_list[smallest_J_idx], color="red")
plt.show()


rng = np.random.default_rng(0)
x_data = rng.uniform(0, 10, 100)
y_data = 3 * x_data + 2 + rng.normal(0, 2, 100)

w_vals = np.linspace(1, 5, 100)
b_vals = np.linspace(-2, 6, 100)
W, B = np.meshgrid(w_vals, b_vals)
J_grid = np.zeros(W.shape)
for i in range(W.shape[0]):
    for j in range(W.shape[1]):
        J_grid[i, j] = cost(x_data, y_data, W[i, j], B[i, j])

plt.contour(W, B, J_grid, levels=30)
plt.xlabel("W")
plt.ylabel("B")
plt.title("Cost Contour J(w, b)")
slope, intercept = np.polyfit(x_data, y_data, 1)
plt.scatter(slope, intercept, color="red")
plt.show()