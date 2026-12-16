import numpy as np
import matplotlib.pyplot as plt

def predict(x, w, b):
    return w * x + b

def gradients(x, y, w, b):
    error = predict(x, w, b) - y
    dw = np.mean(2 * error * x)
    db = np.mean(2 * error)
    return dw, db

def cost(x, y, w, b):
    error = predict(x, w, b) - y
    cost_val = (1 / (2 * len(x))) * (error ** 2).sum()
    return cost_val

def run_gd(x, y, lr, iters=1000):
    path_w, path_b, losses = np.zeros(iters+1), np.zeros(iters+1), np.zeros(iters+1)
    for i in range(iters):
        dw, db = gradients(x, y, path_w[i], path_b[i])
        losses[i] = cost(x, y, path_w[i], path_b[i])
        path_w[i + 1] = path_w[i] - lr * dw
        path_b[i + 1] = path_b[i] - lr * db
    losses[-1] = cost(x, y, path_w[-1], path_b[-1])
    return path_w, path_b, losses


rng = np.random.default_rng(0)
x_data = rng.uniform(0, 10, 100)
y_data = 3 * x_data + 2 + rng.normal(0, 2, 100)

path_w, path_b = np.zeros(1001), np.zeros(1001)
lr = 0.01
for i in range(1000):
    dw, db = gradients(x_data, y_data, path_w[i], path_b[i])
    path_w[i + 1] = path_w[i] - lr * dw
    path_b[i + 1] = path_b[i] - lr * db
print(len(path_w))  # 1001
print(path_w[-1], path_b[-1])  # 2.9760219116976523 1.969659036379464

w = np.linspace(-0.5, 5, 100)
b = np.linspace(-2, 6, 100)
W, B = np.meshgrid(w, b)

J_grid = np.zeros(W.shape)
for i in range(W.shape[0]):
    for j in range(W.shape[1]):
        J_grid[i, j] = cost(x_data, y_data, W[i, j], B[i, j])

plt.contour(W, B, J_grid, levels=30)
plt.xlabel("W")
plt.ylabel("B")
plt.title("Cost Contour J(w, b)")

plt.plot(path_w, path_b)
slope, intercept = np.polyfit(x_data, y_data, 1)
plt.scatter(path_w[0], path_b[0], color="red", label="start")
plt.scatter(path_w[-1], path_b[-1], color="black", label="end")
plt.scatter(slope, intercept, color="orange", label="polyfit min")
plt.legend()
plt.show()

print(f"GD: w={path_w[-1]:.4f}, b={path_b[-1]:.4f} | polyfit: w={slope:.4f}, b={intercept:.4f}")
# GD moved quickly in the W direction, then crawled slowly along B, because the ovals are stretched along B.

lr_list = [0.001, 0.01, 0.03]
for lr in lr_list:
    path_w, path_b, losses = run_gd(x_data, y_data, lr)
    w, b, final_loss = path_w[-1], path_b[-1], losses[-1]
    print(f"lr={lr}: w={w:.4g}, b={b:.4g}, final loss={final_loss:.4g}")
    plt.plot(losses, label=f"lr={lr}")

"""
lr=0.001: w=3.11, b=1.014, final loss=1.99
lr=0.01: w=2.976, b=1.97, final loss=1.88
lr=0.03: w=-9.933e+146, b=-1.396e+146, final loss=2.013e+295
"""

plt.xlabel("Iteration")
plt.ylabel("Loss Value")
plt.title("Loss Curve with Different Learning Rate")
plt.legend()
plt.yscale("log")
plt.show()
# With lr=0.001 GD was slow; with lr=0.01 it reached the minimum; with the largest lr it blew up.

rng = np.random.default_rng(0)
X_multi = rng.normal(0, 1, size=(200, 3))

true_w = np.array([2, -1, 0.5])
true_b = 4
y_multi = X_multi @ true_w + true_b + rng.normal(0, 1, 200)

def predict_multi(w, x, b):
    return x @ w + b

def cost_multi(x, y, w, b):
    error = predict_multi(w, x, b) - y
    cost_val = (1 / (2 * len(x))) * (error ** 2).sum()
    return cost_val

def gradients_multi(x, y, w, b):
    error = predict_multi(w, x, b) - y
    dw = (2 / x.shape[0]) * x.T @ error
    db = np.mean(2 * error)
    return dw, db

w = np.zeros(3)
b = 0
lr = 0.1
for i in range(1000):
    dw, db = gradients_multi(X_multi, y_multi, w, b)
    w = w - lr * dw
    b = b - lr * db

loss = cost_multi(X_multi, y_multi, w, b)
print(f"w={w}, b={b}, loss={loss}")  # w=[ 1.91001738 -1.09615259  0.55302558], b=3.9638611634682035, loss=0.5000800860670366
y_hat = predict_multi(w, X_multi, b)
print(y_hat.shape, dw.shape, db.shape)  # (200,) (3,) ()

A = np.c_[X_multi, np.ones(200)]
print(A.shape)  # (200, 4)

solution = np.linalg.lstsq(A, y_multi, rcond=None)[0]
print(f"w: {solution[0:3]}, b: {solution[3]}")  # w: [ 1.91001738 -1.09615259  0.55302558], b: 3.963861163468205


rng = np.random.default_rng(0)
x1 = rng.uniform(0, 1, 200)
x2 = rng.uniform(0, 1000, 200)
X_raw = np.c_[x1, x2]
true_w, true_b = np.array([3, 0.01]), 5
y_raw = X_raw @ true_w + true_b + rng.normal(0, 1, 200)

def run_gd_multi(x, y, lr, iters=1000):
    w, b, losses = np.zeros(x.shape[1]), 0, np.zeros(iters + 1)
    for i in range(iters):
        dw, db = gradients_multi(x, y, w, b)
        losses[i] = cost_multi(x, y, w, b)
        w = w - lr * dw
        b = b - lr * db
    losses[-1] = cost_multi(x, y, w, b)
    return w, b, losses

lr = 1e-6
w, b, losses = run_gd_multi(X_raw, y_raw, lr)
print(f"lr: {lr}, w={w}, b={b:.4g}, final loss={losses[-1]:.4g}")  # lr: 1e-06, w=[0.00230484 0.01978286], b=0.003119, final loss=5.996
lr = 3e-6
w, b, losses = run_gd_multi(X_raw, y_raw, lr)
print(f"lr: {lr}, w={w}, b={b:.4g}, final loss={losses[-1]:.4g}")  # lr: 3e-06, w=[-3.20577020e+48 -4.10717011e+51], b=-6.035e+48, final loss=2.995e+108

X_scaled = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
print(X_scaled.mean(axis=0))  # [6.79178935e-16 2.28150832e-16]
print(X_scaled.std(axis=0))  # [1. 1.]

# 2. scaled run
w_s, b_s, losses_scaled = run_gd_multi(X_scaled, y_raw, lr=0.1)
print(f"scaled: final loss={losses_scaled[-1]:.4g}")  # scaled: final loss=0.4893

# raw run again, kept under its own name
w_r, b_r, losses_raw = run_gd_multi(X_raw, y_raw, lr=1e-6)
print(f"raw:    final loss={losses_raw[-1]:.4g}")  # raw:    final loss=5.996

# 3. lstsq target (best possible loss)
A = np.c_[X_raw, np.ones(200)]
sol = np.linalg.lstsq(A, y_raw, rcond=None)[0]
print(f"lstsq:  final loss={cost_multi(X_raw, y_raw, sol[:2], sol[2]):.4g}")  # lstsq:  final loss=0.4893

# 4. plot
plt.plot(losses_raw, label="raw, lr=1e-6")
plt.plot(losses_scaled, label="scaled, lr=0.1")
plt.yscale("log")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("GD with vs without feature scaling")
plt.legend()
plt.show()

# Without scaling GD was stuck at loss ~6 because the large feature forced a tiny lr,
# so w1 and b barely moved; with scaling it reached the lstsq loss in about 20 iterations,
# because both features have the same range, the bowl is round, and one lr suits every weight.