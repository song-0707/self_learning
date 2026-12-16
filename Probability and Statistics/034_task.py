import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, 100)
y = 3 * x + 2 + rng.normal(0, 2, 100)
plt.scatter(x, y)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Data")
plt.show()

print(x.shape, y.shape)  # (100,) (100,)

def predict(x, w, b):
    return w * x + b

def mse(y_pred, y):
    return np.mean((y_pred - y) ** 2)

def gradients(x, y, w, b):
    error = predict(x, w, b) - y
    dw = np.mean(2 * error * x)
    db = np.mean(2 * error)
    return dw, db

dw, db = gradients(x, y, 0, 0)
print(f"dw: {dw}")  # dw: -255.21085477037212
h = 1e-5
loss_up = mse(predict(x, 0 + h, 0), y)
loss_down = mse(predict(x, 0 - h, 0), y)
num_dw = (loss_up - loss_down) / (2 * h)
print(f"num_dw: {num_dw}")  # num_dw: -255.21085476611913

print(f"db: {db}")  # db: -36.5809177166774
loss_up = mse(predict(x, 0, 0 + h), y)
loss_down = mse(predict(x, 0, 0 - h), y)
num_db = (loss_up - loss_down) / (2 * h)
print(f"num_db: {num_db}")  # num_db: -36.58091771683303

print(mse(predict(x, 0, 0), y))  # 419.54826949729403
print(mse(predict(x, 3, 2), y))  # 3.7915354025916868

w, b, lr = 0, 0, 0.01
losses = []
for i in range(1000):
    dw, db = gradients(x, y, w, b)
    w = w - lr * dw
    b = b - lr * db
    losses.append(mse(predict(x, w, b), y))

print(f"w: {w}, b: {b}, loss: {losses[-1]}")  # w: 2.9760219116976523, b: 1.969659036379464, loss: 3.7602616814985965
plt.plot(losses)
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.title("Loss in 1000 Iteration")
plt.show()


plt.scatter(x, y, label="data")
y_line = w * x + b
plt.plot(x, y_line, label="fitted line")
plt.title("Distribution of Data and Fitted Line")
plt.legend()
plt.show()

slope, intercept = np.polyfit(x, y, 1)
print(f"w: {w:.3f}, slope: {slope:.3f}")  # w: 2.976, slope: 2.974
print(f"b: {b:.3f}, intercept: {intercept:.3f}")  # b: 1.970, intercept: 1.985
# Gradient descent found w = 2.976 and b = 1.970. np.polyfit found 2.974 and 1.985. The true values were 3 and 2, so the difference comes from noise.