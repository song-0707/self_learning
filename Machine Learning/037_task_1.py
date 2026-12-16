import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# define function
# prediction
def predict(x, w, b):
    return w * x + b

# gradient
def gradients(x, y, w, b):
    error = predict(x, w, b) - y
    dw = np.mean(2 * error * x)
    db = np.mean(2 * error)
    return dw, db

# generate data
rng = np.random.default_rng(0)
x_data = rng.uniform(0, 10, 100)
y_data = 3 * x_data + 2 + rng.normal(0, 2, 100)

# change x into 2D
# sklearn requires feature matrix in the shape (number of samples, number of features)
X = x_data.reshape(-1, 1)

# train model
model = LinearRegression()

# determine the differences between sklearn, polyfit and gradient descent
model.fit(X, y_data)
print(f"sklearn: w = {model.coef_[0]:.4f}, b = {model.intercept_:.4f}")
slope, intercept = np.polyfit(x_data, y_data, deg=1)
print(f"polyfit: w = {slope:.4f}, b = {intercept:.4f}")

path_w, path_b = np.zeros(1001), np.zeros(1001)
lr = 0.01
for i in range(1000):
    dw, db = gradients(x_data, y_data, path_w[i], path_b[i])
    path_w[i + 1] = path_w[i] - lr * dw
    path_b[i + 1] = path_b[i] - lr * db
print(f"GD     : w = {path_w[-1]:.4f}, b = {path_b[-1]:.4f}", end="\n\n")
"""
sklearn: w = 2.9739, b = 1.9851
polyfit: w = 2.9739, b = 1.9851
GD     : w = 2.9760, b = 1.9697
"""

# print shape of data
print(f"Shape of x_data: {x_data.shape}")
print(f"Shape of y_data: {y_data.shape}")
print(f"Shape of X: {X.shape}")
"""
Shape of x_data: (100,)
Shape of y_data: (100,)
Shape of X: (100, 1)
"""


# train test split
X_train, X_val, y_train, y_val = train_test_split(X, y_data, test_size=0.2, random_state=0)
print(X_train.shape, X_val.shape, y_train.shape, y_val.shape, end="\n\n")  # (80, 1) (20, 1) (80,) (20,)

# model training
model_2 = LinearRegression()
model_2.fit(X_train, y_train)
print("Train Test Split")
print(f"w: {model_2.coef_[0]:.4f}, b: {model_2.intercept_:.4f}", end="\n\n")
"""
Train Test Split
w: 2.9666, b: 2.1423
"""

y_hat_train = model_2.predict(X_train)
y_hat_val = model_2.predict(X_val)
train_MSE = mean_squared_error(y_train, y_hat_train)
val_MSE = mean_squared_error(y_val, y_hat_val)
print(f"train MSE: {train_MSE:.4f}")
print(f"val MSE : {val_MSE:.4f}")
"""
train MSE: 4.0822
test MSE : 2.5432
"""

# generate data
rng = np.random.default_rng(0)
X = rng.normal(0, 1, size=(200, 3))
noise = rng.normal(0, 1, 200)
true_w = [2, -1, 0.5]
true_b = 4
y = X @ true_w + true_b + noise

# model training
model_3 = LinearRegression()
model_3.fit(X, y)
print(model_3.coef_.shape)  # (3,)
print(f"sklearn: w = {np.round(model_3.coef_, 4)}, b = {model_3.intercept_:.4f}")

def predict_multi(w, x, b):
    return x @ w + b

def gradients_multi(x, y, w, b):
    error = predict_multi(w, x, b) - y
    dw = (2 / x.shape[0]) * x.T @ error
    db = np.mean(2 * error)
    return dw, db

w = np.zeros(3)
b = 0
lr = 0.1
for i in range(1000):
    dw, db = gradients_multi(X, y, w, b)
    w = w - lr * dw
    b = b - lr * db

print(f"GD     : w = {np.round(w, 4)}, b = {b:.4f}", end="\n\n")
"""
sklearn: w = [ 1.91   -1.0962  0.553 ], b = 3.9639
GD     : w = [ 1.91   -1.0962  0.553 ], b = 3.9639
"""

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=0)
model_4 = LinearRegression()
model_4.fit(X_train, y_train)
print("Train Test Split of Multiple Features")
print(f"w: {np.round(model_4.coef_, 4)}, b: {model_4.intercept_:.4f}")
"""
Train Test Split of Multiple Features
w: [ 1.9582 -1.0749  0.618 ], b: 3.9753
"""

y_hat_train = model_4.predict(X_train)
y_hat_val = model_4.predict(X_val)
train_MSE = mean_squared_error(y_train, y_hat_train)
val_MSE = mean_squared_error(y_val, y_hat_val)
print(f"train MSE: {train_MSE:.4f}")
print(f"val MSE : {val_MSE:.4f}")
"""
train MSE: 1.0123
val MSE : 0.9825
"""
