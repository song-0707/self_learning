import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt


# generate data
rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 30)
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 30)

# split data
x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.3, random_state=0)
print(x_train.shape, x_val.shape, y_train.shape, y_val.shape)  # (21,) (9,) (21,) (9,)

# plot the chart of model with different complexity (degree)
plt.scatter(x_train, y_train, label="train")
plt.scatter(x_val, y_val, label="val")
x_grid = np.linspace(0, 1, 200)

for deg in [1, 3, 15]:
    coeffs = np.polyfit(x_train, y_train, deg=deg)
    y_hat_train = np.polyval(coeffs, x_train)
    train_MSE = mean_squared_error(y_train, y_hat_train)
    y_hat_val = np.polyval(coeffs, x_val)
    val_MSE = mean_squared_error(y_val, y_hat_val)
    print(f"degree {deg} train MSE {train_MSE:.4f} val MSE {val_MSE:.4f}")
    y_grid = np.polyval(coeffs, x_grid)
    plt.plot(x_grid, y_grid, label=f"degree {deg}")
"""
degree 1 train MSE 0.2716 val MSE 0.4428
degree 3 train MSE 0.0369 val MSE 0.1451
degree 15 train MSE 0.0028 val MSE 2852.2245
"""

plt.ylim(-2, 2)
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Polynomial fits: degree 1 / 3 / 15")
plt.legend()
plt.show()

train_MSE_list = []
val_MSE_list = []
for deg in range(1, 16):
    coeffs = np.polyfit(x_train, y_train, deg=deg)
    y_hat_train = np.polyval(coeffs, x_train)
    train_MSE = mean_squared_error(y_train, y_hat_train)
    train_MSE_list.append(train_MSE)
    y_hat_val = np.polyval(coeffs, x_val)
    val_MSE = mean_squared_error(y_val, y_hat_val)
    val_MSE_list.append(val_MSE)
smallest_val_MSE_idx = np.argmin(val_MSE_list)
print(f"best degree: {smallest_val_MSE_idx + 1} | val MSE: {val_MSE_list[smallest_val_MSE_idx]:.4f}")
# best degree: 7 | val MSE: 0.0441
degrees = list(range(1, 16))
plt.plot(degrees, train_MSE_list, marker="o", label="train")
plt.plot(degrees, val_MSE_list, marker="o", label="val")
plt.yscale("log")
plt.xlabel("degree")
plt.ylabel("MSE")
plt.title("Train MSE and Val MSE with different degree")
plt.legend()
plt.show()

def mse_by_degree(x_train, y_train, x_val, y_val):
    train_MSE_list = []
    val_MSE_list = []
    for deg in range(1, 16):
        coeffs = np.polyfit(x_train, y_train, deg=deg)
        y_hat_train = np.polyval(coeffs, x_train)
        train_MSE = mean_squared_error(y_train, y_hat_train)
        train_MSE_list.append(train_MSE)
        y_hat_val = np.polyval(coeffs, x_val)
        val_MSE = mean_squared_error(y_val, y_hat_val)
        val_MSE_list.append(val_MSE)
    return train_MSE_list, val_MSE_list

train_MSE_list_30, val_MSE_list_30 = mse_by_degree(x_train, y_train, x_val, y_val)
smallest_val_MSE_idx = np.argmin(val_MSE_list_30)
print(f"30 points | best degree: {smallest_val_MSE_idx + 1} | degree 15 val MSE: {val_MSE_list_30[-1]:.4f}")
plt.plot(degrees, val_MSE_list_30, marker="o", label="30 points")

rng = np.random.default_rng(0)
x = rng.uniform(0, 1, 300)
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, 300)
x_train, x_val, y_train, y_val = train_test_split(x, y, test_size=0.3, random_state=0)
train_MSE_list_300, val_MSE_list_300 = mse_by_degree(x_train, y_train, x_val, y_val)
smallest_val_MSE_idx = np.argmin(val_MSE_list_300)
print(f"300 points | best degree: {smallest_val_MSE_idx + 1} | degree 15 val MSE: {val_MSE_list_300[-1]:.4f}")
"""
30 points | best degree: 7 | degree 15 val MSE: 2852.2245
300 points | best degree: 5 | degree 15 val MSE: 0.0491
"""
plt.plot(degrees, val_MSE_list_300, marker="o", label="300 points")
plt.yscale("log")
plt.xlabel("degree")
plt.ylabel("MSE")
plt.title("Val MSE: 30 vs 300 points")
plt.legend()
plt.show()
# With 300 points, degree 15 val MSE goes from 2852.2245 to 0.0491, because more data reduce the risk of overfitting of model.
