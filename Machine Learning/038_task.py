import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

train = pd.read_csv(r"C:\numpy_pandas_learning\Machine Learning\train.csv")
test = pd.read_csv(r"C:\numpy_pandas_learning\Machine Learning\test.csv")

print(train.shape)  # (1460, 81)
print(test.shape)  # (1459, 80)

print(train["SalePrice"].describe())
"""
count      1460.000000
mean     180921.195890
std       79442.502883
min       34900.000000
25%      129975.000000
50%      163000.000000
75%      214000.000000
max      755000.000000
Name: SalePrice, dtype: float64
"""

FEATURES = ['OverallQual', 'GrLivArea', 'GarageCars', 'TotalBsmtSF', 'FullBath', 'YearBuilt']

print(train[FEATURES].isnull().sum())
"""
OverallQual    0
GrLivArea      0
GarageCars     0
TotalBsmtSF    0
FullBath       0
YearBuilt      0
dtype: int64
"""
print(test[FEATURES].isnull().sum())
"""
OverallQual    0
GrLivArea      0
GarageCars     1
TotalBsmtSF    1
FullBath       0
YearBuilt      0
dtype: int64
"""

test[FEATURES] = test[FEATURES].fillna(train[FEATURES].median())

X_train = train[FEATURES]
X_test = test[FEATURES]
print(X_train.shape)  # (1460, 6)
print(X_test.shape)  # (1459, 6)

y = np.log1p(train["SalePrice"])
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y, test_size=0.2, random_state=0)
model = LinearRegression()
model.fit(X_tr, y_tr)

y_hat_tr = model.predict(X_tr)
y_hat_val = model.predict(X_val)
tr_RMSE = np.sqrt(mean_squared_error(y_tr, y_hat_tr))
val_RMSE = np.sqrt(mean_squared_error(y_val, y_hat_val))
print(f"Train RMSE: {tr_RMSE:.4f}")  # Train RMSE: 0.1708
print(f"Val RMSE: {val_RMSE:.4f}")  # Val RMSE: 0.1828

model_2 = LinearRegression()
model_2.fit(X_train, y)
y_hat_test = model_2.predict(X_test)
y_hat_test = np.expm1(y_hat_test)
df = pd.DataFrame(
    {
        "Id": test["Id"],
        "SalePrice": y_hat_test
    }
)
print(df.shape)  # (1459, 2)
print(df.head())
"""
     Id      SalePrice
0  1461  114680.730760
1  1462  148204.681882
2  1463  163050.198788
3  1464  180039.090072
4  1465  210405.525702
"""
df.to_csv("submission.csv", index=False)  # score: 0.17140