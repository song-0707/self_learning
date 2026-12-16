import pandas as pd
import numpy as np

df = pd.read_csv("dirty_cafe_sales.csv")

df.info()
print(df.head())
"""
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 10000 entries, 0 to 9999
Data columns (total 8 columns):
 #   Column            Non-Null Count  Dtype 
---  ------            --------------  ----- 
 0   Transaction ID    10000 non-null  object
 1   Item              9667 non-null   object
 2   Quantity          9862 non-null   object
 3   Price Per Unit    9821 non-null   object
 4   Total Spent       9827 non-null   object
 5   Payment Method    7421 non-null   object
 6   Location          6735 non-null   object
 7   Transaction Date  9841 non-null   object
dtypes: object(8)
memory usage: 625.1+ KB
None
"""

print(df.isna().sum())
"""
Transaction ID         0
Item                 333
Quantity             138
Price Per Unit       179
Total Spent          173
Payment Method      2579
Location            3265
Transaction Date     159
dtype: int64
"""

print(df.duplicated().sum())  # 0

print(df["Item"].unique())
"""
['Coffee' 'Cake' 'Cookie' 'Salad' 'Smoothie' 'UNKNOWN' 'Sandwich' nan
 'ERROR' 'Juice' 'Tea']
"""
print(df["Payment Method"].unique())  # ['Credit Card' 'Cash' 'UNKNOWN' 'Digital Wallet' 'ERROR' nan]
print(df["Location"].unique())  # ['Takeaway' 'In-store' 'UNKNOWN' nan 'ERROR']

df = df.replace(["UNKNOWN", "ERROR"], np.nan)
print(df.isna().sum())
"""
Transaction ID         0
Item                 969
Quantity             479
Price Per Unit       533
Total Spent          502
Payment Method      3178
Location            3961
Transaction Date     460
dtype: int64
"""

df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
df["Price Per Unit"] = pd.to_numeric(df["Price Per Unit"], errors="coerce")
df["Total Spent"] = pd.to_numeric(df["Total Spent"], errors="coerce")
print(df.dtypes)
"""
Transaction ID       object
Item                 object
Quantity            float64
Price Per Unit      float64
Total Spent         float64
Payment Method       object
Location             object
Transaction Date     object
dtype: object
"""
# fill NaN in Total Spent
print(df["Total Spent"].isna().sum())  # 502
df["Total Spent"] = df["Total Spent"].fillna(df["Quantity"] * df["Price Per Unit"])
print(df["Total Spent"].isna().sum())  # 40

print((df["Total Spent"].isna() & (df["Quantity"].isna() | df["Price Per Unit"].isna())).sum())  # 40
# The NaN in Total Spent is due to Nan in either Quantity or Price Per Unit


# fill NaN in Quantity
print(df["Quantity"].isna().sum())  # 479
df["Quantity"] = df["Quantity"].fillna(df["Total Spent"] / df["Price Per Unit"])
print(df["Quantity"].isna().sum())  # 38


# fill NaN in Price Per Unit
print(df["Price Per Unit"].isna().sum())  # 533
df["Price Per Unit"] = df["Price Per Unit"].fillna(df["Total Spent"] / df["Quantity"])
print(df["Price Per Unit"].isna().sum())  # 38

item_list = df[df["Price Per Unit"].notna()].groupby("Item")["Price Per Unit"].unique()
item_to_price = {}
for key, value in item_list.items():
	item_to_price[key] = value[0]
print(item_to_price)  # {'Cake': 3.0, 'Coffee': 2.0, 'Cookie': 1.0, 'Juice': 3.0, 'Salad': 5.0, 'Sandwich': 4.0, 'Smoothie': 4.0, 'Tea': 1.5}


# fill NaN in Price Per Unit
print(df["Price Per Unit"].isna().sum())  # 38
df["Price Per Unit"] = df["Price Per Unit"].fillna(df["Item"].map(item_to_price))
print(df["Price Per Unit"].isna().sum())  # 6
print((df["Price Per Unit"].isna() & df["Item"].isna()).sum())  # 6


# fill NaN in Total Spent and Quantity
print(df["Total Spent"].isna().sum())  # 40
print(df["Quantity"].isna().sum())  # 38
df["Total Spent"] = df["Total Spent"].fillna(df["Quantity"] * df["Price Per Unit"])
df["Quantity"] = df["Quantity"].fillna(df["Total Spent"] / df["Price Per Unit"])
print(df["Total Spent"].isna().sum())  # 23
print(df["Quantity"].isna().sum())  # 23


# fill NaN in Item
print(df["Item"].isna().sum())  # 969
price_to_item = {2.0: 'Coffee', 1.0: 'Cookie', 5.0: 'Salad', 1.5: 'Tea'}
df["Item"] = df["Item"].fillna(df["Price Per Unit"].map(price_to_item))
print(df["Item"].isna().sum())  # 480

print(df.shape)  # (10000, 8)
df = df.dropna(subset=["Quantity", "Total Spent"])
print(df.shape)  # (9974, 8)

df = df.fillna({"Item": "UNKNOWN", "Payment Method": "UNKNOWN", "Location": "UNKNOWN"})
print(df.isna().sum())
"""
Transaction ID        0
Item                  0
Quantity              0
Price Per Unit        0
Total Spent           0
Payment Method        0
Location              0
Transaction Date    460
dtype: int64
"""
print(df.shape)  # (9974, 8)

df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
print(df.dtypes)
df = df.astype({"Quantity": int})
print(df.dtypes)
"""
Transaction ID              object
Item                        object
Quantity                     int32
Price Per Unit             float64
Total Spent                float64
Payment Method              object
Location                    object
Transaction Date    datetime64[ns]
dtype: object
"""
print(df.isna().sum())
"""
Transaction ID        0
Item                  0
Quantity              0
Price Per Unit        0
Total Spent           0
Payment Method        0
Location              0
Transaction Date    460
dtype: int64
"""


print(df["Payment Method"].value_counts())
"""
Payment Method
UNKNOWN           3168
Digital Wallet    2284
Credit Card       2268
Cash              2254
Name: count, dtype: int64
"""

df.to_csv("cleaned_cafe_sale.csv", index=False)