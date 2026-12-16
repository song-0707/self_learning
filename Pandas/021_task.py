import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)

df = pd.read_csv("cleaned_cafe_sale.csv")
df["Transaction Date"] = pd.to_datetime(df["Transaction Date"], errors="coerce")
print(df.shape)  # (9974, 8)
df.info()
"""
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 9974 entries, 0 to 9973
Data columns (total 8 columns):
 #   Column            Non-Null Count  Dtype         
---  ------            --------------  -----         
 0   Transaction ID    9974 non-null   object        
 1   Item              9974 non-null   object        
 2   Quantity          9974 non-null   int64         
 3   Price Per Unit    9974 non-null   float64       
 4   Total Spent       9974 non-null   float64       
 5   Payment Method    9974 non-null   object        
 6   Location          9974 non-null   object        
 7   Transaction Date  9514 non-null   datetime64[ns]
dtypes: datetime64[ns](1), float64(2), int64(1), object(4)
memory usage: 623.5+ KB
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

total_sales = df.groupby("Item").agg(sales=("Quantity", "sum")).sort_values(by="sales", ascending=False)
print(total_sales)
"""
          sales
Item           
Coffee     3904
Salad      3819
Tea        3650
Cookie     3598
Juice      3505
Cake       3468
Sandwich   3429
Smoothie   3336
UNKNOWN    1461
"""

# The coffee has the highest sales, which has achieved quantity of 3904, and exceed sales of salad by 85
# However, the sales of UNKNOWN is 1461, if all these UNKNOWN items are labeled, coffee might not be the bestseller


df["Month"] = df["Transaction Date"].dt.month
month_total_spent = df.groupby("Month").agg(monthly_spend=("Total Spent", "sum")).sort_values(by="monthly_spend", ascending=False)
print(month_total_spent)
"""
       monthly_spend
Month               
6.0           7353.0
10.0          7314.0
1.0           7254.0
3.0           7216.0
4.0           7179.0
12.0          7168.0
8.0           7092.5
11.0          6967.0
5.0           6932.5
7.0           6877.5
9.0           6871.0
2.0           6644.0
"""
print(709 / 6644 * 100)
print(7353 - 6644)
# The highest sale was achieved in June, while the lowest sale was achieved in February
# The sales of this cafe range from 6644 to 7353, with a difference of 709
# which is around 10.67% of the sales in February, considered this difference as large
# but not including the 460 transactions with NaT in Transaction Date
# the transaction with NaT might affect the ranking of monthly spent as the total spent in June and October are different by 39


spending_behaviour = df.groupby("Payment Method").agg(num_transactions=("Payment Method", "size"), avg_spent=("Total Spent", "mean"))
print(spending_behaviour)
"""
                num_transactions  avg_spent
Payment Method                             
Cash                        2254   9.051686
Credit Card                 2268   9.014991
Digital Wallet              2284   8.933888
UNKNOWN                     3168   8.771622
"""
# Based on the known payment methods, the total spent does not seem to affect the payment method: their average spending differs by only 0.12.
# if the amount of total spent affect the payment method, there should be one payment method has significant difference in avg_spent compared to others
# the num_transactions of UNKNOWN is highest, with 3168
# if within this 3168 transactions are mostly one payment method, then perhaps the hypothesis of total spent will affect the payment method is accepted
# from this result, total spent does not seem to affect payment method

print(df["Total Spent"].describe())
"""
count    9974.000000
mean        8.927411
std         6.002644
min         1.000000
25%         4.000000
50%         8.000000
75%        12.000000
max        25.000000
Name: Total Spent, dtype: float64
"""

df["Spend Level"] = pd.cut(df["Total Spent"], bins=[0, 4, 8, 12, 25], labels=["small", "medium", "large", "very large"])
print(df["Spend Level"].value_counts())
"""
Spend Level
small         2916
medium        2723
very large    2288
large         2047
Name: count, dtype: int64
"""

known_payment = df[df["Payment Method"] != "UNKNOWN"]
known_spend_level = pd.crosstab(known_payment["Payment Method"], known_payment["Spend Level"], normalize="index")
print(known_spend_level)
"""
Spend Level        small    medium     large  very large
Payment Method                                          
Cash            0.283052  0.272848  0.204082    0.240018
Credit Card     0.291446  0.263668  0.213404    0.231481
Digital Wallet  0.292907  0.271891  0.202277    0.232925 
"""
# in the category of very large, the difference in percentage between highest and lowest is around 1%
# in the category of small, the difference in percentage between highest and lowest is around 1%
# the distribution of payment method among different spend level is approximately the same
# This agrees with the average-spending result: total spent does not seem to affect the payment method


print(df["Location"].value_counts(normalize=True))
"""
Location
UNKNOWN     0.396230
Takeaway    0.302386
In-store    0.301384
Name: proportion, dtype: float64
"""
# from the result, 30.24% of customers chose to takeaway, 30.14% of customers chose to eat in store, while the locations of 39.62% of customers are unknown
# if the customers with unknown location are belongs to either one of the location, there will be significant difference
# it cannot be concluded that customers prefer to takeaway or eat in store


# bar chart
total_sales = total_sales.reset_index()
sns.barplot(data=total_sales, x="Item", y="sales")
plt.xlabel("Item")
plt.ylabel("Total Quantity Sold")
plt.title("Total Quantity Sold of Each Item")
plt.tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.show()


# line chart
month_total_spent = month_total_spent.sort_index().reset_index()
sns.lineplot(data=month_total_spent, x="Month", y="monthly_spend")
plt.ylabel("Total Spent")
plt.title("Total Spent for Each Month")
plt.ylim(bottom=0)
plt.tight_layout()
plt.show()


known_spend_level.plot(kind="bar")
plt.xlabel("Payment Method")
plt.ylabel("Percentage of Payment Method")
plt.title("Spend Level Distribution by Payment Method")
plt.tick_params(axis="x", rotation=0)
plt.legend(title="Spend Level", bbox_to_anchor=(1, 1), loc="upper left")
plt.tight_layout()
plt.show()

"""
Cafe Sales Analysis Report
Data: cleaned_cafe_sale.csv (9,974 transactions)

Q1. Which item has the highest total quantity sold?
- Coffee sold the most (3,904 units), only 85 more than Salad (3,819).
- 1,461 units are labelled UNKNOWN. If these were labelled,
  Coffee might not be the bestseller.

Q2. Which month has the highest total spent?
- June is highest (7,353) and February is lowest (6,644).
  The gap is 709, about 10.67% of February's sales.
- June leads October (7,314) by only 39, so the ranking is not stable.
- 460 transactions with no date are not included.

Q3. Does the amount spent affect the payment method?
- Based on the known payment methods, it does not seem to.
  Average spending differs by only 0.12 (Cash 9.05, Credit Card 9.01,
  Digital Wallet 8.93).
- Split into 4 spend levels, each payment method has almost the same
  distribution (every level differs by only about 1 percentage point).
- Both methods agree. UNKNOWN (3,168 transactions, about 32%) is excluded.

Q4. Do customers prefer takeaway or eating in store?
- Takeaway 30.24%, In-store 30.14%, UNKNOWN 39.62%.
- Because UNKNOWN is larger than either known group, it cannot be
  concluded which one customers prefer.

Limitation: a large share of UNKNOWN values (Item, Payment Method,
Location) and 460 missing dates limit how firm these conclusions can be.
"""