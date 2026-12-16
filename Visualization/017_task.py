import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("aapl_2015_2017.csv")
df["Date"] = pd.to_datetime(df["Date"])
# line graph
plt.plot(df["Date"], df["Close"], label="Close")

df["MA_20"] = df["Close"].rolling(20).mean()
plt.plot(df["Date"], df["MA_20"], label="MA20")
plt.xlabel("Date")
plt.ylabel("Closing Price")

plt.title("AAPL Daily Closing Price")
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# bar chart
df.set_index("Date", inplace=True)
monthly_closing_price = df["Close"].resample("ME").mean()
print(monthly_closing_price)
plt.bar(monthly_closing_price.index, monthly_closing_price.values, width=15)
plt.xlabel("Date")
plt.ylabel("Average Monthly Closing Price")
plt.title("AAPL Average Monthly Closing Price")

plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# scatter plot
df["Return"] = df["Close"].pct_change()
print(df["Return"].head())
plt.scatter(df["Volume"], df["Return"])
plt.xlabel("Volume")
plt.ylabel("Return")
plt.title("Return of AAPL against Volume")

plt.tight_layout()
plt.show()

# histogram
plt.hist(df["Return"], bins=50)
plt.xlabel("Daily Return")
plt.ylabel("Frequency")
plt.title("Distribution of Return")
plt.show()

# boxplot
returns = df["Return"].dropna()
plt.boxplot(returns, tick_labels=["AAPL"])
plt.ylabel("Return")
plt.title("Distribution of Return")
plt.show()

# piechart
df.loc[df["Return"] > 0, "Direction"] = "Up"
df.loc[df["Return"] < 0, "Direction"] = "Down"
df.loc[df["Return"] == 0, "Direction"] = "Flat"

counts = df["Direction"].value_counts()
plt.pie(counts.values, labels=counts.index, autopct="%1.1f%%")
plt.title("AAPL Up / Down / Flat Days")
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(df.index, df["Close"], label="Close")
axes[0, 0].plot(df.index, df["MA_20"], label="MA20")
axes[0, 0].set_xlabel("Date")
axes[0, 0].set_ylabel("Closing Price")
axes[0, 0].set_title("AAPL Daily Closing Price")
axes[0, 0].tick_params(axis="x", rotation=30)
axes[0, 0].legend()

axes[0, 1].bar(monthly_closing_price.index, monthly_closing_price.values, width=15)
axes[0, 1].set_xlabel("Date")
axes[0, 1].set_ylabel("Average Monthly Closing Price")
axes[0, 1].set_title("AAPL Average Monthly Closing Price")
axes[0, 1].tick_params(axis="x", rotation=30)

axes[1, 0].scatter(df["Volume"], df["Return"])
axes[1, 0].set_xlabel("Volume")
axes[1, 0].set_ylabel("Return")
axes[1, 0].set_title("Return of AAPL against Volume")

axes[1, 1].hist(df["Return"], bins=50)
axes[1, 1].set_xlabel("Daily Return")
axes[1, 1].set_ylabel("Frequency")
axes[1, 1].set_title("Distribution of Return")
plt.tight_layout()
plt.show()