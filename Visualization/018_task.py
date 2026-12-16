import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("train.csv")

# bar chart
sns.barplot(x=df["Pclass"], y=df["Survived"])
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.title("Survival Rate")
plt.show()
# The survival rate of first class is the highest

# scatter plot
sns.scatterplot(data=df, x="Age", y="Fare", hue="Survived")
plt.xlabel("Age")
plt.ylabel("Fare")
plt.title("Fare Distribution by Age")
plt.show()
# Most of the tickets are below 100 across different age group
# Passengers with Fare > 100 are mostly survivors, while those with Fare < 50 are mostly non-survivors.

# histogram
sns.histplot(data=df, x="Age")
plt.ylabel("Number of Passengers")
plt.title("Distribution of Age")
plt.show()
# The number of passengers from 0 to 5 years old is more than the number of passengers from 5 to 15 years old
# Most of the passengers are between 20 and 35 years old

# head map
data = df.drop("PassengerId", axis=1)
corr = data.corr(numeric_only=True)
sns.heatmap(corr, annot=True)
plt.title("Relationship Between Numeric Features")
plt.tight_layout()
plt.show()
# Pclass has the highest magnitude of coefficient but with negative relation with Survived
# The higher the class number, the lower the survival rate