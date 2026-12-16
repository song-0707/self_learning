import pandas as pd

df = pd.read_csv("train.csv")

# find null
# print(df.isnull().sum().loc[lambda x: x > 0])

# fill age with median
df["Age"] = df["Age"].fillna(df.groupby(["Pclass", "Sex"])["Age"].transform("median"))
# print(df.isnull().sum())

# fill embarked with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
# print(df.isnull().sum())

# build new column to determine the presence of cabin in data
df["HasCabin"] = df["Cabin"].notnull().astype("int")
df = df.drop("Cabin", axis=1)
# print(df.isnull().sum())

# convert data type of Sex, Embarked, Pclass into category
# because they only have few values within the column
df[["Sex", "Embarked", "Pclass"]] = df[["Sex", "Embarked", "Pclass"]].astype("category")
# print(df.dtypes)

clean = (
	pd.read_csv("train.csv")
	.assign(HasCabin=lambda x: x["Cabin"].notnull().astype("int"),
			Embarked=lambda x: x["Embarked"].fillna(x["Embarked"].mode()[0]),
			Age=lambda x: x["Age"].fillna(x.groupby(["Pclass", "Sex"])["Age"].transform("median")),
			FamilySize=lambda x: x["SibSp"] + x["Parch"] + 1
			)
	.drop("Cabin", axis=1)
	.astype({"Sex": "category", "Embarked": "category", "Pclass": "category"})
	.query("Fare > 0")
)
print(clean.shape)  # (876, 13)
print(clean.isna().sum())
"""
PassengerId    0
Survived       0
Pclass         0
Name           0
Sex            0
Age            0
SibSp          0
Parch          0
Ticket         0
Fare           0
Embarked       0
HasCabin       0
FamilySize     0
dtype: int64
"""
print(df.shape)  # (891, 12)
