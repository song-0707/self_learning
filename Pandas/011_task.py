import pandas as pd

data = pd.read_csv("train.csv")

# find null
print(data.isnull().sum().loc[lambda x: x > 0])
"""
Age         177
Cabin       687
Embarked      2
dtype: int64
"""

# fill age with median
data["Age"] = data["Age"].fillna(data.groupby(["Pclass", "Sex"])["Age"].transform("median"))
print(data.isnull().sum())
"""
PassengerId      0
Survived         0
Pclass           0
Name             0
Sex              0
Age              0
SibSp            0
Parch            0
Ticket           0
Fare             0
Cabin          687
Embarked         2
dtype: int64
"""

# fill embarked with mode, build HasCabin column
data["Embarked"] = data["Embarked"].fillna(data["Embarked"].mode()[0])
print(data.isnull().sum())
"""
PassengerId      0
Survived         0
Pclass           0
Name             0
Sex              0
Age              0
SibSp            0
Parch            0
Ticket           0
Fare             0
Cabin          687
Embarked         0
dtype: int64
"""

data["HasCabin"] = data["Cabin"].notnull().astype("int")
data = data.drop("Cabin", axis=1)
print(data.isnull().sum())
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
dtype: int64
"""

# convert data type of Sex, Embarked, Pclass into category
# because they only have few values within the column
data[["Sex", "Embarked", "Pclass"]] = data[["Sex", "Embarked", "Pclass"]].astype("category")
print(data.dtypes)
"""
PassengerId       int64
Survived          int64
Pclass         category
Name             object
Sex            category
Age             float64
SibSp             int64
Parch             int64
Ticket           object
Fare            float64
Embarked       category
HasCabin          int32
dtype: object
"""