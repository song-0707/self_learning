import pandas as pd

data = pd.read_csv("train.csv")
print(data.head())
"""
   PassengerId  Survived  Pclass  ...     Fare Cabin  Embarked
0            1         0       3  ...   7.2500   NaN         S
1            2         1       1  ...  71.2833   C85         C
2            3         1       3  ...   7.9250   NaN         S
3            4         1       1  ...  53.1000  C123         S
4            5         0       3  ...   8.0500   NaN         S
[5 rows x 12 columns]
"""

print(data.info())
"""
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 891 entries, 0 to 890
Data columns (total 12 columns):
 #   Column       Non-Null Count  Dtype  
---  ------       --------------  -----  
 0   PassengerId  891 non-null    int64  
 1   Survived     891 non-null    int64  
 2   Pclass       891 non-null    int64  
 3   Name         891 non-null    object 
 4   Sex          891 non-null    object 
 5   Age          714 non-null    float64
 6   SibSp        891 non-null    int64  
 7   Parch        891 non-null    int64  
 8   Ticket       891 non-null    object 
 9   Fare         891 non-null    float64
 10  Cabin        204 non-null    object 
 11  Embarked     889 non-null    object 
dtypes: float64(2), int64(5), object(5)
memory usage: 83.7+ KB
None
"""
# 891 rows, 12 columns
# columns contain null: Age, Cabin, Embarked
# int64: PassengerId, Survived, Pclass, SibSp, Parch
# object: Name, Sex, Ticket, Cabin, Embarked
# float64: Age, Fare


print(data.describe())
"""
       PassengerId    Survived      Pclass  ...       SibSp       Parch        Fare
count   891.000000  891.000000  891.000000  ...  891.000000  891.000000  891.000000
mean    446.000000    0.383838    2.308642  ...    0.523008    0.381594   32.204208
std     257.353842    0.486592    0.836071  ...    1.102743    0.806057   49.693429
min       1.000000    0.000000    1.000000  ...    0.000000    0.000000    0.000000
25%     223.500000    0.000000    2.000000  ...    0.000000    0.000000    7.910400
50%     446.000000    0.000000    3.000000  ...    0.000000    0.000000   14.454200
75%     668.500000    1.000000    3.000000  ...    1.000000    0.000000   31.000000
max     891.000000    1.000000    3.000000  ...    8.000000    6.000000  512.329200
"""
# first number is mean of Survived = 0.383838.It means that only around 38.38% of passengers survived in this disaster
# second number is min of Fare = 0.00. It means that there exists passenger who did not need to pay for ticket

df = pd.DataFrame({"ID": [1, 2, 3, 4], "Mathematics": [70, 80, 90, 100], "English": [76, 84, 93, 72], "Science": [90, 74, 76, 88]})
print(df)
"""
   ID  Mathematics  English  Science
0   1           70       76       90
1   2           80       84       74
2   3           90       93       76
3   4          100       72       88
"""

print(type(df["Mathematics"]))  # <class 'pandas.core.series.Series'>

# df.to_csv("test_score.csv", index=False)

score = pd.read_csv("test_score.csv")
print(score)
"""
   ID  Mathematics  English  Science
0   1           70       76       90
1   2           80       84       74
2   3           90       93       76
3   4          100       72       88
"""