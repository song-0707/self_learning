import pandas as pd

data = pd.read_csv("train.csv")
print(data.iloc[:5, :3])
"""
   PassengerId  Survived  Pclass
0            1         0       3
1            2         1       1
2            3         1       3
3            4         1       1
4            5         0       3
"""

print(data.loc[:9, ["Name", "Age"]])
"""
                                                Name   Age
0                            Braund, Mr. Owen Harris  22.0
1  Cumings, Mrs. John Bradley (Florence Briggs Th...  38.0
2                             Heikkinen, Miss. Laina  26.0
3       Futrelle, Mrs. Jacques Heath (Lily May Peel)  35.0
4                           Allen, Mr. William Henry  35.0
5                                   Moran, Mr. James   NaN
6                            McCarthy, Mr. Timothy J  54.0
7                     Palsson, Master. Gosta Leonard   2.0
8  Johnson, Mrs. Oscar W (Elisabeth Vilhelmina Berg)  27.0
9                Nasser, Mrs. Nicholas (Adele Achem)  14.0
"""


print(len(data[(data["Age"] >= 30) & (data["Sex"] == "female")]))  # 114

first_class_survival = len(data[(data["Pclass"] == 1) & (data["Survived"] == 1)])
print(f"There are {first_class_survival} of first class passengers survived")  # There are 136 of first class passengers survived

print(first_class_survival / len(data[data["Pclass"] == 1]) * 100)  # 62.96296296296296


passengers_S_C = data[data["Embarked"].isin(["S", "C"])]
print(len(passengers_S_C))  # 812

passengers_not_S = data[~(data["Embarked"].isin(["S"]))]
print(len(passengers_not_S))  # 247
