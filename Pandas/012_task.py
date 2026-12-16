import pandas as pd

data = pd.read_csv("train.csv")

print(data["Name"].head(5))
"""
0                              Braund, Mr. Owen Harris
1    Cumings, Mrs. John Bradley (Florence Briggs Th...
2                               Heikkinen, Miss. Laina
3         Futrelle, Mrs. Jacques Heath (Lily May Peel)
4                             Allen, Mr. William Henry
Name: Name, dtype: object
"""

data["Title"] = data["Name"].str.split(", ").str[1].str.split(".").str[0]

print(data["Title"].value_counts())
"""
Title
Mr              517
Miss            182
Mrs             125
Master           40
Dr                7
Rev               6
Mlle              2
Major             2
Col               2
the Countess      1
Capt              1
Ms                1
Sir               1
Lady              1
Mme               1
Don               1
Jonkheer          1
Name: count, dtype: int64
"""

data["Title"] = data["Title"].replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
print(data["Title"].value_counts())
"""
Title
Mr              517
Miss            185
Mrs             126
Master           40
Dr                7
Rev               6
Major             2
Col               2
Don               1
Lady              1
Sir               1
Capt              1
the Countess      1
Jonkheer          1
Name: count, dtype: int64
"""

title_counts = data["Title"].value_counts()
rare_index = title_counts[title_counts < 10].index
data["Title"] = data["Title"].replace(rare_index, "Rare")
print(data["Title"].value_counts())
"""
Title
Mr        517
Miss      185
Mrs       126
Master     40
Rare       23
Name: count, dtype: int64
"""

title_count_survival_rate = data.groupby("Title").agg(survival_rate=("Survived", "mean"), count=("Survived", "size"))
print(title_count_survival_rate.sort_values(by="survival_rate", ascending=False))
"""
        survival_rate  count
Title                       
Mrs          0.793651    126
Miss         0.702703    185
Master       0.575000     40
Rare         0.347826     23
Mr           0.156673    517
"""