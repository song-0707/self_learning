import pandas as pd

df = pd.read_csv("train.csv")

pivoted = df.pivot_table(index="Sex", columns="Pclass", values="Survived")
print(pivoted)
"""
Pclass     Sex         1         2         3
0       female  0.968085  0.921053  0.500000
1         male  0.368852  0.157407  0.135447
"""

long_table = df.groupby(["Pclass", "Sex"]).agg(num_of_passenger=("Survived", "size")).reset_index()
print(long_table)

"""
   Pclass     Sex  num_of_passenger
0       1  female                94
1       1    male               122
2       2  female                76
3       2    male               108
4       3  female               144
5       3    male               347
"""

wide_table = long_table.pivot(index="Pclass", columns="Sex", values="num_of_passenger").reset_index()
print(wide_table)
"""
Sex  Pclass  female  male
0         1      94   122
1         2      76   108
2         3     144   347
"""

melted = pd.melt(wide_table, id_vars=["Pclass"], var_name="Sex", value_name="num_of_passenger")
print(melted)
"""
   Pclass     Sex  num_of_passenger
0       1  female                94
1       2  female                76
2       3  female               144
3       1    male               122
4       2    male               108
5       3    male               347
"""

print(pivoted.loc["female", 1] / pivoted.loc["male", 1])  # 2.6245862884160753
print(pivoted.loc["female", 2] / pivoted.loc["male", 2])  # 5.851393188854489
print(pivoted.loc["female", 3] / pivoted.loc["male", 3])  # 3.691489361702128
# from the result, the survival rate of female in first class is the highest
# In first class, the survival rate of female is 2.62 times higher than male
# In second class, the survival rate of female is 5.85 times higher than male
# In third class, the survival rate of female is 3.69 times higher than male