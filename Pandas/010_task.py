import pandas as pd

data = pd.read_csv("train.csv")

# passengers for each sex
print(data.value_counts("Sex"))
"""
Sex
male      577
female    314
Name: count, dtype: int64
"""

# passengers for each Pclass
print(data.value_counts("Pclass"))
"""
Pclass
3    491
1    216
2    184
Name: count, dtype: int64
"""

# overall survival rate
print(data["Survived"].mean() * 100)  # 38.38383838383838

# survival rate for each sex
survival_rate_by_sex = data.groupby("Sex").agg({"Survived": "mean"})
print(survival_rate_by_sex * 100)
"""
         Survived
Sex              
female  74.203822
male    18.890815
"""

# survival rate for each Pclass
survival_rate_per_pclass = data.groupby("Pclass").agg({"Survived": "mean"})
print(survival_rate_per_pclass * 100)
"""
Pclass           
1       62.962963
2       47.282609
3       24.236253
"""

# survival rate with combination of sex and pclass
survival_rate_per_sex_pclass = data.groupby(["Sex", "Pclass"]).agg({"Survived": "mean"})
print(survival_rate_per_sex_pclass * 100)
"""
                Survived
Sex    Pclass           
female 1       96.808511
       2       92.105263
       3       50.000000
male   1       36.885246
       2       15.740741
       3       13.544669
"""
# The result shows that the survival rate of female passengers in each Pclass is higher than male passengers
# The first class passengers have highest survival rate, then the second class, and third class

# calculate number of passengers, survival rate, average age and average ticket price in each Pclass
res = data.groupby("Pclass").agg(count=("Survived", "size"), survival_rate=("Survived", "mean"), avg_age=("Age", "mean"), avg_fare=("Fare", "mean"))
print(res)
"""
           count  survival_rate    avg_age   avg_fare
Pclass                                               
1       0.629630       0.629630  38.233441  84.154687
2       0.472826       0.472826  29.877630  20.662183
3       0.242363       0.242363  25.140620  13.675550
"""