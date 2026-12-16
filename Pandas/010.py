import pandas as pd

df = pd.DataFrame(
	{"city": ["北京", '西安', '北京', '成都', '西安', '北京', '成都'], "GDP": [1332, 3242, 434, 23, 453, 123, 43],
	 "month": [1, 1, 2, 2, 3, 3, 4]})

grouped_city = df.groupby("city")
for x, res in grouped_city:
	print(res)
"""
  city   GDP  month
0   北京  1332      1
2   北京   434      2
5   北京   123      3
  city  GDP  month
3   成都   23      2
6   成都   43      4
  city   GDP  month
1   西安  3242      1
4   西安   453      3
"""

for x, res in grouped_city:
	print(x)
"""
北京
成都
西安
"""
res = df.groupby('city').agg({"GDP": "sum", 'month': "mean"})
print(res)
"""
       GDP  month
city             
北京    1889    2.0
成都      66    3.0
西安    3695    2.0
"""

data = pd.read_csv("train.csv")
# 1. Single function: apply the SAME function to every selected column
data.groupby("Pclass")[["Survived", "Fare"]].agg("mean")

# 2. List: apply SEVERAL functions to one column (one result column per function)
data.groupby("Pclass")["Fare"].agg(["mean", "max"])

# 3. Dict: apply a DIFFERENT function to each column -> {column: function}
data.groupby("Pclass").agg({"Survived": "mean", "Fare": "max"})

# 4. Named aggregation: choose your own result column names
#    new_name=(source_column, function); the same column can be used more than once
data.groupby("Pclass").agg(
    count=("Survived", "size"),
    survival_rate=("Survived", "mean"),
    avg_age=("Age", "mean"),
    avg_fare=("Fare", "mean"),
)

# Note: function names in quotes must be pandas methods ("mean", "max", "size", "count"...),
#       Python built-ins like "len" don't work as strings.