import pandas as pd

data = pd.read_csv("train.csv")

pd.set_option('display.max_columns', None)

info_600 = data[["PassengerId", "Name", "Sex", "Age"]][:600].copy()
print(info_600.shape[0])  # 600

ticket_from_300 = data[["PassengerId", "Pclass", "Fare", "Survived"]].iloc[300:]
print(ticket_from_300.shape[0])  # 591

merge_1 = pd.merge(info_600, ticket_from_300, on="PassengerId", how="inner")  # guess: 591, actual: 300
merge_2 = pd.merge(info_600, ticket_from_300, on="PassengerId", how="left")  # guess: 600, actual: 600
merge_3 = pd.merge(info_600, ticket_from_300, on="PassengerId", how="right")  # guess: 300, actual: 591
merge_4 = pd.merge(info_600, ticket_from_300, on="PassengerId", how="outer")  # guess: 600, actual: 891

print(merge_1.shape[0])  # 300
# only merge the keys present in both dataFrames, only PassengerId from 301 to 600 in the combined DataFrame
print(merge_2.shape[0])  # 600
# merge all keys from the left DataFrame, only 600 rows of data in info_600
print(merge_3.shape[0])  # 591
# merge all keys from the right DataFrame, only 591 rows of data in ticket_from_300
print(merge_4.shape[0])  # 891
# merge all keys from both DataFrames, 600 + 591, 300 overlapped, 1191 - 300 = 891


print(merge_4["Name"].isnull().sum())  # 291
# the data from row 600 to row 891 is from ticket_from_300, this DataFrame does not contain the column "Name", so the values are NaN
print(merge_4["Fare"].isnull().sum())  # 300
# the data from row 0 to row 299 is from info_600, this DataFrame does not contain the column "Fare", so the values are NaN

info_up = info_600[:300]
info_down = info_600[300:]

info_combined = pd.concat([info_up, info_down], axis=0)
print(info_combined.shape)  # (600, 4)

info = info_600.set_index("PassengerId")
ticket = ticket_from_300.set_index("PassengerId")
combination = info.join(ticket, how="inner")
print(combination.shape[0])  # 300

