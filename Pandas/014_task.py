import pandas as pd

data = pd.read_csv("netflix_titles.csv")
pd.set_option('display.max_columns', None)

# print(data.head())
"""
show_id     type                  title         director  \
0      s1    Movie   Dick Johnson Is Dead  Kirsten Johnson   
1      s2  TV Show          Blood & Water              NaN   
2      s3  TV Show              Ganglands  Julien Leclercq   
3      s4  TV Show  Jailbirds New Orleans              NaN   
4      s5  TV Show           Kota Factory              NaN   

                                                cast        country  \
0                                                NaN  United States   
1  Ama Qamata, Khosi Ngema, Gail Mabalane, Thaban...   South Africa   
2  Sami Bouajila, Tracy Gotoas, Samuel Jouy, Nabi...            NaN   
3                                                NaN            NaN   
4  Mayur More, Jitendra Kumar, Ranjan Raj, Alam K...          India   

           date_added  release_year rating   duration  \
0  September 25, 2021          2020  PG-13     90 min   
1  September 24, 2021          2021  TV-MA  2 Seasons   
2  September 24, 2021          2021  TV-MA   1 Season   
3  September 24, 2021          2021  TV-MA   1 Season   
4  September 24, 2021          2021  TV-MA  2 Seasons   

                                           listed_in  \
0                                      Documentaries   
1    International TV Shows, TV Dramas, TV Mysteries   
2  Crime TV Shows, International TV Shows, TV Act...   
3                             Docuseries, Reality TV   
4  International TV Shows, Romantic TV Shows, TV ...   

                                         description  
0  As her father nears the end of his life, filmm...  
1  After crossing paths at a party, a Cape Town t...  
2  To protect his family from a powerful drug lor...  
3  Feuds, flirtations and toilet talk go down amo...  
4  In a city of coaching centers known to train I...  
"""

"""
show_id: ID of the show
type: type of show
title: title of show
director: director of show
cast: actor of show
country: country of show
date_added: the date added to Netflix
release_year: year of the show released
rating: age rating
duration: duration of show
listed_in: category of the show in Netflix
description: description of show
"""
# print(data.head().info())

# print(data.shape)  # (8807, 12)
# print(data.isnull().sum())
"""
show_id            0
type               0
title              0
director        2634
cast             825
country          831
date_added        10
release_year       0
rating             4
duration           3
listed_in          0
description        0
dtype: int64
"""

# print(data.info())
"""
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 8807 entries, 0 to 8806
Data columns (total 12 columns):
 #   Column        Non-Null Count  Dtype 
---  ------        --------------  ----- 
 0   show_id       8807 non-null   object
 1   type          8807 non-null   object
 2   title         8807 non-null   object
 3   director      6173 non-null   object
 4   cast          7982 non-null   object
 5   country       7976 non-null   object
 6   date_added    8797 non-null   object
 7   release_year  8807 non-null   int64 
 8   rating        8803 non-null   object
 9   duration      8804 non-null   object
 10  listed_in     8807 non-null   object
 11  description   8807 non-null   object
dtypes: int64(1), object(11)
memory usage: 825.8+ KB
None
"""

data["date_added"] = pd.to_datetime(data["date_added"], format="mixed")

dirty = data["duration"].isna()
data.loc[dirty, "duration"] = data.loc[dirty, "rating"]
data.loc[dirty, "rating"] = None

mask = data["type"] == "Movie"
data.loc[mask, "minutes"] = data[mask]["duration"].str.split(' ').str[0].astype("int")

print(data["minutes"].dtype)  # float64
print(data[mask]["minutes"].head())
"""
0      90.0
6      91.0
7     125.0
9     104.0
12    127.0
Name: minutes, dtype: float64
"""

print(data["rating"].isna().sum())  # 7

data["first_country"] = data["country"].str.split(",").str[0]
print(data["first_country"].value_counts().head())
"""
first_country
United States     3211
India             1008
United Kingdom     628
Canada             271
Japan              259
Name: count, dtype: int64
"""
# fill the country will null value by Unknown
data["first_country"] = data["first_country"].fillna("Unknown")
print(data["first_country"].isna().sum())  # 0

# how many shows for each type
print(data.groupby("type").size())
"""
type
Movie      6131
TV Show    2676
dtype: int64
"""
counts = data.groupby("type").size()
print(round(counts["Movie"] / counts["TV Show"], 2))  # 2.29
# movies are 2.29 times more than TV shows

# how many movies more than 2 hours
movie_more_than_2_hrs = (data["minutes"] > 120).sum()
print(movie_more_than_2_hrs)  # 1142
print(round(movie_more_than_2_hrs / data[data["type"] == "Movie"].shape[0]) * 100)  # 18.626651443483937
# 1142 movies is around 18.63% from the movies in this dataset
# it means that for each 50 movies, there are around 9 movies are more than 2 hours

# which country contributes the most to TV-MA rating
tv_ma = data[data["rating"] == "TV-MA"]
print(tv_ma["first_country"].value_counts(normalize=True).head(5))
"""
first_country
United States     0.307452
Unknown           0.086062
India             0.081073
United Kingdom    0.070159
Spain             0.044590
Name: proportion, dtype: float64
"""
# In the TV-MA shows, around 31% is from United States, which is much higher than India (around 8%)

# shows before 2018
num = data[data["release_year"] < 2018].shape[0]
print(num)  # 5085
print(num / data.shape[0] * 100)  # 57.738162825025555
# There are around 57.74% of shows released before 2018

# how many shows added to Netflix per year
print(data["date_added"].dt.year.value_counts().sort_index())
"""
date_added
2008.0       2
2009.0       2
2010.0       1
2011.0      13
2012.0       3
2013.0      11
2014.0      24
2015.0      82
2016.0     429
2017.0    1188
2018.0    1649
2019.0    2016
2020.0    1879
2021.0    1498
Name: count, dtype: int64
"""
per_year = data["date_added"].dt.year.value_counts().sort_index()
print(per_year.loc[2019] / per_year.loc[2016])  # 4.699300699300699

# From the result, the number of shows added to Netflix in 2017, 2018 and 2019 grow very fast
# it grows by around 4.7 times from 2016 to 2019
# however, the years after start to drop, becoming 1879 in 2020 and 1498 in 2021