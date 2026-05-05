# IBM SpaceX Data Science Capstone
import pandas as pd
import numpy as np
import requests
from bs4 import BeautifulSoup
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

print("Collecting SpaceX Data from API...")
url = "https://api.spacexdata.com/v4/launches"
data = requests.get(url).json()
df = pd.json_normalize(data)
df = df[['name','date_utc','success','rocket','launchpad']]
df.dropna(inplace=True)
df['date_utc'] = pd.to_datetime(df['date_utc'])
df['year'] = df['date_utc'].dt.year
df['success'] = df['success'].astype(int)
df.to_csv("spacex_clean.csv",index=False)

conn = sqlite3.connect("spacex.db")
df.to_sql("launches",conn,if_exists="replace")

X = df[['year']]
y = df['success']
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LogisticRegression().fit(X_train,y_train)
rf = RandomForestClassifier().fit(X_train,y_train)
print("Logistic:", accuracy_score(y_test,lr.predict(X_test)))
print("RF:", accuracy_score(y_test,rf.predict(X_test)))
