import pandas as pd
from sklearn.model_selection import train_test_split
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score,mean_absolute_error
df=pd.read_csv("energydata_complete.csv")
#####################
df["Date"] = pd.to_datetime(df["Date"])
df["Date"] = df["Date"].dt.hour
#######################
df["Average_Temperature"] = df[["T1","T2","T3","T4","T5","T6","T7","T8","T9"]].mean(axis=1)
df["Average_Humidity"] = df[["RH_1","RH_2","RH_3","RH_4","RH_5","RH_6","RH_7","RH_8","RH_9"]].mean(axis=1)

x = df[["Windspeed","Visibility","lights","Date","Average_Temperature", "Average_Humidity"]]
y = df["Appliances"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

"""
###model 1 (linear regression)
model1=LinearRegression()
model1.fit(x_train,y_train)                   
prediction=model1.predict(x_test)
r2_model1=r2_score(y_test,prediction)
mea_model1=mean_absolute_error(y_test,prediction)

print(r2_model1)
print(mea_model1)
"""
###model 2 (random forest )
model2=RandomForestRegressor()
model2.fit(x_train,y_train)

prediction=model2.predict(x_test)
r2_model2=r2_score(y_test,prediction)
mea_model2=mean_absolute_error(y_test,prediction)
print(r2_model2)
print(mea_model2)

windspeed = float(input("Enter the windspeed here: "))

visibility = float(input("Enter the visibility here: "))

lights = float(input("Enter the lights energy consumption here: "))

date = int(input("Enter the hour of the day (0-23): "))

average_Temperature = float(input("Enter the average temperature here: "))

average_Humidity = float(input("Enter the average humidity here: "))


new_house = [[windspeed, visibility, lights, date,
              average_Temperature, average_Humidity]]
#new_prediction_model1=model1.predict(new_house)

new_prediction_model2=model2.predict(new_house)

#print("predicted value =",new_prediction_model1[0])
print("predicted value =",new_prediction_model2[0])