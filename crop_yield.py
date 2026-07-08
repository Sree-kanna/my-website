import pandas as pd
df = pd.read_csv("crop_yield.csv")
print(df.head())
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
df['Crop'] = le.fit_transform(df['Crop'])
print("Encoding Done")
from sklearn.model_selection import train_test_split
x = df[['Crop', 'Rainfall_mm', 'Temperature_Celsius']]
y = df['Yield_tons_per_hectare']
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)
print("Split Done")
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor(
    n_estimators=2,
    max_depth=2
)
print("Model Created")
model.fit(x_train, y_train)
print("Training Done")
y_pred=model.predict(x_test)
import pickle
with open("model.pkl1", "wb") as f:
    pickle.dump(model, f)
print("Model Saved Successfully")
import pickle

with open("crop_encoder.pkl", "wb") as f:
    pickle.dump(le, f)
print("encoder saved successfully")
from sklearn.metrics import mean_absolute_error,mean_squared_error,root_mean_squared_error,r2_score
mse=mean_squared_error(y_test,y_pred)
rmse=mse ** 0.5
print("mean_absolute_error:",mean_absolute_error(y_test,y_pred))
print("mean_squared_error:",mean_squared_error(y_test,y_pred))
print("r2_score:",r2_score(y_test,y_pred))
print("root_mean_squared_error:",rmse)