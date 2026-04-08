# Student Performance Prediction Project

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Step 1: Create Dataset
data = {
    "Study_Hours":[1,2,3,4,5,6,7,8,9,10],
    "Marks":[10,20,30,40,50,60,70,80,90,95]
}

df = pd.DataFrame(data)

print("Dataset")
print(df)

# Step 2: Data Visualization
plt.scatter(df["Study_Hours"], df["Marks"])
plt.title("Study Hours vs Marks")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.show()

# Step 3: Define Input and Output
X = df[["Study_Hours"]]
y = df["Marks"]

# Step 4: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# Step 5: Train Model
model = LinearRegression()
model.fit(X_train,y_train)

# Step 6: Predict
y_pred = model.predict(X_test)

print("\nPredicted Marks:",y_pred)

# Step 7: Evaluate Model
mse = mean_squared_error(y_test,y_pred)
print("Mean Squared Error:",mse)

# Step 8: Predict New Student Marks
hours = float(input("\nEnter study hours: "))
prediction = model.predict([[hours]])

print("Predicted Marks:",prediction[0])