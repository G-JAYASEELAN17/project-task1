import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor



df = pd.read_csv("Ecommerce Customers.csv")

print(df.head())
print(df.info())


print(df.isnull().sum())



df = df.drop(["Email", "Address", "Avatar"], axis=1)



X = df.drop("Yearly Amount Spent", axis=1)
y = df["Yearly Amount Spent"]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\n========== Linear Regression ==========")

lr = LinearRegression()

lr.fit(X_train, y_train)

pred1 = lr.predict(X_test)

mse = mean_squared_error(y_test, pred1)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, pred1)
r2 = r2_score(y_test, pred1)

print("MSE :", mse)
print("RMSE:", rmse)
print("MAE :", mae)
print("R2  :", r2)

plt.figure(figsize=(6,6))
plt.scatter(y_test,pred1)
plt.plot([y_test.min(),y_test.max()],
         [y_test.min(),y_test.max()],
         'r--')
plt.xlabel("Actual Spending")
plt.ylabel("Predicted Spending")
plt.title("Linear Regression")
plt.show()


print("\n========== Decision Tree ==========")

dt = DecisionTreeRegressor(random_state=42)

dt.fit(X_train,y_train)

pred2 = dt.predict(X_test)

mse = mean_squared_error(y_test,pred2)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test,pred2)
r2 = r2_score(y_test,pred2)

print("MSE :", mse)
print("RMSE:", rmse)
print("MAE :", mae)
print("R2  :", r2)

plt.figure(figsize=(6,6))
plt.scatter(y_test,pred2)
plt.plot([y_test.min(),y_test.max()],
         [y_test.min(),y_test.max()],
         'r--')
plt.xlabel("Actual Spending")
plt.ylabel("Predicted Spending")
plt.title("Decision Tree")
plt.show()


print("\n========== Random Forest ==========")

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train,y_train)

pred3 = rf.predict(X_test)

mse = mean_squared_error(y_test,pred3)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test,pred3)
r2 = r2_score(y_test,pred3)

print("MSE :", mse)
print("RMSE:", rmse)
print("MAE :", mae)
print("R2  :", r2)

plt.figure(figsize=(6,6))
plt.scatter(y_test,pred3)
plt.plot([y_test.min(),y_test.max()],
         [y_test.min(),y_test.max()],
         'r--')
plt.xlabel("Actual Spending")
plt.ylabel("Predicted Spending")
plt.title("Random Forest")
plt.show()



results = pd.DataFrame({

    "Model":[
        "Linear Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "MSE":[
        mean_squared_error(y_test,pred1),
        mean_squared_error(y_test,pred2),
        mean_squared_error(y_test,pred3)
    ],

    "RMSE":[
        np.sqrt(mean_squared_error(y_test,pred1)),
        np.sqrt(mean_squared_error(y_test,pred2)),
        np.sqrt(mean_squared_error(y_test,pred3))
    ],

    "MAE":[
        mean_absolute_error(y_test,pred1),
        mean_absolute_error(y_test,pred2),
        mean_absolute_error(y_test,pred3)
    ],

    "R2 Score":[
        r2_score(y_test,pred1),
        r2_score(y_test,pred2),
        r2_score(y_test,pred3)
    ]

})

print("\n========== Model Comparison ==========")
print(results)



best = results.loc[results["R2 Score"].idxmax()]

print("\nBest Model")
print(best)