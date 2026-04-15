# 1. Import Libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score

from sklearn.ensemble import RandomForestRegressor


# 2. Load Dataset
df = pd.read_csv("Dataset .csv")


# 3. Data Cleaning

# Drop irrelevant + leakage columns
df = df.drop(columns=[
    "Restaurant ID", "Restaurant Name", "Address",
    "Locality", "Locality Verbose",
    "Rating color", "Rating text", "Votes"   # IMPORTANT (avoid leakage)
])

# Handle missing values
df = df.dropna()


# 4. Encode Categorical Features
le = LabelEncoder()

for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])


# 5. Split Data
X = df.drop("Aggregate rating", axis=1)
y = df["Aggregate rating"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 6. Train Model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)


# 7. Predictions
y_pred = model.predict(X_test)


# 8. Evaluation
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("MSE:", mse)
print("R2 Score:", r2)


# 9. Feature Importance
importances = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop Features:\n", importances.head(10))
