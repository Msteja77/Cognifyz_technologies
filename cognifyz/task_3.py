# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

from sklearn.ensemble import RandomForestClassifier


# ==============================
# 2. Load Dataset
# ==============================
df = pd.read_csv("Dataset .csv")


# ==============================
# 3. Data Cleaning
# ==============================
df = df.drop(columns=[
    "Restaurant ID", "Restaurant Name", "Address",
    "Locality", "Locality Verbose"
], errors='ignore')

df = df.dropna()


# ==============================
# 4. Target Processing
# ==============================

# Take only primary cuisine
df["Primary Cuisine"] = df["Cuisines"].apply(lambda x: x.split(",")[0].strip())

# Drop original column
df = df.drop("Cuisines", axis=1)


# ==============================
# 5. Encode Categorical Data
# ==============================
le_dict = {}

for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le


# ==============================
# 6. Split Features & Target
# ==============================
X = df.drop("Primary Cuisine", axis=1)
y = df["Primary Cuisine"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ==============================
# 7. Train Model
# ==============================
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    random_state=42
)

model.fit(X_train, y_train)


# ==============================
# 8. Predictions
# ==============================
y_pred = model.predict(X_test)


# ==============================
# 9. Evaluation
# ==============================
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# ==============================
# 10. Feature Importance
# ==============================
importances = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop Features:\n", importances.head(10))
