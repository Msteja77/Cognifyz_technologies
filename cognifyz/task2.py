# ==============================
# 1. Import Libraries
# ==============================
from scipy.sparse import hstack
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer


# ==============================
# 2. Load Dataset
# ==============================
df = pd.read_csv("Dataset .csv")


# ==============================
# 3. Data Cleaning
# ==============================
df = df.drop(columns=[
    "Restaurant ID", "Address", "Locality", "Locality Verbose"
], errors='ignore')

df = df.dropna()


# ==============================
# 4. Feature Engineering
# ==============================

# Normalize cuisines text
df["Cuisines"] = df["Cuisines"].str.lower()

# Vectorize cuisines (important improvement)
cv = CountVectorizer()
cuisine_matrix = cv.fit_transform(df["Cuisines"])


# ==============================
# 5. Numerical Features
# ==============================
num_features = df[[
    "Average Cost for two",
    "Price range",
    "Latitude",
    "Longitude"
]]

scaler = StandardScaler()
num_scaled = scaler.fit_transform(num_features)


# ==============================
# 6. Combine Features
# ==============================

combined_features = hstack([cuisine_matrix, num_scaled])


# ==============================
# 7. Similarity Matrix
# ==============================
similarity_matrix = cosine_similarity(combined_features)


# ==============================
# 8. Recommendation Function
# ==============================
def recommend_restaurants(preferred_cuisine, price_range, top_n=5):

    preferred_cuisine = preferred_cuisine.lower()

    # Check if cuisine exists
    if preferred_cuisine not in " ".join(df["Cuisines"]):
        print("⚠️ Cuisine not found in dataset")
        return None

    # Create user cuisine vector
    user_cuisine_vec = cv.transform([preferred_cuisine])

    # Create user numeric vector
    user_num = np.array([[
        df["Average Cost for two"].mean(),
        price_range,
        df["Latitude"].mean(),
        df["Longitude"].mean()
    ]])

    user_num_scaled = scaler.transform(user_num)

    # Combine user features
    user_vector = hstack([user_cuisine_vec, user_num_scaled])

    # Compute similarity
    similarity_scores = cosine_similarity(user_vector, combined_features)[0]

    # Get top recommendations
    top_indices = similarity_scores.argsort()[-top_n:][::-1]

    results = df.iloc[top_indices][[
        "Restaurant Name", "City", "Cuisines",
        "Average Cost for two", "Price range", "Aggregate rating"
    ]]

    return results


# ==============================
# 9. Test the System
# ==============================
if __name__ == "__main__":

    recommendations = recommend_restaurants(
        preferred_cuisine="North Indian",
        price_range=2,
        top_n=5
    )

    print("\n🍽️ Recommended Restaurants:\n")
    print(recommendations)
