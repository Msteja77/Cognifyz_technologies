# ==============================
# 1. Import Libraries
# ==============================
import pandas as pd
import matplotlib.pyplot as plt

# For map visualization
import folium


# ==============================
# 2. Load Dataset
# ==============================
df = pd.read_csv("Dataset .csv")


# ==============================
# 3. Data Cleaning
# ==============================
df = df.dropna()


# ==============================
# 4. Basic Info
# ==============================
print("Total Restaurants:", len(df))
print("Cities:", df["City"].nunique())


# ==============================
# 5. Map Visualization
# ==============================

# Create base map (centered around average location)
map_center = [df["Latitude"].mean(), df["Longitude"].mean()]
restaurant_map = folium.Map(location=map_center, zoom_start=5)

# Add points (sample for performance)
for _, row in df.sample(500).iterrows():
    folium.Marker(
        location=[row["Latitude"], row["Longitude"]],
        popup=row["Restaurant Name"]
    ).add_to(restaurant_map)

# Save map
restaurant_map.save("restaurant_map.html")
print("Map saved as restaurant_map.html")


# ==============================
# 6. City-wise Analysis
# ==============================

city_counts = df["City"].value_counts()

print("\nTop Cities by Restaurant Count:\n")
print(city_counts.head(10))


# Plot
plt.figure()
city_counts.head(10).plot(kind='bar')
plt.title("Top 10 Cities by Number of Restaurants")
plt.xlabel("City")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()


# ==============================
# 7. Average Ratings by City
# ==============================
avg_rating_city = df.groupby(
    "City")["Aggregate rating"].mean().sort_values(ascending=False)

print("\nTop Cities by Average Rating:\n")
print(avg_rating_city.head(10))


# ==============================
# 8. Price Analysis by City
# ==============================
avg_price_city = df.groupby(
    "City")["Price range"].mean().sort_values(ascending=False)

print("\nCities with Highest Price Range:\n")
print(avg_price_city.head(10))


# ==============================
# 9. Cuisine Analysis
# ==============================

# Get most common cuisines
top_cuisines = df["Cuisines"].value_counts().head(10)

print("\nTop Cuisines:\n")
print(top_cuisines)


# ==============================
# 10. Insights
# ==============================

print("\n--- Insights ---")
print("1. Some cities have very high restaurant density.")
print("2. High-cost cities usually have higher ratings.")
print("3. Popular cuisines dominate recommendations.")
print("4. Restaurants are clustered in urban regions.")
