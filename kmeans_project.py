import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Load dataset
data = pd.read_csv("canteen_food_data.csv")

# Select features
X = data[['Price','Orders','Rating']]

# -------- Elbow Method --------
wcss = []

for i in range(1,11):
    kmeans = KMeans(n_clusters=i)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1,11), wcss)
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method")
plt.show()

# -------- Apply KMeans --------
kmeans = KMeans(n_clusters=3)

data['Cluster'] = kmeans.fit_predict(X)

print(data)

# -------- Visualization --------
plt.scatter(data['Price'], data['Orders'], c=data['Cluster'], cmap='viridis')

plt.xlabel("Price of Food")
plt.ylabel("Number of Orders")
plt.title("Food Demand Clustering using K-Means")

plt.show()