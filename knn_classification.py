# Import required libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

# Load the Iris dataset

iris = load_iris()

# Create a DataFrame

df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add the target column

df["Species"] = iris.target

# Display the first five rows

print("First 5 Rows:")
print(df.head())

# Display dataset information

print("\nDataset Information:")
print(df.info())

# Display summary statistics

print("\nSummary Statistics:")
print(df.describe())

# Select features and target

X = df.drop("Species", axis=1)
y = df["Species"]

# Split the dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Normalize the feature values

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Select features and target

X = df.drop("Species", axis=1)
y = df["Species"]

# Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Normalize the data

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Find the best value of K

k_values = range(1, 11)
accuracy_scores = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    accuracy_scores.append(accuracy)

    print(f"K = {k} | Accuracy = {accuracy:.2f}")


    # Plot Accuracy vs K

plt.figure(figsize=(8, 5))

plt.plot(k_values, accuracy_scores, marker="o")

plt.title("Accuracy vs K Value")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.grid(True)

plt.savefig("images/accuracy_vs_k.png")

plt.show()

# Choose the best K

best_k = k_values[accuracy_scores.index(max(accuracy_scores))]

print(f"\nBest K Value: {best_k}")

# Train the final model using the best K

final_model = KNeighborsClassifier(n_neighbors=best_k)

final_model.fit(X_train, y_train)

final_predictions = final_model.predict(X_test)

# Print final accuracy

final_accuracy = accuracy_score(y_test, final_predictions)

print(f"\nFinal Model Accuracy: {final_accuracy:.2f}")



# Create confusion matrix

cm = confusion_matrix(y_test, final_predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

disp.plot(cmap="Blues")

plt.title("Confusion Matrix")

plt.savefig("images/confusion_matrix.png")

plt.show()


# Decision Boundary Visualization

from matplotlib.colors import ListedColormap

# Use only first two features
X_two = df.iloc[:, :2]
y_two = df["Species"]

# Normalize
scaler2 = StandardScaler()
X_two = scaler2.fit_transform(X_two)

# Train-test split
X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X_two,
    y_two,
    test_size=0.2,
    random_state=42
)

# Train model
model2 = KNeighborsClassifier(n_neighbors=best_k)
model2.fit(X_train2, y_train2)

# Create mesh grid
x_min, x_max = X_two[:, 0].min() - 1, X_two[:, 0].max() + 1
y_min, y_max = X_two[:, 1].min() - 1, X_two[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

Z = model2.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8,6))

plt.contourf(
    xx,
    yy,
    Z,
    alpha=0.4,
    cmap=ListedColormap(["#FFAAAA", "#AAFFAA", "#AAAAFF"])
)

plt.scatter(
    X_two[:,0],
    X_two[:,1],
    c=y_two,
    edgecolor="k"
)

plt.title("Decision Boundary (First Two Features)")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")

plt.savefig("images/decision_boundary.png")

plt.show()