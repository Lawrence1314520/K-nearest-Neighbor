import numpy as np
from sklearn.model_selection import train_test_split
from KNN import KNN
from utils import load_automobile_data, normalize

X, y, _ = load_automobile_data("data/Automobile_data.csv")

X = normalize(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = KNN(k=10)
model.fit(X_train, y_train)

predictions, neighbors = model.predict(X_test)
accuracy = np.mean(predictions == y_test)

for i in range(len(X_test)):
    if predictions[i]!=y_test[i]:
        print(f"\nWrong sample {i}")
        print(f"Prediction: {predictions[i]}")
        print(f"True: {y_test[i]}")

        idx,labels,distances=neighbors[i]

        for j in range(model.k):
            print(
                f"{j+1}: "
                f"Train index={idx[j]},"
                f"Label={labels[j]},"
                f"Distances={distances[j]:.3f}"
            )

print(f"Accuracy: {accuracy:.4f}")