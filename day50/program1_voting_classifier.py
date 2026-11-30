
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.ensemble import VotingClassifier
from sklearn.metrics import accuracy_score

# Load Iris dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Create individual models
model1 = LogisticRegression(max_iter=200)
model2 = DecisionTreeClassifier(random_state=42)
model3 = KNeighborsClassifier(n_neighbors=5)

# Create Voting Classifier
voting_model = VotingClassifier(
    estimators=[
        ("logistic", model1),
        ("decision_tree", model2),
        ("knn", model3)
    ],
    voting="hard"
)

# Train model
voting_model.fit(X_train, y_train)

# Make predictions
predictions = voting_model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("VOTING CLASSIFIER")
print("-----------------")
print("Total Test Samples:", len(y_test))
print("Correct Predictions:", sum(predictions == y_test))
print("Incorrect Predictions:", sum(predictions != y_test))
print("Model Accuracy:", round(accuracy * 100, 2), "%")
