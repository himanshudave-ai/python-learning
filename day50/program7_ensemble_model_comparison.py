
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import (
    VotingClassifier,
    BaggingClassifier,
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Define ensemble models
models = {
    "Voting Classifier": VotingClassifier(
        estimators=[
            ("lr", LogisticRegression(max_iter=200)),
            ("dt", DecisionTreeClassifier(random_state=42))
        ],
        voting="hard"
    ),

    "Bagging Classifier": BaggingClassifier(
        n_estimators=10,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "AdaBoost": AdaBoostClassifier(
        n_estimators=50,
        random_state=42
    ),

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=100,
        random_state=42
    ),

    "Histogram Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=100,
        random_state=42
    )
}

# Compare models
results = []

print("ENSEMBLE MODEL COMPARISON")
print("-------------------------")

for name, model in models.items():

    # Train model
    model.fit(X_train, y_train)

    # Predict
    predictions = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)

    results.append((name, accuracy))

# Sort results by accuracy
results.sort(key=lambda x: x[1], reverse=True)

print("\nMODEL PERFORMANCE RANKING")

for rank, (name, accuracy) in enumerate(results, start=1):
    print(
        rank,
        name,
        ":",
        round(accuracy * 100, 2),
        "%"
    )

# Best model
best_model = results[0]

print("\nBEST PERFORMING MODEL")
print("Model:", best_model[0])
print("Accuracy:", round(best_model[1] * 100, 2), "%")
