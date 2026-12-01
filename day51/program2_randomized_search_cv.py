
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from scipy.stats import randint

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Create model
model = RandomForestClassifier(random_state=42)

# Define parameter distributions
param_dist = {
    "n_estimators": randint(50, 201),
    "max_depth": [None, 3, 5, 10, 15],
    "min_samples_split": randint(2, 11),
    "min_samples_leaf": randint(1, 5)
}

# Apply RandomizedSearchCV
random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=20,
    cv=5,
    scoring="accuracy",
    random_state=42,
    n_jobs=-1
)

# Train model
random_search.fit(X_train, y_train)

# Get best model
best_model = random_search.best_estimator_

# Make predictions
predictions = best_model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("RANDOMIZED SEARCH CV")
print("--------------------")

print("Parameter Combinations Tested:",
      len(random_search.cv_results_["params"]))

print("\nBest Parameters:")
print(random_search.best_params_)

print("\nBest CV Accuracy:",
      round(random_search.best_score_ * 100, 2), "%")

print("\nTest Accuracy:",
      round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
))
