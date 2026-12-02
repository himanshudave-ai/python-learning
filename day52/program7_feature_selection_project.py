
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd

# Load dataset
iris = load_iris()

X = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

y = iris.target

# Select top 2 features
selector = SelectKBest(
    score_func=f_classif,
    k=2
)

X_selected = selector.fit_transform(X, y)

selected_features = X.columns[selector.get_support()]

print("FEATURE SELECTION PROJECT")
print("-------------------------")

print("\nSelected Features:")
for feature in selected_features:
    print(feature)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X_selected,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("-----------------")

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
))

print("\nFeature Selection Project Completed!")
