import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split


# Load the preprocessed dataset.
df = pd.read_csv("processed_data.csv")

# Separate input features from the target label.
X = df.drop(columns=["Occupancy"])
y = df["Occupancy"]

# Split data once for final testing after cross-validation.
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# Create a small random forest with 3 very shallow decision trees, bagging, and random feature selection.
model = RandomForestClassifier(
    n_estimators=3,
    bootstrap=True,
    max_features="sqrt",
    max_depth=5,
    min_samples_leaf=200,
    random_state=42,
)

# Run stratified 5-fold cross-validation on the training data.
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_validate(model, X_train, y_train, cv=kfold, scoring=["accuracy", "precision", "recall", "f1"])

# Print average cross-validation metrics.
print("5-fold cross-validation:")
for metric in ["accuracy", "precision", "recall", "f1"]:
    values = scores[f"test_{metric}"]
    print(f"{metric}: {values.mean():.4f} (+/- {values.std():.4f})")

# Train the final model on the full training set.
model.fit(X_train, y_train)

# Predict labels for the untouched test set.
y_pred = model.predict(X_test)

# Print final test metrics.
print("\nFinal test metrics:")
print(f"accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"precision: {precision_score(y_test, y_pred):.4f}")
print(f"recall: {recall_score(y_test, y_pred):.4f}")
print(f"f1: {f1_score(y_test, y_pred):.4f}")

# Print confusion matrix and classification report for class-level performance.
print("\nConfusion matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred))

# Save the trained random forest model.
joblib.dump(model, "random_forest_model.pkl")
print("\nSaved random_forest_model.pkl")
