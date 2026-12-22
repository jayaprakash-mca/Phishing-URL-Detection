
import pandas as pd
import joblib
import time
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

df = pd.read_csv("dataset/features_dataset.csv")

X = df.drop(columns=["label"])
y = df["label"]

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("=" * 55)
print("PHISHING URL DETECTION - MODEL TRAINING")
print("=" * 55)

print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Input features:", X.shape[1])

models = {
    "Logistic_Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Random_Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient_Boosting": GradientBoostingClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []

for name, model in models.items():

    print("\n" + "=" * 55)
    print("Training:", name)

    start = time.time()
    model.fit(X_train, y_train)
    training_time = time.time() - start

    predictions = model.predict(X_test)

    # Label 0 represents phishing
    phishing_index = list(model.classes_).index(0)
    probabilities = model.predict_proba(
        X_test
    )[:, phishing_index]

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        pos_label=0, zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        pos_label=0, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        pos_label=0, zero_division=0
    )

    auc = roc_auc_score(
        (y_test == 0).astype(int),
        probabilities
    )

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("Precision:", round(precision * 100, 2), "%")
    print("Recall:", round(recall * 100, 2), "%")
    print("F1 Score:", round(f1 * 100, 2), "%")
    print("ROC-AUC:", round(auc, 4))
    print("Training time:", round(training_time, 2), "seconds")

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_test, predictions, labels=[1, 0]
    ))

    joblib.dump(model, f"models/{name}.pkl")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": auc,
        "Training_Time": training_time
    })

    print("Model saved successfully.")

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

joblib.dump(
    list(X.columns),
    "models/feature_names.pkl"
)

X_train.to_csv("results/X_train.csv", index=False)
X_test.to_csv("results/X_test.csv", index=False)
y_test.to_csv("results/y_test.csv", index=False)

print("\n" + "=" * 55)
print("MODEL COMPARISON RESULTS")
print("=" * 55)

print(results_df.to_string(index=False))

print("\nAll three models trained successfully.")
print("Model comparison results saved.")
