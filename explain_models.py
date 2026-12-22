
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer

X_train = pd.read_csv("results/X_train.csv")
X_test = pd.read_csv("results/X_test.csv")

feature_names = list(X_train.columns)

background = X_train.sample(
    n=50, random_state=42
)

sample = X_test.iloc[[0]]

model_names = [
    "Logistic_Regression",
    "Random_Forest",
    "Gradient_Boosting"
]

print("=" * 55)
print("EXPLAINABLE AI - SHAP AND LIME")
print("=" * 55)

for name in model_names:

    print("\nExplaining model:", name)

    model = joblib.load(f"models/{name}.pkl")

    prediction = model.predict(sample)[0]

    phishing_index = list(model.classes_).index(0)

    probability = model.predict_proba(
        sample
    )[0][phishing_index]

    print(
        "Prediction:",
        "Phishing" if prediction == 0 else "Legitimate"
    )

    print(
        "Phishing probability:",
        round(probability * 100, 2),
        "%"
    )

    def predict_phishing(data):
        frame = pd.DataFrame(
            data, columns=feature_names
        )
        return model.predict_proba(
            frame
        )[:, phishing_index]

    # SHAP explanation
    explainer = shap.Explainer(
        predict_phishing,
        background,
        algorithm="permutation",
        seed=42
    )

    shap_values = explainer(
        sample,
        max_evals=205
    )

    shap.plots.waterfall(
        shap_values[0],
        max_display=10,
        show=False
    )

    plt.savefig(
        f"results/{name}_SHAP.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    print("SHAP explanation saved.")

    # LIME explanation
    lime_explainer = LimeTabularExplainer(
        X_train.sample(
            n=5000, random_state=42
        ).values,
        feature_names=feature_names,
        class_names=["Phishing", "Legitimate"],
        mode="classification",
        random_state=42
    )

    def predict_lime(data):
        frame = pd.DataFrame(
            data, columns=feature_names
        )
        return model.predict_proba(frame)

    explanation = lime_explainer.explain_instance(
        sample.iloc[0].values,
        predict_lime,
        labels=(phishing_index,),
        num_features=10,
        num_samples=5000
    )

    fig = explanation.as_pyplot_figure(
        label=phishing_index
    )

    fig.savefig(
        f"results/{name}_LIME.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    print("LIME explanation saved.")

print("\nAll model explanations completed.")
print("Explanation images saved in results folder.")
