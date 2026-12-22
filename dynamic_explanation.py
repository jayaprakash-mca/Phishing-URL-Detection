
import pandas as pd
import numpy as np
import shap

from pathlib import Path
from lime.lime_tabular import LimeTabularExplainer


BASE_DIR = Path(__file__).resolve().parent

X_train = pd.read_csv(
    BASE_DIR / "results" / "X_train.csv"
)

feature_names = list(X_train.columns)

background = X_train.sample(
    n=min(50, len(X_train)),
    random_state=42
)

lime_background = X_train.sample(
    n=min(5000, len(X_train)),
    random_state=42
).values


def generate_explanations(model, input_data):

    input_data = input_data[feature_names]

    phishing_index = list(model.classes_).index(0)

    def predict_phishing(data):

        frame = pd.DataFrame(
            data,
            columns=feature_names
        )

        return model.predict_proba(
            frame
        )[:, phishing_index]

    # Generate SHAP explanation

    shap_explainer = shap.Explainer(
        predict_phishing,
        background,
        algorithm="permutation",
        seed=42
    )

    shap_values = shap_explainer(
        input_data,
        max_evals=max(205, 2 * len(feature_names) + 1)
    )

    contributions = shap_values.values[0]

    sorted_indices = np.argsort(
        np.abs(contributions)
    )[::-1][:10]

    shap_results = []

    for i in sorted_indices:

        shap_results.append({
            "feature": feature_names[i],
            "value": float(input_data.iloc[0, i]),
            "contribution": float(contributions[i])
        })

    # Generate LIME explanation

    class_names = [
        "Phishing" if label == 0 else "Legitimate"
        for label in model.classes_
    ]

    lime_explainer = LimeTabularExplainer(
        lime_background,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        random_state=42
    )

    def predict_lime(data):

        frame = pd.DataFrame(
            data,
            columns=feature_names
        )

        return model.predict_proba(frame)

    lime_explanation = lime_explainer.explain_instance(
        input_data.iloc[0].values,
        predict_lime,
        labels=(phishing_index,),
        num_features=10,
        num_samples=5000
    )

    lime_results = []

    for feature, contribution in lime_explanation.as_list(
        label=phishing_index
    ):

        lime_results.append({
            "feature": feature,
            "contribution": float(contribution)
        })

    return {
        "shap": shap_results,
        "lime": lime_results
    }
