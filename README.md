# Phishing URL Detection System



## MCA Project



**Project Title:** Comparative Evaluation of Explainable Machine Learning Models for Phishing URL Detection in Cybersecurity Applications



**Developed by:** N JAYA PRAKASH  

**Programme:** Master of Computer Applications (MCA)  

**University:** University of Mysore



## Project Overview



This project implements an explainable machine learning system for detecting phishing URLs. The system extracts 20 URL-based features and compares the predictions of three trained machine learning models.



The application integrates SHAP and LIME to explain individual model predictions and improve the interpretability of phishing detection.



## Machine Learning Models



- Logistic Regression

- Random Forest

- Gradient Boosting



## Explainable Artificial Intelligence



- SHAP (SHapley Additive exPlanations)

- LIME (Local Interpretable Model-agnostic Explanations)



## Technology Stack



- Python

- Flask

- HTML and CSS

- Scikit-learn

- Pandas and NumPy

- SHAP and LIME

- Joblib

- Matplotlib



## Dataset



The project uses the PhiUSIIL Phishing URL Dataset from the UCI Machine Learning Repository.



Dataset source:

https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset



Dataset DOI:

https://doi.org/10.24432/C5P88X



Dataset attribution: Prasad, A. and Chandra, S. (2024). PhiUSIIL Phishing URL Dataset. UCI Machine Learning Repository.



Dataset licence: Creative Commons Attribution 4.0 International (CC BY 4.0).



https://creativecommons.org/licenses/by/4.0/



The dataset was preprocessed, cleaned and transformed into 20 URL-based features for model training and evaluation.



## Experimental Results



The cleaned dataset contains 235,370 records.



- Training records: 188,296

- Testing records: 47,074

- Training and testing split: 80:20



| Model | Accuracy | F1-Score | ROC-AUC |

|---|---:|---:|---:|

| Logistic Regression | 99.32% | 99.20% | 0.9954 |

| Random Forest | 99.58% | 99.51% | 0.9973 |

| Gradient Boosting | 99.55% | 99.47% | 0.9977 |



Random Forest achieved the highest accuracy and F1-score, while Gradient Boosting achieved the highest ROC-AUC score in the held-out test evaluation.



## Application Features



- URL input and validation

- Automated URL feature extraction

- Comparative machine learning predictions

- Phishing probability estimation

- Dynamic SHAP explanations

- Dynamic LIME explanations

- Web-based user interface



## Installation and Execution



Clone the repository:



```bash

git clone https://github.com/jayaprakash-mca/Phishing-URL-Detection.git

cd Phishing-URL-Detection

```



Create a Python virtual environment:



```bash

python -m venv venv

```



Activate the virtual environment on Windows:



```cmd

venv\Scripts\activate

```



Install the required dependencies:



```bash

pip install -r requirements.txt

```



Run the Flask application:



```bash

python app.py

```



Open the following address in a web browser:



http://127.0.0.1:5000/



The above address is for local execution only.



The original dataset is not bundled with this repository. Download it from the official UCI source to reproduce the preprocessing and training stages.



## Project Repository



https://github.com/jayaprakash-mca/Phishing-URL-Detection



## Limitations



The application analyses URL-based features and does not inspect live webpage content. Model predictions are not a guarantee of website safety. The reported performance relates to the held-out test dataset and may differ on previously unseen phishing campaigns.



## Academic Purpose



This project was developed for academic research and practical implementation as part of the Master of Computer Applications programme at the University of Mysore.

