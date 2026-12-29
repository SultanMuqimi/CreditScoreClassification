# Credit Score Classification

[Open the notebook in Google Colab](https://colab.research.google.com/github/SultanMuqimi/CreditScoreClassification/blob/main/Credit_Score_Classification_CW2.ipynb) · [View the figures](figures/) · [Explore the Gradio app code](app.py)

This project predicts whether a customer's credit score is **Poor**, **Standard**, or **Good** from monthly financial records. It follows CRISP-DM from data cleaning through model evaluation and includes a Gradio demo that displays probabilities for all three classes.

**XGBoost achieved 71.1% accuracy and 0.6974 macro F1 on 2,500 unseen customers.** Random Forest came close and had the highest ROC AUC.

## Why the split matters

The [Kaggle dataset](https://www.kaggle.com/datasets/parisrohan/credit-score-classification) contains 100,000 records from 12,500 customers, with eight months per customer. A random row split can put the same person's records in training and testing. Random Forest scored 81.5% accuracy with that split and 70.7% when tested on entirely new customers.

The notebook uses `GroupShuffleSplit` to hold out 20% of customers. It tunes each model on the remaining customers using three-fold stratified group cross-validation and ranks models by macro F1, which gives each class equal weight.

## Test results

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.6610 | 0.6481 | 0.7034 | 0.6568 | 0.8130 |
| Random Forest | 0.7070 | 0.6857 | 0.7109 | 0.6939 | **0.8545** |
| XGBoost | **0.7110** | **0.6892** | **0.7117** | **0.6974** | 0.8538 |

Precision, recall, F1 and one-vs-rest ROC AUC are macro averages. These results were recorded in Colab with pandas 2.2.3, scikit-learn 1.6.1 and XGBoost 3.4.1.

![Confusion matrices showing predictions for each credit class across the three models](figures/fig13_confusion_matrices.png)

## Run the project

The [notebook](Credit_Score_Classification_CW2.ipynb) downloads `train.csv` with `KaggleHub`. If the download fails, get `train.csv` from the dataset link above and place it beside the notebook or upload it to Colab.

### Google Colab

Open the notebook using the link above and choose **Runtime → Run all**. Section 8 saves the selected model and launches a public Gradio demo. Use fictional inputs only.

### Local setup

Run these commands in a Python virtual environment.

~~~bash
git clone https://github.com/SultanMuqimi/CreditScoreClassification.git
cd CreditScoreClassification
python -m pip install -r requirements.txt notebook
jupyter notebook Credit_Score_Classification_CW2.ipynb
~~~

Run the notebook through the first code cell of section 8 to generate `credit_model.joblib` and `app_meta.json`. The next cell rewrites `app.py`, so skip it if you have local edits. From the project directory, start the app in the same environment.

~~~bash
python `app.py`
~~~

Open the local URL printed in the terminal. Select **Predict credit score** to try the default values, then change the inputs to compare class probabilities.

## Analysis

The notebook converts malformed numeric fields, flags implausible values and uses each customer's monthly history to repair missing data. It explores relationships with [correlations](figures/fig06_correlation_heatmap.png) and [class-level boxplots](figures/fig08_boxplots_by_class.png), then applies encoding and scaling in a scikit-learn pipeline.

Cleaning uses multiple months per customer. The evaluation measures performance on unseen customers with historical records. It does not establish how well the model would perform with only a single month available.

## Coursework

Sultan Al-Muqaimi · Mining and Predictive Analytics (COMP 30044), CW2 · Middle East College, Fall 2026

For educational use only. Do not use this model for lending decisions.
