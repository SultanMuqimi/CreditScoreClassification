"""Simple credit score prediction app (Gradio).

Run in Colab from the notebook, or locally with:  python app.py
Needs credit_model.joblib and app_meta.json in the same folder.
"""
import json
import joblib
import pandas as pd
import gradio as gr

model = joblib.load('credit_model.joblib')
with open('app_meta.json') as f:
    META = json.load(f)

NUMERIC, DEFAULTS, CHOICES = META['numeric'], META['defaults'], META['choices']
LABELS = {'Age': 'Age (years)', 'Annual_Income': 'Annual income (USD)',
          'Num_Bank_Accounts': 'Number of bank accounts', 'Num_Credit_Card': 'Number of credit cards',
          'Interest_Rate': 'Interest rate on credit card (%)', 'Num_of_Loan': 'Number of loans',
          'Delay_from_due_date': 'Average delay from due date (days)',
          'Num_of_Delayed_Payment': 'Number of delayed payments',
          'Changed_Credit_Limit': 'Change in credit limit (%)',
          'Num_Credit_Inquiries': 'Number of credit inquiries',
          'Outstanding_Debt': 'Outstanding debt (USD)',
          'Credit_Utilization_Ratio': 'Credit utilisation ratio (%)',
          'Credit_History_Months': 'Length of credit history (months)',
          'Total_EMI_per_month': 'Total EMI per month (USD)',
          'Amount_invested_monthly': 'Amount invested monthly (USD)',
          'Monthly_Balance': 'Monthly balance (USD)'}


def predict(*values):
    """Build one input row from the form values and return class probabilities."""
    n = len(NUMERIC)
    row = {col: float(val) for col, val in zip(NUMERIC, values[:n])}
    credit_mix, occupation, min_amount, behaviour, loans = values[n:]
    row.update({'Credit_Mix': credit_mix, 'Occupation': occupation,
                'Payment_of_Min_Amount': min_amount, 'Payment_Behaviour': behaviour})
    for loan, flag in zip(META['loan_types'], META['loan_flags']):
        row[flag] = int(loan in (loans or []))
    frame = pd.DataFrame([row])[META['features']]
    proba = model.predict_proba(frame)[0]
    scores = {cls: float(p) for cls, p in zip(META['classes'], proba)}
    best = max(scores, key=scores.get)
    return scores, f'Predicted credit score: {best} ({scores[best]:.0%} probability)'


with gr.Blocks(title='Credit Score Classifier') as demo:
    gr.Markdown('# Credit Score Classifier\n'
                f"Model: **{META['best_model']}**, trained on the Kaggle Credit Score Classification data. "
                'For coursework demonstration only - not for real credit decisions.')
    with gr.Tab('Predict'):
        with gr.Row():
            with gr.Column():
                num_inputs = [gr.Number(label=LABELS.get(c, c), value=round(DEFAULTS[c], 2)) for c in NUMERIC[:8]]
            with gr.Column():
                num_inputs += [gr.Number(label=LABELS.get(c, c), value=round(DEFAULTS[c], 2)) for c in NUMERIC[8:]]
            with gr.Column():
                credit_mix = gr.Dropdown(CHOICES['Credit_Mix'], value='Standard', label='Credit mix')
                occupation = gr.Dropdown(CHOICES['Occupation'], value=CHOICES['Occupation'][0], label='Occupation')
                min_amount = gr.Dropdown(CHOICES['Payment_of_Min_Amount'], value='Yes', label='Pays only the minimum amount')
                behaviour = gr.Dropdown(CHOICES['Payment_Behaviour'], value=CHOICES['Payment_Behaviour'][0], label='Payment behaviour')
                loans = gr.CheckboxGroup(META['loan_types'], label='Types of loan held')
                button = gr.Button('Predict credit score', variant='primary')
                verdict = gr.Textbox(label='Result')
                output = gr.Label(label='Class probabilities', num_top_classes=3)
        button.click(predict, inputs=num_inputs + [credit_mix, occupation, min_amount, behaviour, loans],
                     outputs=[output, verdict])
    with gr.Tab('Model results'):
        gr.Markdown('Scores on the test set of 2,500 customers the models never saw. '
                    'Precision, recall and F1 are macro averages.')
        gr.Dataframe(pd.DataFrame(META['results']))

if __name__ == '__main__':
    demo.launch()
