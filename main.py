import numpy as np
import pandas as pd
from scipy.stats import linregress
from xgboost import XGBRegressor
import shap

np.random.seed(42)
n = 200  # providers or clinics

# Simulate provider and patient data
avg_patient_risk_score = np.random.beta(2, 2, n)
cost_per_patient = 400 + np.random.exponential(250, n)
readmission_rate = 0.18 + avg_patient_risk_score * 0.35 + np.random.normal(0, 0.03, n)
patient_satisfaction = np.random.beta(5, 2, n)

df = pd.DataFrame({
    'provider_id': [f"P_{i}" for i in range(n)],
    'avg_patient_risk_score': avg_patient_risk_score,
    'cost_per_patient': cost_per_patient,
    'readmission_rate': readmission_rate,
    'patient_satisfaction': patient_satisfaction
})

# Risk-adjust outcomes: model expected readmission
slope, intercept, r_value, p_value, std_err = linregress(
    df['avg_patient_risk_score'], df['readmission_rate']
)
df['expected_readmission'] = intercept + slope * df['avg_patient_risk_score']
df['observed_minus_expected'] = df['readmission_rate'] - df['expected_readmission']

# Value Score: balance cost and outcomes
df['normalized_cost'] = (df['cost_per_patient'] - df['cost_per_patient'].min()) / \
                       (df['cost_per_patient'].max() - df['cost_per_patient'].min())
df['value_score'] = df['normalized_cost'] + (df['observed_minus_expected'] / df['observed_minus_expected'].std())

# Identify top performers
top_quartile = df[df['value_score'] <= df['value_score'].quantile(0.25)]
print(f"Top 25% Value Providers: {len(top_quartile)} clinics")

# SHAP for stakeholder transparency
X = df[['avg_patient_risk_score', 'cost_per_patient', 'readmission_rate', 'patient_satisfaction']]
model = XGBRegressor()
model.fit(X, df['value_score'])

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)
shap.summary_plot(shap_values, X, feature_names=X.columns)
