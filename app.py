import os
import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
model = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "logistic.pkl"))

# IMPORTANT: these codes must match the encoding used in your training notebook.
# The order below is the alphabetical order that LabelEncoder produces.
CHOICES = {
    "education_level": ["Graduate", "Highschool", "No formal", "Postgraduate"],
    "employment_status": ["Employed", "Retired", "Student", "Unemployed"],
    "family_history_diabetes": ["No", "Yes"],
    "diabetes_stage": ["Gestational", "No Diabetes", "Pre-Diabetes", "Type 1", "Type 2"],
}

# name: (label, min, max, step, example)
GROUPS = {
    "About you": {
        "age": ("Age (years)", 1, 120, 1, 45),
        "education_level": ("Education level",),
        "employment_status": ("Employment status",),
        "physical_activity_minutes_per_week": ("Activity (minutes per week)", 0, 2000, 1, 120),
        "family_history_diabetes": ("Family history of diabetes",),
    },
    "Body and blood pressure": {
        "bmi": ("BMI", 10, 70, 0.1, 25.5),
        "waist_to_hip_ratio": ("Waist-to-hip ratio", 0.5, 1.5, 0.01, 0.86),
        "systolic_bp": ("Systolic BP (mmHg)", 70, 250, 1, 120),
        "diastolic_bp": ("Diastolic BP (mmHg)", 40, 150, 1, 80),
    },
    "Blood tests": {
        "cholesterol_total": ("Total cholesterol (mg/dL)", 80, 400, 1, 185),
        "hdl_cholesterol": ("HDL (mg/dL)", 10, 120, 1, 52),
        "ldl_cholesterol": ("LDL (mg/dL)", 30, 300, 1, 103),
        "triglycerides": ("Triglycerides (mg/dL)", 30, 800, 1, 120),
        "glucose_fasting": ("Fasting glucose (mg/dL)", 50, 400, 1, 100),
        "glucose_postprandial": ("After-meal glucose (mg/dL)", 60, 500, 1, 145),
        "insulin_level": ("Insulin (µU/mL)", 0, 100, 0.1, 9),
        "hba1c": ("HbA1c (%)", 3, 20, 0.1, 5.8),
        "diabetes_risk_score": ("Diabetes risk score", 0, 100, 0.1, 30),
        "diabetes_stage": ("Diabetes stage",),
    },
}

PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Diabetes Prediction</title>
<link href="https://fonts.googleapis.com/css2?family=Manrope:wght@400;600;800&display=swap" rel="stylesheet">
<style>
:root{--ink:#10343b;--teal:#0f766e;--mint:#e6f4f1;--line:#cfe2de;--coral:#c2412d}
*{box-sizing:border-box}
body{margin:0;font-family:Manrope,system-ui,sans-serif;color:var(--ink);background:var(--mint)}
header{background:var(--ink);color:#fff;padding:44px 20px 100px}
.wrap{max-width:1000px;margin:auto}
h1{margin:0 0 8px;font-size:clamp(28px,5vw,42px);font-weight:800}
header p{margin:0;color:#b9dcd6;max-width:60ch;line-height:1.6}
main{padding:0 16px 40px;margin-top:-64px}
.card{background:#fff;border-radius:16px;box-shadow:0 18px 40px rgba(16,52,59,.14);padding:clamp(18px,4vw,36px)}
fieldset{border:0;border-top:1px solid var(--line);margin:0;padding:24px 0;
  display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:18px}
fieldset:first-of-type{border-top:0;padding-top:0}
legend{float:left;width:100%;font-size:19px;font-weight:800;color:var(--teal);grid-column:1/-1}
label{display:flex;flex-direction:column;justify-content:flex-end;gap:6px;font-size:14px;font-weight:600}
input,select{width:100%;height:46px;padding:0 12px;font:inherit;color:var(--ink);
  border:1.5px solid var(--line);border-radius:8px;background:#fbfdfd}
input:focus,select:focus{outline:3px solid #5eead4;border-color:var(--teal)}
button{width:100%;height:54px;border:0;border-radius:10px;background:var(--teal);color:#fff;
  font:800 17px Manrope,sans-serif;cursor:pointer}
button:hover{background:#0b5d57}
.result{margin-bottom:28px;padding:22px;border-radius:12px;background:var(--mint);border-left:8px solid var(--teal)}
.result.high{background:#fdeeea;border-color:var(--coral)}
.result h2{margin:0 0 6px;font-size:24px}
.bar{height:10px;border-radius:9px;background:#fff;margin-top:12px;overflow:hidden}
.bar span{display:block;height:100%;background:var(--teal)}
.high .bar span{background:var(--coral)}
footer{text-align:center;font-size:13px;margin-top:18px}
</style></head><body>
<header><div class="wrap"><h1>Diabetes Prediction</h1>
<p>Enter your health details and test results to get the model's estimate.</p></div></header>
<main><div class="wrap"><div class="card">
{% if error %}<div class="result high" role="alert">{{ error }}</div>{% endif %}
{% if prob is not none %}
<div class="result {{ 'high' if pred == 1 }}" id="result">
  <h2>{{ 'Diabetes likely' if pred == 1 else 'Diabetes unlikely' }}</h2>
  Model probability: <strong>{{ '%.1f' % prob }}%</strong>
  <div class="bar"><span style="width:{{ prob }}%"></span></div>
</div>{% endif %}
<form method="post" action="/#result">
{% for title, fields in groups.items() %}
<fieldset><legend>{{ title }}</legend>
{% for name, f in fields.items() %}
<label>{{ f[0] }}
{% if name in choices %}
<select name="{{ name }}" required>
{% for option in choices[name] %}
<option value="{{ loop.index0 }}" {{ 'selected' if values.get(name) == loop.index0|string }}>{{ option }}</option>
{% endfor %}
</select>
{% else %}
<input type="number" name="{{ name }}" min="{{ f[1] }}" max="{{ f[2] }}" step="{{ f[3] }}"
 value="{{ values.get(name, f[4]) }}" required>
{% endif %}
</label>
{% endfor %}
</fieldset>
{% endfor %}
<button type="submit">Get prediction</button>
</form></div>
<footer>For learning purposes only. This is not a medical diagnosis.</footer>
</div></main></body></html>"""

@app.route("/", methods=["GET", "POST"])
def home():
    pred, prob, error = None, None, None
    if request.method == "POST":
        try:
            row = {c: float(request.form[c]) for c in model.feature_names_in_}
            X = pd.DataFrame([row])
            pred = int(model.predict(X)[0])
            prob = float(model.predict_proba(X)[0][1]) * 100
        except (KeyError, ValueError):
            error = "Please fill every field with a valid number."
    return render_template_string(PAGE, groups=GROUPS, choices=CHOICES, values=request.form,
                                  pred=pred, prob=prob, error=error)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))