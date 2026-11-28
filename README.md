# Student Performance Prediction

A student performance project that predicts an estimated final score (0-100)
using a Python Random Forest regressor. It includes a Streamlit interface, a
PHP/MySQL web interface that saves predictions, and a command-line workflow.

> **Important:** The default data is synthetic and for demonstration only.
> This model is not validated for real students and should not be used to make
> academic, disciplinary, or other consequential decisions.

## Features

- Generates reproducible demo data when no CSV is supplied.
- Trains a scikit-learn pipeline with missing-value imputation and a
  `RandomForestRegressor`.
- Reports holdout MAE, RMSE, and R².
- Saves and loads model artifacts with joblib.
- Provides a browser-based prediction form using Streamlit.
- Provides a PHP form that calls the Python model and stores prediction history
  in MySQL.

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the web app

```powershell
streamlit run app.py
```

## Run the PHP/MySQL app

1. Start MySQL from the XAMPP Control Panel.
2. Create the database and predictions table:

   ```powershell
   Get-Content database\schema.sql | & 'D:\php2\xamp\mysql\bin\mysql.exe' -u root
   ```

   Add `-p` if your MySQL root account has a password.
3. Train the model once:

   ```powershell
   python student_performance.py train --model models\student_performance.joblib
   ```
4. Configure the Python executable for the PHP process if `python` is not on
   its PATH, then start PHP's local server:

   ```powershell
   $env:STUDENT_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
   php -S 127.0.0.1:8000 -t php
   ```
5. Open <http://127.0.0.1:8000>.

The PHP app uses PDO with prepared statements. Its MySQL defaults are
`127.0.0.1:3306`, database `student_performance`, user `root`, and an empty
password, which are the usual local XAMPP defaults. Override them with
`DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` environment
variables if your local MySQL setup differs. Set `STUDENT_MODEL` to override
the default model path.

## Train from the command line

Without a CSV, the project uses synthetic demo data:

```powershell
python student_performance.py train
```

To train from your own CSV:

```powershell
python student_performance.py train --data path\to\students.csv --model models\student_performance.joblib
```

The CSV must include numeric columns with these exact names:

| Column | Meaning |
| --- | --- |
| `study_hours_week` | Study time per week |
| `attendance_rate` | Attendance percentage |
| `previous_score` | Previous score, on a 0-100 scale |
| `assignment_completion` | Assignments completed, as a percentage |
| `sleep_hours` | Average sleep per night |
| `final_score` | Target score, on a 0-100 scale |

At least 10 rows are required. Feature values may be missing; the training
pipeline imputes them using the training-set median.

## Predict from the command line

First train a saved model, then provide the five input features:

```powershell
python student_performance.py predict --model models\student_performance.joblib --study-hours-week 10 --attendance-rate 85 --previous-score 70 --assignment-completion 80 --sleep-hours 8
```
