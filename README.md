# Data Cleaning and Preprocessing: Titanic Dataset

Week 1 internship task: Python for Machine Learning and Data Preprocessing.

## What this project does
Cleans and preprocesses the Titanic passenger dataset (891 rows x 15 columns) and documents every step:
loading, missing values, duplicates, outliers, feature selection, encoding, EDA and normalization.

## Files
- `Data_Preprocessing_Report.docx` - full report (what, why, code, evidence for each step)
- `pipeline.py` - complete preprocessing script
- `titanic_clean.csv` - final cleaned dataset (775 rows x 10 columns)

## Run it
```bash
pip install pandas numpy seaborn matplotlib scikit-learn
python pipeline.py
```
Outputs (cleaned CSV and charts) are saved in the `out/` folder.
