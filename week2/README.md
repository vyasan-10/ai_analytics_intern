README week2
 · MD
Week 2: Supervised Machine Learning Models

Trains and compares Linear/Logistic Regression, Decision Tree, Random Forest and K-Nearest Neighbors.

Classification: Titanic survival (cleaned in Week 1, 775 rows). Best: Random Forest (~81% test accuracy, AUC 0.87).
Regression: Diabetes progression (scikit-learn built-in, 442 rows). Best: Linear Regression (test R2 ~0.45).
Files
Week2_Model_Comparison_Report.docx - full report with metrics, charts and interpretation
week2_models.py - complete training and evaluation script
Method

80/20 train-test split, scaling inside a Pipeline (no data leakage), GridSearchCV with 5-fold CV for tuning, and test-set metrics (accuracy, precision, recall, F1, ROC-AUC, MAE, RMSE, R2) compared against a baseline.

Run it
bash
pip install pandas numpy seaborn matplotlib scikit-learn
python week2_models.py

Charts and results.json are saved to the out/ folder.
