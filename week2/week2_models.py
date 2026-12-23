"""Week 2: Supervised ML models - classification (Titanic) and regression (Diabetes)."""
import os, json
import numpy as np, pandas as pd, seaborn as sns
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             roc_curve, confusion_matrix, mean_absolute_error, mean_squared_error, r2_score)

os.makedirs("out", exist_ok=True)
SEED = 42
sns.set_theme(style="whitegrid")
COL = ["#2E5C8A", "#C0504D", "#6A9F58", "#E39B2D"]
R = {}

# ---------------------------------------------------------------- PART A: CLASSIFICATION
# Same cleaning as Week 1, but WITHOUT scaling: scaling now happens inside the pipeline so it is
# fitted on training data only (fixes the data-leakage limitation noted in the Week 1 report).
df = sns.load_dataset("titanic").drop(columns=["deck"])
df["age"] = df["age"].fillna(df["age"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])
df["embark_town"] = df["embark_town"].fillna(df["embark_town"].mode()[0])
df = df.drop_duplicates()
df["fare"] = df["fare"].clip(upper=df["fare"].quantile(0.99))
df["family_size"] = df["sibsp"] + df["parch"] + 1
df = df.drop(columns=["alive", "who", "adult_male", "class", "embark_town", "alone"])
df["sex"] = df["sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["embarked"], drop_first=True, dtype=int)

X, y = df.drop(columns="survived"), df["survived"]
R["c_shape"] = list(df.shape); R["c_features"] = list(X.columns)
R["c_class_balance"] = {str(k): int(v) for k, v in y.value_counts().items()}
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
R["c_split"] = [len(Xtr), len(Xte)]
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

models = {
    "Logistic Regression": (Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1000))]),
                            {"model__C": [0.01, 0.1, 1, 10]}),
    "Decision Tree": (Pipeline([("model", DecisionTreeClassifier(random_state=SEED))]),
                      {"model__max_depth": [2, 3, 4, 5, 6, 8, None], "model__min_samples_leaf": [1, 5, 10]}),
    "Random Forest": (Pipeline([("model", RandomForestClassifier(random_state=SEED))]),
                      {"model__n_estimators": [100, 300], "model__max_depth": [4, 6, 8, None], "model__min_samples_leaf": [1, 3]}),
    "K-Nearest Neighbors": (Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier())]),
                            {"model__n_neighbors": [3, 5, 7, 9, 11, 15], "model__weights": ["uniform", "distance"]}),
}
base = DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)
R["c_baseline_acc"] = round(accuracy_score(yte, base.predict(Xte)), 4)

C, fitted = {}, {}
for name, (pipe, grid) in models.items():
    gs = GridSearchCV(pipe, grid, cv=cv, scoring="accuracy").fit(Xtr, ytr)
    best = gs.best_estimator_; fitted[name] = best
    pred = best.predict(Xte); proba = best.predict_proba(Xte)[:, 1]
    C[name] = dict(best_params={k.replace("model__", ""): v for k, v in gs.best_params_.items()},
                   cv_acc=round(gs.best_score_, 4),
                   train_acc=round(accuracy_score(ytr, best.predict(Xtr)), 4),
                   accuracy=round(accuracy_score(yte, pred), 4),
                   precision=round(precision_score(yte, pred), 4), recall=round(recall_score(yte, pred), 4),
                   f1=round(f1_score(yte, pred), 4), auc=round(roc_auc_score(yte, proba), 4),
                   cm=confusion_matrix(yte, pred).tolist())
R["classification"] = C

# charts
mets = ["accuracy", "precision", "recall", "f1", "auc"]
fig, ax = plt.subplots(figsize=(9, 4))
w = 0.2
for i, (n, v) in enumerate(C.items()):
    ax.bar(np.arange(len(mets)) + i * w, [v[m] for m in mets], w, label=n, color=COL[i])
ax.set_xticks(np.arange(len(mets)) + 1.5 * w); ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"])
ax.set_ylim(0.5, 1.0); ax.set_title("Classification: test-set metrics by model"); ax.legend(fontsize=8, ncol=2)
plt.tight_layout(); plt.savefig("out/c_metrics.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(5.5, 4.5))
for i, (n, m) in enumerate(fitted.items()):
    fpr, tpr, _ = roc_curve(yte, m.predict_proba(Xte)[:, 1]); ax.plot(fpr, tpr, color=COL[i], label=f"{n} (AUC {C[n]['auc']:.2f})")
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.set_title("ROC curves"); ax.legend(fontsize=8, loc="lower right")
plt.tight_layout(); plt.savefig("out/c_roc.png", dpi=150); plt.close()

fig, axs = plt.subplots(1, 4, figsize=(13, 3.4))
for a, (n, v) in zip(axs, C.items()):
    sns.heatmap(np.array(v["cm"]), annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                xticklabels=["Died", "Survived"], yticklabels=["Died", "Survived"])
    a.set_title(n, fontsize=10); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
plt.tight_layout(); plt.savefig("out/c_cm.png", dpi=150); plt.close()

rf = fitted["Random Forest"].named_steps["model"]
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
R["c_rf_importance"] = imp.sort_values(ascending=False).round(3).to_dict()
fig, ax = plt.subplots(figsize=(6, 3.8)); imp.plot.barh(ax=ax, color=COL[0]); ax.set_title("Random Forest feature importance")
plt.tight_layout(); plt.savefig("out/c_importance.png", dpi=150); plt.close()
lr = fitted["Logistic Regression"].named_steps["model"]
R["c_lr_coef"] = pd.Series(lr.coef_[0], index=X.columns).round(3).sort_values(key=abs, ascending=False).to_dict()

# ---------------------------------------------------------------- PART B: REGRESSION
d = load_diabetes(as_frame=True)
Xr, yr = d.data, d.target
R["r_shape"] = list(Xr.shape); R["r_features"] = list(Xr.columns)
R["r_target"] = dict(mean=round(yr.mean(), 1), std=round(yr.std(), 1), min=float(yr.min()), max=float(yr.max()))
Xrtr, Xrte, yrtr, yrte = train_test_split(Xr, yr, test_size=0.2, random_state=SEED)
R["r_split"] = [len(Xrtr), len(Xrte)]
kf = KFold(5, shuffle=True, random_state=SEED)
rmodels = {
    "Linear Regression": (LinearRegression(), None),
    "Decision Tree": (DecisionTreeRegressor(random_state=SEED), {"max_depth": [2, 3, 4, 5, 6, None], "min_samples_leaf": [1, 5, 10, 20]}),
    "Random Forest": (RandomForestRegressor(random_state=SEED), {"n_estimators": [100, 300], "max_depth": [3, 5, 8, None], "min_samples_leaf": [1, 3, 5]}),
    "K-Nearest Neighbors": (KNeighborsRegressor(), {"n_neighbors": [3, 5, 7, 9, 11, 15, 21], "weights": ["uniform", "distance"]}),
}
rb = DummyRegressor().fit(Xrtr, yrtr); R["r_baseline_r2"] = round(r2_score(yrte, rb.predict(Xrte)), 4)
R["r_baseline_rmse"] = round(float(np.sqrt(mean_squared_error(yrte, rb.predict(Xrte)))), 2)
Rr, rfit = {}, {}
for name, (m, grid) in rmodels.items():
    if grid:
        gs = GridSearchCV(m, grid, cv=kf, scoring="r2").fit(Xrtr, yrtr); best, bp, cvs = gs.best_estimator_, gs.best_params_, gs.best_score_
    else:
        best = m.fit(Xrtr, yrtr); bp = {}
        from sklearn.model_selection import cross_val_score
        cvs = cross_val_score(m, Xrtr, yrtr, cv=kf, scoring="r2").mean()
    rfit[name] = best; pred = best.predict(Xrte)
    Rr[name] = dict(best_params=bp, cv_r2=round(float(cvs), 4), train_r2=round(r2_score(yrtr, best.predict(Xrtr)), 4),
                    mae=round(mean_absolute_error(yrte, pred), 2), rmse=round(float(np.sqrt(mean_squared_error(yrte, pred))), 2),
                    r2=round(r2_score(yrte, pred), 4))
R["regression"] = Rr

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
names = list(Rr)
axs[0].bar(names, [Rr[n]["r2"] for n in names], color=COL); axs[0].set_title("Test R² (higher is better)"); axs[0].tick_params(axis="x", labelrotation=20, labelsize=8)
axs[1].bar(names, [Rr[n]["rmse"] for n in names], color=COL); axs[1].set_title("Test RMSE (lower is better)"); axs[1].tick_params(axis="x", labelrotation=20, labelsize=8)
plt.tight_layout(); plt.savefig("out/r_metrics.png", dpi=150); plt.close()

fig, axs = plt.subplots(1, 4, figsize=(13, 3.4), sharex=True, sharey=True)
for i, (a, n) in enumerate(zip(axs, names)):
    p = rfit[n].predict(Xrte); a.scatter(yrte, p, s=14, alpha=.7, color=COL[i])
    lo, hi = yr.min(), yr.max(); a.plot([lo, hi], [lo, hi], "k--", lw=1)
    a.set_title(f"{n}\nR² = {Rr[n]['r2']:.2f}", fontsize=9); a.set_xlabel("Actual")
axs[0].set_ylabel("Predicted"); plt.tight_layout(); plt.savefig("out/r_pred.png", dpi=150); plt.close()
R["r_lr_coef"] = pd.Series(rfit["Linear Regression"].coef_, index=Xr.columns).round(1).sort_values(key=abs, ascending=False).to_dict()

json.dump(R, open("out/results.json", "w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
