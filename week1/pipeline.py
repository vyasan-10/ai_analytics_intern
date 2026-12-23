import pandas as pd, numpy as np, seaborn as sns, json, os
os.makedirs("out", exist_ok=True)  # charts and cleaned CSV are saved here
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, MinMaxScaler
R = {}
df = sns.load_dataset("titanic")
R["raw_shape"] = list(df.shape)
R["dtypes"] = {c:str(t) for c,t in df.dtypes.items()}
R["missing_before"] = {c:int(v) for c,v in df.isna().sum().items() if v>0}
R["dups"] = int(df.duplicated().sum())
R["describe_age_fare"] = df[["age","fare"]].describe().round(2).to_dict()
R["survival_rate"] = round(df.survived.mean()*100,1)

# EDA plots (before cleaning)
sns.set_theme(style="whitegrid")
fig, ax = plt.subplots(1,3, figsize=(13,3.8))
df.isna().sum().sort_values(ascending=False).head(5).plot.bar(ax=ax[0], color="#2E5C8A"); ax[0].set_title("Missing values per column"); ax[0].set_ylabel("Count")
sns.histplot(df.age.dropna(), bins=25, color="#2E5C8A", ax=ax[1]); ax[1].set_title("Age distribution")
sns.histplot(df.fare, bins=30, color="#C0504D", ax=ax[2]); ax[2].set_title("Fare distribution (right-skewed)")
plt.tight_layout(); plt.savefig("out/eda_before.png", dpi=150); plt.close()

# Step: missing values
R["deck_missing_pct"] = round(df.deck.isna().mean()*100,1)
df = df.drop(columns=["deck"])
R["age_median"] = float(df.age.median()); R["age_mean"]=round(float(df.age.mean()),2)
df["age"] = df.age.fillna(df.age.median())
R["embarked_mode"] = df.embarked.mode()[0]
df["embarked"] = df.embarked.fillna(df.embarked.mode()[0])
df["embark_town"] = df.embark_town.fillna(df.embark_town.mode()[0])
R["missing_after_fill"] = int(df.isna().sum().sum())

# duplicates
before = len(df); df = df.drop_duplicates(); R["dups_removed"] = before-len(df); R["shape_after_dedup"]=list(df.shape)

# outliers (IQR on fare)
q1,q3 = df.fare.quantile([.25,.75]); iqr=q3-q1; hi=q3+1.5*iqr
R["fare_iqr_upper"]=round(float(hi),2); R["fare_outliers"]=int((df.fare>hi).sum())
R["fare_max"]=round(float(df.fare.max()),2)
cap = df.fare.quantile(.99); R["fare_p99"]=round(float(cap),2)
df["fare"] = df.fare.clip(upper=cap)
fig, ax = plt.subplots(1,2, figsize=(9,3.6))
sns.boxplot(x=sns.load_dataset("titanic").fare, ax=ax[0], color="#C0504D"); ax[0].set_title("Fare before capping")
sns.boxplot(x=df.fare, ax=ax[1], color="#2E5C8A"); ax[1].set_title("Fare after capping at 99th pct")
plt.tight_layout(); plt.savefig("out/outliers.png", dpi=150); plt.close()

# feature engineering + selection
df["family_size"] = df.sibsp + df.parch + 1
df = df.drop(columns=["alive","who","adult_male","class","embark_town","alone"])
R["cols_after_selection"] = list(df.columns)

# encoding
df["sex"] = df.sex.map({"male":0,"female":1})
df = pd.get_dummies(df, columns=["embarked"], drop_first=True, dtype=int)
R["cols_after_encoding"] = list(df.columns)

# correlation
corr = df.corr(numeric_only=True)
R["corr_target"] = corr["survived"].drop("survived").round(3).sort_values(key=abs, ascending=False).to_dict()
plt.figure(figsize=(7,5.5)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size":8})
plt.title("Correlation matrix (after encoding)"); plt.tight_layout(); plt.savefig("out/corr.png", dpi=150); plt.close()

# normalization
pre = df[["age","fare","family_size"]].describe().loc[["mean","std","min","max"]].round(2)
R["scale_before"]=pre.to_dict()
sc = StandardScaler(); df[["age","fare","family_size"]] = sc.fit_transform(df[["age","fare","family_size"]])
R["scale_after"]=df[["age","fare","family_size"]].describe().loc[["mean","std","min","max"]].round(2).to_dict()
R["final_shape"]=list(df.shape); R["final_missing"]=int(df.isna().sum().sum())
R["final_dtypes"]={c:str(t) for c,t in df.dtypes.items()}
R["head"]=df.head(5).round(3).astype(str).values.tolist(); R["head_cols"]=list(df.columns)
df.to_csv("out/titanic_clean.csv", index=False)

# EDA after
raw = sns.load_dataset("titanic")
fig, ax = plt.subplots(1,2, figsize=(9,3.6))
raw.groupby("sex").survived.mean().mul(100).plot.bar(ax=ax[0], color=["#2E5C8A","#C0504D"]); ax[0].set_title("Survival rate by sex (%)"); ax[0].set_xlabel("")
raw.groupby("pclass").survived.mean().mul(100).plot.bar(ax=ax[1], color="#2E5C8A"); ax[1].set_title("Survival rate by class (%)"); ax[1].set_xlabel("Passenger class")
plt.tight_layout(); plt.savefig("out/eda_after.png", dpi=150); plt.close()
R["surv_sex"]=raw.groupby("sex").survived.mean().mul(100).round(1).to_dict()
R["surv_class"]=raw.groupby("pclass").survived.mean().mul(100).round(1).to_dict()
json.dump(R, open("out/results.json","w"), indent=1, default=str)
print(json.dumps(R, indent=1, default=str))
