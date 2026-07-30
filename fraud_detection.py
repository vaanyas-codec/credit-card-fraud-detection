import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")
import sklearn, xgboost, imblearn, pandas, numpy
print(sklearn.__version__)
print(xgboost.__version__)
print(imblearn.__version__)
print(pandas.__version__)
print(numpy.__version__)

# Note: pd.DataFrame.to_excel() requires the 'openpyxl' package.


from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay, roc_auc_score,
    roc_curve, average_precision_score, precision_recall_curve
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from xgboost import XGBClassifier

# ─────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING & ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
data = pd.read_csv("creditcard.csv")
df = pd.DataFrame(data)

print("=" * 70)
print("SECTION 1: RAW DATASET OVERVIEW")
print("=" * 70)
print(f"\nShape: {df.shape}")
print(f"\nHead:\n{df.head()}")
print(f"\nInfo:")
df.info()
print(f"\nDescriptive Statistics:\n{df.describe()}")
print(f"\nClass Distribution (Raw):\n{df['Class'].value_counts()}")
print(f"Fraud Rate: {df['Class'].mean() * 100:.4f}%")

# ─────────────────────────────────────────────────────────────────────────────
# 2. TRAIN / TEST SPLIT  (done BEFORE any fitting to prevent data leakage)
# ─────────────────────────────────────────────────────────────────────────────
x = df.drop(columns=["Class"])
y = df["Class"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)
x_train = x_train.copy()
x_test  = x_test.copy()

# ─────────────────────────────────────────────────────────────────────────────
# 3. FEATURE ENGINEERING  (Time → Hour + Day)
# ─────────────────────────────────────────────────────────────────────────────
for split in [x_train, x_test]:
    split["Hour"] = (split["Time"] % 86400) // 3600
    split["Day"]  = split["Time"] // 86400

x_train.drop(columns=["Time"], inplace=True)
x_test.drop(columns=["Time"],  inplace=True)

# ─────────────────────────────────────────────────────────────────────────────
# 4. HYBRID PREPROCESSING PIPELINE
#    Step A – IQR capping (Amount only, fit on train)
#    Step B – StandardScaler  (Amount, Hour, Day)
#    Step C – SMOTE oversampling (applied to training set only)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 2: HYBRID PREPROCESSING PIPELINE")
print("=" * 70)

# Step A: IQR capping
Q1  = x_train["Amount"].quantile(0.25)
Q3  = x_train["Amount"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

x_train["Amount"] = x_train["Amount"].clip(lower_bound, upper_bound)
x_test["Amount"]  = x_test["Amount"].clip(lower_bound, upper_bound)
print(f"\nIQR Capping  →  Lower: {lower_bound:.2f}  |  Upper: {upper_bound:.2f}")

# Step B: StandardScaler
scaler_amount = StandardScaler()
scaler_time   = StandardScaler()

x_train[["Amount"]]        = scaler_amount.fit_transform(x_train[["Amount"]])
x_test[["Amount"]]         = scaler_amount.transform(x_test[["Amount"]])
x_train[["Hour", "Day"]]   = scaler_time.fit_transform(x_train[["Hour", "Day"]])
x_test[["Hour", "Day"]]    = scaler_time.transform(x_test[["Hour", "Day"]])

print(f"\nStandardScaler applied to Amount, Hour, Day.")

# Step C: SMOTE (only on training data)
smote = SMOTE(random_state=42, k_neighbors=5)
x_train_sm, y_train_sm = smote.fit_resample(x_train, y_train)

print(f"\nClass distribution BEFORE SMOTE:\n{y_train.value_counts()}")
print(f"\nClass distribution AFTER  SMOTE:\n{pd.Series(y_train_sm).value_counts()}")
print(f"\nDataset shapes  →  x_train: {x_train_sm.shape}  |  x_test: {x_test.shape}")

# Sanity checks
assert x_train.isnull().sum().sum() == 0, "Missing values in train!"
assert x_test.isnull().sum().sum()  == 0, "Missing values in test!"

# ─────────────────────────────────────────────────────────────────────────────
# 5. FEATURE SELECTION  (using Random Forest importance as a selector)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 3: FEATURE SELECTION")
print("=" * 70)

selector_rf = RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                     random_state=42, n_jobs=-1)
selector_rf.fit(x_train_sm, y_train_sm)

importances  = pd.Series(selector_rf.feature_importances_, index=x_train_sm.columns)
top_features = importances.nlargest(20).index.tolist()

print(f"\nTop 20 features by importance:\n{importances.nlargest(20)}")

# All subsequent models use full feature set for fair comparison;
# importance data is used for visualization and the paper's analysis.

# ─────────────────────────────────────────────────────────────────────────────
# 6. VISUALIZATION
# ─────────────────────────────────────────────────────────────────────────────
train_temp = pd.concat([x_train, y_train], axis=1)
fraud_only  = train_temp[train_temp["Class"] == 1]
normal_only = train_temp[train_temp["Class"] == 0]

# 6a – Class Distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (split_y, title) in zip(
    axes,
    [(y_train, "Training Set"), (y_test, "Testing Set")]
):
    counts = split_y.value_counts()
    ax.bar(["Normal", "Fraud"], counts.values, color=["steelblue", "crimson"])
    ax.set_title(f"Class Distribution — {title}", fontsize=13, fontweight="bold")
    ax.set_ylabel("Transaction Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 50, f"{v:,}", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig("fig1_class_distribution.jpg", dpi=300)
plt.show()

# 6b – Amount Distribution Before vs After
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(df["Amount"], bins=60, color="steelblue", edgecolor="white")
axes[0].set_title("Amount Distribution — Before Preprocessing", fontweight="bold")
axes[0].set_xlabel("Amount (USD)")
axes[0].set_ylabel("Frequency")

axes[1].hist(x_train["Amount"], bins=60, color="darkorange", edgecolor="white")
axes[1].set_title("Amount Distribution — After IQR Capping + Scaling", fontweight="bold")
axes[1].set_xlabel("Scaled Amount")
axes[1].set_ylabel("Frequency")
plt.tight_layout()
plt.savefig("fig2_amount_distribution.jpg", dpi=300)
plt.show()

# 6c – Class balance BEFORE vs AFTER SMOTE
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, (ys, title, colors) in zip(
    axes,
    [
        (y_train, "Before SMOTE", ["steelblue", "crimson"]),
        (pd.Series(y_train_sm), "After SMOTE", ["steelblue", "tomato"]),
    ],
):
    counts = ys.value_counts()
    ax.bar(["Normal", "Fraud"], counts.values, color=colors)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 100, f"{v:,}", ha="center")
plt.suptitle("Class Imbalance: Before vs After SMOTE", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("fig3_smote_comparison.jpg", dpi=300)
plt.show()

# 6d – Fraud Probability Over Hour
fraud_prob = train_temp.groupby("Hour")["Class"].mean()
plt.figure(figsize=(10, 4))
plt.plot(fraud_prob.index, fraud_prob.values, marker="o", color="crimson")
plt.fill_between(fraud_prob.index, fraud_prob.values, alpha=0.2, color="crimson")
plt.xlabel("Hour of Day (Scaled)")
plt.ylabel("Fraud Probability")
plt.title("Fraud Probability Across Hours", fontweight="bold")
plt.tight_layout()
plt.savefig("fig4_fraud_prob_hour.jpg", dpi=300)
plt.show()

# 6e – Hourly and Daily Fraud Counts
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (col, title) in zip(
    axes,
    [("Hour", "Hour of Day (Scaled)"), ("Day", "Day (Scaled)")]
):
    counts = fraud_only.groupby(col)["Class"].count()
    ax.bar(counts.index, counts.values, color="darkorange")
    ax.set_xlabel(title)
    ax.set_ylabel("Fraud Transaction Count")
    ax.set_title(f"Fraud Count by {title.split(' ')[0]}", fontweight="bold")
plt.tight_layout()
plt.savefig("fig5_fraud_by_time.jpg", dpi=300)
plt.show()

# 6f – Correlation Heatmap
plt.figure(figsize=(18, 14))
sns.heatmap(x_train.corr(), cmap="coolwarm", center=0, linewidths=0.4,
            annot=False, fmt=".1f")
plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("fig6_correlation_heatmap.jpg", dpi=300)
plt.show()

# 6g – Feature Importance (Top 20)
plt.figure(figsize=(10, 7))
importances.nlargest(20).sort_values().plot(kind="barh", color="steelblue")
plt.title("Top 20 Feature Importances (Random Forest)", fontweight="bold")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("fig7_feature_importance.jpg", dpi=300)
plt.show()

# 6h – Behavioural Differences (Fraud vs Normal) for key features
key_features = ["Amount", "V4", "V11", "V14", "V17"]
fig, axes = plt.subplots(1, len(key_features), figsize=(16, 6))
for ax, feat in zip(axes, key_features):
    ax.boxplot(
        [normal_only[feat], fraud_only[feat]],
        labels=["Normal", "Fraud"],
        patch_artist=True,
        boxprops=dict(facecolor="steelblue"),
        medianprops=dict(color="white", linewidth=2),
    )
    ax.set_title(feat, fontweight="bold")
    ax.set_ylabel(feat if feat == "Amount" else "PCA Component Value")
plt.suptitle("Behavioural Differences: Normal vs Fraud Transactions", fontsize=13,
             fontweight="bold")
plt.tight_layout()
plt.savefig("fig8_behavioural_differences.jpg", dpi=300)
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 7. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_model(name, model, x_tr, y_tr, x_te, y_te):
    """
    Fits model, predicts, and returns a metrics dict.
    Also prints a formatted summary block.
    """
    model.fit(x_tr, y_tr)
    y_pred      = model.predict(x_te)
    y_prob      = (model.predict_proba(x_te)[:, 1]
                   if hasattr(model, "predict_proba")
                   else None)

    metrics = {
        "Model":     name,
        "Accuracy":  accuracy_score(y_te, y_pred),
        "Precision": precision_score(y_te, y_pred, zero_division=0),
        "Recall":    recall_score(y_te, y_pred),
        "F1":        f1_score(y_te, y_pred),
        "ROC-AUC":   roc_auc_score(y_te, y_prob) if y_prob is not None else None,
        "PR-AUC":    average_precision_score(y_te, y_prob) if y_prob is not None else None,
    }

    print(f"\n{'─'*60}")
    print(f"  {name}")
    print(f"{'─'*60}")
    print(f"  Accuracy  : {metrics['Accuracy']:.4f}")
    print(f"  Precision : {metrics['Precision']:.4f}")
    print(f"  Recall    : {metrics['Recall']:.4f}")
    print(f"  F1-Score  : {metrics['F1']:.4f}")
    if metrics["ROC-AUC"]:
        print(f"  ROC-AUC   : {metrics['ROC-AUC']:.4f}")
        print(f"  PR-AUC    : {metrics['PR-AUC']:.4f}")

    # Confusion matrix
    cm      = confusion_matrix(y_te, y_pred)
    cm_disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                     display_labels=["Normal", "Fraud"])
    fig, ax = plt.subplots(figsize=(5, 4))
    cm_disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {name}", fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"confusion_{name.replace(' ', '_').lower()}.jpg", dpi=300)
    plt.show()

    return metrics, model, y_prob


print("\n" + "=" * 70)
print("SECTION 4: MODEL BUILDING & EVALUATION")
print("=" * 70)

all_metrics = []
roc_data    = {}  # for combined ROC plot

# ── 7a  Logistic Regression ──────────────────────────────────────────────────
lr_model = LogisticRegression(class_weight="balanced", random_state=42,
                               max_iter=1000, solver="lbfgs")
m, _, prob = evaluate_model("Logistic Regression",
                             lr_model, x_train_sm, y_train_sm, x_test, y_test)
all_metrics.append(m)
roc_data["Logistic Regression"] = prob

# ── 7b  Decision Tree ────────────────────────────────────────────────────────
dt_model = DecisionTreeClassifier(class_weight="balanced", random_state=42,
                                   max_depth=10)
m, _, prob = evaluate_model("Decision Tree",
                             dt_model, x_train_sm, y_train_sm, x_test, y_test)
all_metrics.append(m)
roc_data["Decision Tree"] = prob

# ── 7c  Random Forest ────────────────────────────────────────────────────────
rf_model = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                   random_state=42, n_jobs=-1, max_depth=20)
m, _, prob = evaluate_model("Random Forest",
                             rf_model, x_train_sm, y_train_sm, x_test, y_test)
all_metrics.append(m)
roc_data["Random Forest"] = prob

# ── 7d  XGBoost  (NEW — most impactful addition) ─────────────────────────────
fraud_count  = (y_train_sm == 1).sum()
normal_count = (y_train_sm == 0).sum()
scale_pos    = normal_count / fraud_count          # still useful even post-SMOTE

xgb_model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos,
    use_label_encoder=False,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)
m, _, prob = evaluate_model("XGBoost",
                             xgb_model, x_train_sm, y_train_sm, x_test, y_test)
all_metrics.append(m)
roc_data["XGBoost"] = prob

# ─────────────────────────────────────────────────────────────────────────────
# 7e. ABLATION STUDY — BASELINE WITHOUT SMOTE
#     Trains the same four classifiers directly on the imbalanced training set
#     (skipping SMOTE oversampling) to quantify the actual contribution of the
#     hybrid preprocessing pipeline. IQR capping + StandardScaler are still
#     applied (x_train / y_train, NOT x_train_sm / y_train_sm), isolating
#     SMOTE specifically as the ablated component.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 4B: ABLATION — BASELINE WITHOUT SMOTE")
print("=" * 70)

baseline_metrics = []
baseline_roc_data = {}

# Fresh, unfitted clones so the SMOTE-trained models above are untouched
lr_baseline = LogisticRegression(class_weight="balanced", random_state=42,
                                  max_iter=1000, solver="lbfgs")
dt_baseline = DecisionTreeClassifier(class_weight="balanced", random_state=42,
                                      max_depth=10)
rf_baseline = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                      random_state=42, n_jobs=-1, max_depth=20)

# scale_pos_weight recalculated on the ORIGINAL imbalanced training ratio
fraud_count_base  = (y_train == 1).sum()
normal_count_base = (y_train == 0).sum()
scale_pos_base    = normal_count_base / fraud_count_base

xgb_baseline = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_base,
    use_label_encoder=False,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1,
    verbosity=0,
)

baseline_models = {
    "Logistic Regression (No SMOTE)": lr_baseline,
    "Decision Tree (No SMOTE)":       dt_baseline,
    "Random Forest (No SMOTE)":       rf_baseline,
    "XGBoost (No SMOTE)":             xgb_baseline,
}

for name, model in baseline_models.items():
    m, _, prob = evaluate_model(name, model, x_train, y_train, x_test, y_test)
    baseline_metrics.append(m)
    baseline_roc_data[name] = prob

baseline_df = pd.DataFrame(baseline_metrics).set_index("Model")
baseline_df = (baseline_df * 100).round(2)

# ─────────────────────────────────────────────────────────────────────────────
# 8. RESULTS SUMMARY TABLE
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 5: COMPARATIVE RESULTS SUMMARY")
print("=" * 70)

results_df = pd.DataFrame(all_metrics)
results_df = results_df.set_index("Model")
results_df = (results_df * 100).round(2)          # convert to percentages
print(f"\n{results_df.to_string()}")
print(f"\n(All values in %)")

# Saved separately as its own file (not embedded in the manuscript body) —
# this becomes "Table 1: Comparative model performance" in the paper.
results_df.to_excel("table1_model_performance.xlsx")
print("\nSaved: table1_model_performance.xlsx  (submit as separate table file)")

# Best model
best_model = results_df["F1"].idxmax()
print(f"\n★  Best Model by F1-Score: {best_model}  "
      f"(F1 = {results_df.loc[best_model, 'F1']:.2f}%)")

# ─────────────────────────────────────────────────────────────────────────────
# 8b. SMOTE vs NO-SMOTE COMPARISON TABLE
#     This is the table that supports the abstract's recall-improvement claim.
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 5B: SMOTE vs NO-SMOTE — SIDE-BY-SIDE COMPARISON")
print("=" * 70)

model_names = ["Logistic Regression", "Decision Tree", "Random Forest", "XGBoost"]
comparison_rows = []
for name in model_names:
    with_smote    = results_df.loc[name]
    without_smote = baseline_df.loc[f"{name} (No SMOTE)"]
    recall_delta  = with_smote["Recall"] - without_smote["Recall"]
    recall_pct_improvement = (recall_delta / without_smote["Recall"]) * 100 if without_smote["Recall"] > 0 else float("nan")
    comparison_rows.append({
        "Model": name,
        "Recall (No SMOTE)":  without_smote["Recall"],
        "Recall (SMOTE)":     with_smote["Recall"],
        "Recall Δ (pp)":      round(recall_delta, 2),
        "Recall % Improvement": round(recall_pct_improvement, 2),
        "F1 (No SMOTE)":      without_smote["F1"],
        "F1 (SMOTE)":         with_smote["F1"],
        "PR-AUC (No SMOTE)":  without_smote["PR-AUC"],
        "PR-AUC (SMOTE)":     with_smote["PR-AUC"],
    })

comparison_df = pd.DataFrame(comparison_rows).set_index("Model")
print(f"\n{comparison_df.to_string()}")
print("\n(All values in %; Δ = SMOTE minus No-SMOTE, in percentage points)")

comparison_df.to_csv("table_smote_ablation.csv")
comparison_df.to_excel("table2_smote_ablation.xlsx")
print("\nSaved: table_smote_ablation.csv  and  table2_smote_ablation.xlsx  (submit as separate table file)")

# 8c – Ablation visualization: grouped bar chart, Recall and F1 only
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
x_pos_abl = np.arange(len(model_names))
width_abl = 0.35

axes[0].bar(x_pos_abl - width_abl/2, comparison_df["Recall (No SMOTE)"], width_abl,
            label="No SMOTE", color="#C44E52")
axes[0].bar(x_pos_abl + width_abl/2, comparison_df["Recall (SMOTE)"], width_abl,
            label="With SMOTE", color="#4C72B0")
axes[0].set_xticks(x_pos_abl)
axes[0].set_xticklabels(model_names, rotation=15, ha="right")
axes[0].set_ylabel("Recall (%)")
axes[0].set_title("Recall: SMOTE vs No-SMOTE", fontweight="bold")
axes[0].legend()
axes[0].grid(axis="y", alpha=0.3)

axes[1].bar(x_pos_abl - width_abl/2, comparison_df["F1 (No SMOTE)"], width_abl,
            label="No SMOTE", color="#C44E52")
axes[1].bar(x_pos_abl + width_abl/2, comparison_df["F1 (SMOTE)"], width_abl,
            label="With SMOTE", color="#4C72B0")
axes[1].set_xticks(x_pos_abl)
axes[1].set_xticklabels(model_names, rotation=15, ha="right")
axes[1].set_ylabel("F1-Score (%)")
axes[1].set_title("F1-Score: SMOTE vs No-SMOTE", fontweight="bold")
axes[1].legend()
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("fig13_smote_ablation.jpg", dpi=300)
plt.show()
print("\nSaved figure: fig13_smote_ablation.png  (insert into paper, Methodology or Results section)")

# ─────────────────────────────────────────────────────────────────────────────
# 9. COMPARATIVE VISUALIZATIONS
# ─────────────────────────────────────────────────────────────────────────────

# 9a – Grouped bar chart of all metrics
metrics_plot = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
plot_df = results_df[metrics_plot].reset_index()

x_pos = np.arange(len(metrics_plot))
width = 0.18
colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

fig, ax = plt.subplots(figsize=(14, 6))
for i, (_, row) in enumerate(plot_df.iterrows()):
    ax.bar(x_pos + i * width, row[metrics_plot].values, width,
           label=row["Model"], color=colors[i])

ax.set_xticks(x_pos + width * 1.5)
ax.set_xticklabels(metrics_plot, fontsize=11)
ax.set_ylabel("Score (%)", fontsize=12)
ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.set_ylim(0, 110)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("fig9_model_comparison.jpg", dpi=300)
plt.show()

# 9b – Combined ROC Curves
fig, ax = plt.subplots(figsize=(8, 7))
line_colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
for (model_name, probs), color in zip(roc_data.items(), line_colors):
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc_val     = roc_auc_score(y_test, probs)
    ax.plot(fpr, tpr, lw=2, color=color,
            label=f"{model_name}  (AUC = {auc_val:.4f})")

ax.plot([0, 1], [0, 1], "k--", lw=1.2)
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig10_roc_curves.jpg", dpi=300)
plt.show()

# 9c – Precision-Recall Curves (more informative for imbalanced datasets)
fig, ax = plt.subplots(figsize=(8, 7))
for (model_name, probs), color in zip(roc_data.items(), line_colors):
    precision, recall, _ = precision_recall_curve(y_test, probs)
    pr_auc               = average_precision_score(y_test, probs)
    ax.plot(recall, precision, lw=2, color=color,
            label=f"{model_name}  (PR-AUC = {pr_auc:.4f})")

ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Curves — All Models", fontsize=14, fontweight="bold")
ax.legend(loc="upper right", fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("fig11_pr_curves.jpg", dpi=300)
plt.show()

# 9d – Radar / Spider chart for visual abstract in the paper
from matplotlib.patches import FancyArrowPatch
categories  = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"]
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]                 # close the polygon

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
for i, (_, row) in enumerate(plot_df.iterrows()):
    values = row[categories].values.tolist()
    values += values[:1]
    ax.plot(angles, values, lw=2, color=colors[i], label=row["Model"])
    ax.fill(angles, values, alpha=0.07, color=colors[i])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11)
ax.set_title("Model Performance Radar Chart (%)", fontsize=13,
             fontweight="bold", pad=20)
ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=10)
plt.tight_layout()
plt.savefig("fig12_radar_chart.jpg", dpi=300)
plt.show()

# ─────────────────────────────────────────────────────────────────────────────
# 10. CROSS-VALIDATION (additional robustness for the paper)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 6: 5-FOLD STRATIFIED CROSS-VALIDATION (on SMOTE-balanced data)")
print("=" * 70)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_models = {
    "Logistic Regression": LogisticRegression(class_weight="balanced",
                                               max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(class_weight="balanced",
                                                   max_depth=10, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200,
                                                   class_weight="balanced",
                                                   random_state=42, n_jobs=-1),
    "XGBoost":             XGBClassifier(n_estimators=300, learning_rate=0.05,
                                          max_depth=6, subsample=0.8,
                                          colsample_bytree=0.8,
                                          use_label_encoder=False,
                                          eval_metric="aucpr",
                                          random_state=42, n_jobs=-1,
                                          verbosity=0),
}

cv_results = {}
for name, clf in cv_models.items():
    scores = cross_val_score(clf, x_train_sm, y_train_sm,
                             cv=cv, scoring="f1", n_jobs=-1)
    cv_results[name] = scores
    print(f"\n  {name}")
    print(f"    F1 per fold : {np.round(scores * 100, 2)}")
    print(f"    Mean F1     : {scores.mean() * 100:.2f}%  ±  {scores.std() * 100:.2f}%")

# ─────────────────────────────────────────────────────────────────────────────
# 11. DEPLOYMENT / REAL-WORLD PIPELINE NOTE  (NBFC context)
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("SECTION 7: REAL-WORLD DEPLOYMENT CONTEXT")
print("=" * 70)
print("""
  Proposed Real-Time Fraud Detection Pipeline for NBFCs:
  ────────────────────────────────────────────────────────
  1. Transaction Event   →  raw payload from LOS / CBS
  2. Feature Extraction  →  Hour, Day derivation from timestamp
  3. Preprocessing       →  IQR capping → StandardScaler
  4. SMOTE (offline)     →  applied during model retraining only
  5. XGBoost Inference   →  low-latency single-row inference (tree-based
                             models are fast at prediction time; treat any
                             specific millisecond figure as illustrative
                             unless separately benchmarked on target hardware)
  6. Risk Scoring        →  probability threshold (default 0.5, tunable)
  7. Alert / Block       →  routed to fraud analyst queue or auto-block
  8. Feedback Loop       →  analyst decisions fed back for retraining

  Model persistence:  joblib / ONNX export for production serving.
  Retraining cadence: Monthly or on drift detection (PSI > 0.2).
""")

# ─────────────────────────────────────────────────────────────────────────────
# 12. FINAL SUMMARY
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("FINAL RESULTS TABLE (for Paper)")
print("=" * 70)

final_table = results_df.copy()
final_table.index.name = "Model"
print(f"\n{final_table.to_string()}\n")
print("All metrics expressed as percentages (%)\n")

print("Figures saved:")
for i, fig_name in enumerate([
    "fig1_class_distribution.jpg",
    "fig2_amount_distribution.jpg",
    "fig3_smote_comparison.jpg",
    "fig4_fraud_prob_hour.jpg",
    "fig5_fraud_by_time.jpg",
    "fig6_correlation_heatmap.jpg",
    "fig7_feature_importance.jpg",
    "fig8_behavioural_differences.jpg",
    "fig9_model_comparison.jpg",
    "fig10_roc_curves.jpg",
    "fig11_pr_curves.jpg",
    "fig12_radar_chart.jpg",
    "fig13_smote_ablation.jpg",
], 1):
    print(f"  Figure {i:2d}  →  {fig_name}")

print("\nTables saved (for separate submission per JYI guidelines):")
for i, table_name in enumerate([
    "table1_model_performance.xlsx",
    "table2_smote_ablation.xlsx",
], 1):
    print(f"  Table {i:2d}  →  {table_name}")