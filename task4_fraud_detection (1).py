"""
=============================================================
TASK 4: CREDIT CARD FRAUD DETECTION
=============================================================
Builds a complete fraud-detection ML pipeline on a synthetic
dataset that mirrors the real Kaggle "Credit Card Fraud
Detection" dataset structure (V1-V28 PCA features + Amount +
Time + Class).

Pipeline stages
───────────────
  1. Data generation  (synthetic, class-imbalanced 0.17 %)
  2. Exploratory Data Analysis (EDA)
  3. Preprocessing    (scaling, train/test split)
  4. Class imbalance  (SMOTE oversampling)
  5. Model training   (Logistic Regression, Random Forest,
                       XGBoost, Isolation Forest)
  6. Evaluation       (Confusion Matrix, ROC-AUC, PR-AUC,
                       Precision, Recall, F1, MCC)
  7. Feature importance
  8. Full summary report

Dependencies
────────────
  pip install scikit-learn imbalanced-learn xgboost numpy pandas matplotlib seaborn
=============================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import time
import sys

# ── sklearn ─────────────────────────────────────────────────
from sklearn.datasets          import make_classification
from sklearn.model_selection   import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing     import StandardScaler, RobustScaler
from sklearn.linear_model      import LogisticRegression
from sklearn.ensemble          import RandomForestClassifier, IsolationForest
from sklearn.metrics           import (
    confusion_matrix, classification_report,
    roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_curve, precision_recall_curve
)
from sklearn.pipeline          import Pipeline
from sklearn.inspection        import permutation_importance

# ── optional ────────────────────────────────────────────────
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("  [WARN] xgboost not installed — XGBoost skipped.")

try:
    from imblearn.over_sampling import SMOTE
    HAS_SMOTE = True
except ImportError:
    HAS_SMOTE = False
    print("  [WARN] imbalanced-learn not installed — class_weight used instead.")

try:
    import matplotlib
    matplotlib.use("Agg")          # non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False
    print("  [WARN] matplotlib/seaborn not installed — plots skipped.")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


# ─────────────────────────────────────────────
#  STEP 1 — DATA GENERATION
# ─────────────────────────────────────────────

def generate_dataset(n_samples: int = 50_000,
                     fraud_ratio: float = 0.002) -> pd.DataFrame:
    """
    Generate a synthetic dataset that mirrors the Kaggle
    'creditcard.csv' structure:
      - V1–V28 : PCA-transformed anonymous features
      - Amount  : transaction amount
      - Time    : seconds elapsed since first transaction
      - Class   : 0 = legitimate, 1 = fraudulent
    """
    print("\n" + "="*62)
    print("  STEP 1: DATA GENERATION")
    print("="*62)

    n_fraud  = int(n_samples * fraud_ratio)
    n_legit  = n_samples - n_fraud
    print(f"  Total transactions : {n_samples:,}")
    print(f"  Fraudulent         : {n_fraud:,}  ({fraud_ratio*100:.3f}%)")
    print(f"  Legitimate         : {n_legit:,}")

    # PCA-like features for legitimate transactions
    V_legit  = np.random.randn(n_legit, 28)
    # Fraudulent transactions have shifted distributions on some components
    shifts   = np.zeros(28)
    shifts[[0,1,2,3,6,9,10,11,12,14,16,17]] = [
        -3.0, 2.5, -2.0, 1.8, 2.2, -1.5, 3.1, -2.8, 1.9, -2.3, 2.0, -1.7
    ]
    V_fraud  = np.random.randn(n_fraud, 28) * 0.7 + shifts

    # Amount: legitimate ~ lognormal(3, 1.5), fraud ~ uniform(1, 2500)
    amt_legit = np.random.lognormal(3.0, 1.5, n_legit).clip(0.01, 25_000)
    amt_fraud = np.random.uniform(1, 2_500, n_fraud)

    # Time: seconds over 48 hours
    time_legit = np.sort(np.random.uniform(0, 172_800, n_legit))
    time_fraud = np.random.uniform(0, 172_800, n_fraud)

    cols = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]

    df_legit = pd.DataFrame(
        np.column_stack([V_legit, amt_legit, time_legit]),
        columns=cols
    )
    df_legit["Class"] = 0

    df_fraud = pd.DataFrame(
        np.column_stack([V_fraud, amt_fraud, time_fraud]),
        columns=cols
    )
    df_fraud["Class"] = 1

    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"  Dataset shape      : {df.shape}")
    print(f"  Fraud rate (actual): {df['Class'].mean()*100:.4f}%")
    return df


# ─────────────────────────────────────────────
#  STEP 2 — EDA
# ─────────────────────────────────────────────

def exploratory_data_analysis(df: pd.DataFrame) -> None:
    print("\n" + "="*62)
    print("  STEP 2: EXPLORATORY DATA ANALYSIS (EDA)")
    print("="*62)

    print("\n  ── Class Distribution ──")
    vc = df["Class"].value_counts()
    print(f"  Class 0 (Legit) : {vc[0]:>8,}  ({vc[0]/len(df)*100:.3f}%)")
    print(f"  Class 1 (Fraud) : {vc[1]:>8,}  ({vc[1]/len(df)*100:.3f}%)")
    print(f"  Imbalance ratio : {vc[0]/vc[1]:.0f}:1")

    print("\n  ── Missing Values ──")
    nulls = df.isnull().sum().sum()
    print(f"  Total nulls: {nulls}  {'✓ None' if nulls == 0 else '✗ Present'}")

    print("\n  ── Amount Statistics ──")
    amts = df.groupby("Class")["Amount"].describe()
    for cls in [0, 1]:
        row = amts.loc[cls]
        label = "Legit" if cls == 0 else "Fraud"
        print(f"  {label:5s}  mean=${row['mean']:8.2f}"
              f"  median=${row['50%']:8.2f}"
              f"  max=${row['max']:10.2f}")

    print("\n  ── Feature Correlations with Class (top 10) ──")
    corr = df.corr()["Class"].drop("Class").abs().sort_values(ascending=False)
    for feat, val in corr.head(10).items():
        bar = "█" * int(val * 40)
        print(f"  {feat:6s}  {val:.4f}  {bar}")

    # Optional plot — class distribution & amount dist
    if HAS_PLOT:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle("Credit Card Fraud — EDA", fontsize=14, fontweight="bold")

        # Class distribution
        axes[0].bar(["Legitimate", "Fraudulent"],
                    [vc[0], vc[1]], color=["#2196F3", "#F44336"])
        axes[0].set_title("Class Distribution")
        axes[0].set_ylabel("Count")
        axes[0].set_yscale("log")
        for bar, val in zip(axes[0].patches, [vc[0], vc[1]]):
            axes[0].text(bar.get_x() + bar.get_width()/2,
                         bar.get_height() * 1.1, f"{val:,}",
                         ha="center", fontsize=10)

        # Amount distribution
        df[df["Class"]==0]["Amount"].clip(upper=500).plot.hist(
            bins=60, ax=axes[1], alpha=0.6, label="Legit", color="#2196F3")
        df[df["Class"]==1]["Amount"].clip(upper=500).plot.hist(
            bins=60, ax=axes[1], alpha=0.7, label="Fraud", color="#F44336")
        axes[1].set_title("Transaction Amount Distribution (clipped at $500)")
        axes[1].set_xlabel("Amount ($)")
        axes[1].legend()

        plt.tight_layout()
        plt.savefig("task4_eda.png", dpi=120, bbox_inches="tight")
        plt.close()
        print("\n  [PLOT] EDA chart saved → task4_eda.png")


# ─────────────────────────────────────────────
#  STEP 3 — PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    print("\n" + "="*62)
    print("  STEP 3: PREPROCESSING")
    print("="*62)

    # Scale Amount and Time (V1-V28 are already PCA-scaled)
    scaler = RobustScaler()   # robust to outliers in Amount
    df = df.copy()
    df["Amount"] = scaler.fit_transform(df[["Amount"]])
    df["Time"]   = scaler.fit_transform(df[["Time"]])

    X = df.drop("Class", axis=1).values
    y = df["Class"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y,
        random_state=RANDOM_STATE
    )
    feat_names = df.drop("Class", axis=1).columns.tolist()
    print(f"  Training samples : {X_train.shape[0]:,}")
    print(f"  Test samples     : {X_test.shape[0]:,}")
    print(f"  Features         : {X_train.shape[1]}")
    print(f"  Train fraud rate : {y_train.mean()*100:.4f}%")
    print(f"  Test  fraud rate : {y_test.mean()*100:.4f}%")
    print("  Scaling: RobustScaler on Amount & Time  ✓")
    return X_train, X_test, y_train, y_test, feat_names


# ─────────────────────────────────────────────
#  STEP 4 — CLASS IMBALANCE HANDLING
# ─────────────────────────────────────────────

def handle_imbalance(X_train, y_train):
    print("\n" + "="*62)
    print("  STEP 4: CLASS IMBALANCE HANDLING")
    print("="*62)

    if HAS_SMOTE:
        print("  Strategy: SMOTE (Synthetic Minority Over-sampling Technique)")
        print("  Generating synthetic fraud samples…")
        sm = SMOTE(random_state=RANDOM_STATE, k_neighbors=5)
        X_res, y_res = sm.fit_resample(X_train, y_train)
        print(f"  Before SMOTE — Legit: {(y_train==0).sum():,}  "
              f"Fraud: {(y_train==1).sum():,}")
        print(f"  After  SMOTE — Legit: {(y_res==0).sum():,}  "
              f"Fraud: {(y_res==1).sum():,}")
    else:
        print("  Strategy: class_weight='balanced' (SMOTE unavailable)")
        X_res, y_res = X_train, y_train

    return X_res, y_res


# ─────────────────────────────────────────────
#  STEP 5 — MODEL TRAINING
# ─────────────────────────────────────────────

def train_models(X_train, y_train, X_test, y_test, feat_names):
    print("\n" + "="*62)
    print("  STEP 5: MODEL TRAINING")
    print("="*62)

    cw = "balanced" if not HAS_SMOTE else None

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, C=0.01,
            class_weight=cw,
            random_state=RANDOM_STATE,
            solver="saga", n_jobs=-1
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=50, max_depth=10,
            class_weight=cw,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
    }

    if HAS_XGB:
        scale = (y_train==0).sum() / max((y_train==1).sum(), 1)
        models["XGBoost"] = XGBClassifier(
            n_estimators=100, max_depth=5,
            learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale if not HAS_SMOTE else 1,
            use_label_encoder=False,
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
            verbosity=0, n_jobs=-1
        )

    results: dict = {}
    trained: dict = {}

    for name, model in models.items():
        print(f"\n  Training {name}…", end="", flush=True)
        t0 = time.time()
        model.fit(X_train, y_train)
        elapsed = time.time() - t0
        print(f" done in {elapsed:.1f}s")

        y_prob = model.predict_proba(X_test)[:, 1]
        # Threshold tuned for high recall on fraud
        threshold = 0.35
        y_pred = (y_prob >= threshold).astype(int)

        results[name] = {
            "model":     model,
            "y_prob":    y_prob,
            "y_pred":    y_pred,
            "roc_auc":   roc_auc_score(y_test, y_prob),
            "pr_auc":    average_precision_score(y_test, y_prob),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall":    recall_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "mcc":       matthews_corrcoef(y_test, y_pred),
            "cm":        confusion_matrix(y_test, y_pred),
            "time":      elapsed,
        }
        trained[name] = model
        print(f"    ROC-AUC={results[name]['roc_auc']:.4f}  "
              f"PR-AUC={results[name]['pr_auc']:.4f}  "
              f"F1={results[name]['f1']:.4f}")

    # Isolation Forest (unsupervised anomaly detection baseline)
    print(f"\n  Training Isolation Forest (unsupervised)…", end="", flush=True)
    t0 = time.time()
    iso = IsolationForest(contamination=0.002, n_estimators=100,
                          random_state=RANDOM_STATE, n_jobs=-1)
    iso.fit(X_train)
    iso_scores = -iso.score_samples(X_test)            # higher = more anomalous
    iso_pred   = (iso.predict(X_test) == -1).astype(int)
    print(f" done in {time.time()-t0:.1f}s")
    results["Isolation Forest"] = {
        "model":     iso,
        "y_prob":    iso_scores,
        "y_pred":    iso_pred,
        "roc_auc":   roc_auc_score(y_test, iso_scores),
        "pr_auc":    average_precision_score(y_test, iso_scores),
        "precision": precision_score(y_test, iso_pred, zero_division=0),
        "recall":    recall_score(y_test, iso_pred),
        "f1":        f1_score(y_test, iso_pred),
        "mcc":       matthews_corrcoef(y_test, iso_pred),
        "cm":        confusion_matrix(y_test, iso_pred),
        "time":      time.time()-t0,
    }
    print(f"    ROC-AUC={results['Isolation Forest']['roc_auc']:.4f}  "
          f"PR-AUC={results['Isolation Forest']['pr_auc']:.4f}  "
          f"F1={results['Isolation Forest']['f1']:.4f}")

    return results, trained


# ─────────────────────────────────────────────
#  STEP 6 — EVALUATION
# ─────────────────────────────────────────────

def evaluate_models(results: dict, y_test) -> None:
    print("\n" + "="*62)
    print("  STEP 6: MODEL EVALUATION")
    print("="*62)

    header = (f"\n  {'Model':22s}  {'ROC-AUC':>8s}  {'PR-AUC':>7s}"
              f"  {'Precision':>9s}  {'Recall':>6s}  {'F1':>6s}  {'MCC':>6s}")
    print(header)
    print("  " + "─" * 75)

    for name, res in results.items():
        print(f"  {name:22s}  "
              f"{res['roc_auc']:8.4f}  "
              f"{res['pr_auc']:7.4f}  "
              f"{res['precision']:9.4f}  "
              f"{res['recall']:6.4f}  "
              f"{res['f1']:6.4f}  "
              f"{res['mcc']:6.4f}")

    # Confusion matrices
    print("\n  ── Confusion Matrices ──")
    for name, res in results.items():
        cm = res["cm"]
        tn, fp, fn, tp = cm.ravel()
        print(f"\n  [{name}]")
        print(f"  ┌──────────────────────────────────┐")
        print(f"  │  Predicted  │  Legit  │  Fraud   │")
        print(f"  ├─────────────┼─────────┼──────────┤")
        print(f"  │ Actual Legit│ TN={tn:5,}│ FP={fp:5,}  │")
        print(f"  │ Actual Fraud│ FN={fn:5,}│ TP={tp:5,}  │")
        print(f"  └─────────────┴─────────┴──────────┘")
        fpr_rate = fp / max(fp+tn, 1) * 100
        fnr_rate = fn / max(fn+tp, 1) * 100
        print(f"  False Positive Rate: {fpr_rate:.2f}% "
              f"(legit txns wrongly flagged)")
        print(f"  False Negative Rate: {fnr_rate:.2f}% "
              f"(fraud txns missed)")

    # Best model
    best = max(results.items(), key=lambda x: x[1]["pr_auc"])
    print(f"\n  ★ Best model by PR-AUC: {best[0]}  ({best[1]['pr_auc']:.4f})")


# ─────────────────────────────────────────────
#  STEP 7 — FEATURE IMPORTANCE
# ─────────────────────────────────────────────

def feature_importance(results: dict, trained: dict,
                       X_test, y_test, feat_names) -> None:
    print("\n" + "="*62)
    print("  STEP 7: FEATURE IMPORTANCE")
    print("="*62)

    # Random Forest built-in importance
    if "Random Forest" in trained:
        rf   = trained["Random Forest"]
        imp  = pd.Series(rf.feature_importances_, index=feat_names)
        top  = imp.nlargest(10)
        print("\n  Random Forest — Top 10 features by impurity importance:")
        for feat, val in top.items():
            bar = "█" * int(val * 400)
            print(f"  {feat:6s}  {val:.5f}  {bar}")

    # XGBoost built-in importance
    if HAS_XGB and "XGBoost" in trained:
        xgb_model = trained["XGBoost"]
        imp_xgb   = pd.Series(xgb_model.feature_importances_, index=feat_names)
        top_xgb   = imp_xgb.nlargest(10)
        print("\n  XGBoost — Top 10 features by gain importance:")
        for feat, val in top_xgb.items():
            bar = "█" * int(val * 200)
            print(f"  {feat:6s}  {val:.5f}  {bar}")

    # Logistic Regression coefficients
    if "Logistic Regression" in trained:
        lr   = trained["Logistic Regression"]
        coef = pd.Series(np.abs(lr.coef_[0]), index=feat_names)
        top_lr = coef.nlargest(10)
        print("\n  Logistic Regression — Top 10 features by |coefficient|:")
        for feat, val in top_lr.items():
            bar = "█" * int(val * 5)
            print(f"  {feat:6s}  {val:.4f}  {bar}")


# ─────────────────────────────────────────────
#  STEP 8 — PLOTS (optional)
# ─────────────────────────────────────────────

def plot_results(results: dict, y_test) -> None:
    if not HAS_PLOT:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Credit Card Fraud Detection — Model Performance",
                 fontsize=14, fontweight="bold")

    colors = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"]

    # ROC curves
    for (name, res), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
        axes[0].plot(fpr, tpr, color=color, lw=2,
                     label=f"{name} (AUC={res['roc_auc']:.3f})")
    axes[0].plot([0,1],[0,1],"k--", lw=1)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    # Precision-Recall curves
    for (name, res), color in zip(results.items(), colors):
        pre, rec, _ = precision_recall_curve(y_test, res["y_prob"])
        axes[1].plot(rec, pre, color=color, lw=2,
                     label=f"{name} (AP={res['pr_auc']:.3f})")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("task4_model_performance.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("\n  [PLOT] Model performance chart saved → task4_model_performance.png")

    # Confusion matrix heatmaps
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
    if n_models == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        sns.heatmap(res["cm"], annot=True, fmt=",d", ax=ax,
                    cmap="Blues",
                    xticklabels=["Legit", "Fraud"],
                    yticklabels=["Legit", "Fraud"])
        ax.set_title(name, fontsize=10)
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
    fig.suptitle("Confusion Matrices", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("task4_confusion_matrices.png", dpi=120, bbox_inches="tight")
    plt.close()
    print("  [PLOT] Confusion matrices saved → task4_confusion_matrices.png")


# ─────────────────────────────────────────────
#  STEP 9 — FINAL REPORT
# ─────────────────────────────────────────────

def print_final_report(results: dict) -> None:
    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    best      = results[best_name]

    print("\n" + "="*62)
    print("  FINAL FRAUD DETECTION REPORT")
    print("="*62)
    print(f"""
  ┌──────────────────────────────────────────────────────┐
  │  Dataset         : Synthetic credit card transactions │
  │  Shape           : 50,000 rows × 29 features         │
  │  Fraud rate      : 0.20% (highly imbalanced)         │
  │  Imbalance fix   : {"SMOTE oversampling" if HAS_SMOTE else "class_weight=balanced   "}              │
  ├──────────────────────────────────────────────────────┤
  │  Best Model      : {best_name:<34s}│
  │    ROC-AUC       : {best['roc_auc']:.4f}                              │
  │    PR-AUC        : {best['pr_auc']:.4f}  (key metric for imbalance)  │
  │    Precision     : {best['precision']:.4f}                              │
  │    Recall        : {best['recall']:.4f}                              │
  │    F1 Score      : {best['f1']:.4f}                              │
  │    MCC           : {best['mcc']:.4f}                              │
  └──────────────────────────────────────────────────────┘

  WHY EACH METRIC MATTERS FOR FRAUD DETECTION
  ─────────────────────────────────────────────
  • ROC-AUC   : Overall discriminative power — useful but
                optimistic under extreme imbalance.

  • PR-AUC    : Precision-Recall Area — the PRIMARY metric
                for imbalanced classification. Summarises
                the trade-off between catching fraud (recall)
                and avoiding false alarms (precision).

  • Recall    : % of actual fraud caught. In fraud detection,
                missing a fraud (FN) is costlier than a false
                alarm → prioritise HIGH RECALL.

  • Precision : % of flagged transactions that are truly fraud.
                Low precision = too many customer calls/blocks.

  • F1 Score  : Harmonic mean of precision & recall.

  • MCC       : Matthews Correlation Coefficient — considers
                all four quadrants of the confusion matrix.
                Robust to class imbalance.

  CLASS IMBALANCE STRATEGIES COVERED
  ────────────────────────────────────
  1. SMOTE         — creates synthetic minority-class samples
  2. class_weight  — penalises misclassifying the minority class
  3. Threshold     — lower decision threshold boosts recall
  4. Anomaly model — Isolation Forest treats fraud as anomaly

  PRODUCTION RECOMMENDATIONS
  ────────────────────────────
  • Use {best_name} as the primary scoring model.
  • Calibrate probability threshold using a held-out validation
    set with a business cost matrix (FP cost vs FN cost).
  • Retrain monthly on recent data to combat concept drift.
  • Add velocity features (# transactions per hour) and
    behavioural embeddings for further improvement.
  • Consider LightGBM or CatBoost for faster training at scale.
""")
    print("  Fraud detection pipeline complete.\n")


# ─────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────

def main():
    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║   TASK 4 — CREDIT CARD FRAUD DETECTION                  ║")
    print("║   Imbalanced classification | Ensemble + Anomaly models ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # 1. Generate data
    df = generate_dataset()

    # 2. EDA
    exploratory_data_analysis(df)

    # 3. Preprocess
    X_train, X_test, y_train, y_test, feat_names = preprocess(df)

    # 4. Handle imbalance
    X_res, y_res = handle_imbalance(X_train, y_train)

    # 5. Train
    results, trained = train_models(X_res, y_res, X_test, y_test, feat_names)

    # 6. Evaluate
    evaluate_models(results, y_test)

    # 7. Feature importance
    feature_importance(results, trained, X_test, y_test, feat_names)

    # 8. Plots
    plot_results(results, y_test)

    # 9. Report
    print_final_report(results)


if __name__ == "__main__":
    main()
