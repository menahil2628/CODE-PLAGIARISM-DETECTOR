"""
04_train_models.py — MAXIMUM ACCURACY VERSION
===============================================
XGBoost + LightGBM + Stacking + Advanced Features
"""

import pandas as pd
import numpy as np
import os, joblib, warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               StackingClassifier, ExtraTreesClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import (train_test_split, StratifiedKFold, cross_val_score)
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                             precision_score, recall_score,
                             classification_report, confusion_matrix)

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.combine import SMOTETomek
    SMOTE_OK = True
except ImportError:
    SMOTE_OK = False
    print("[WARN] pip install imbalanced-learn")

try:
    from xgboost import XGBClassifier
    XGB_OK = True
except ImportError:
    XGB_OK = False

try:
    from lightgbm import LGBMClassifier
    LGB_OK = True
except ImportError:
    LGB_OK = False

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

CSV_PATH   = "archive\\cheating_features_dataset.csv"
MODEL_DIR  = "models"
OUTPUT_DIR = "outputs"
os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_and_engineer(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    print(f"[INFO] Original shape: {df.shape}")

    label_col = None
    for c in ["Label","label","plagiarism","class","target"]:
        if c in df.columns:
            label_col = c
            break
    if label_col is None:
        label_col = df.columns[-1]

    feature_cols = [c for c in df.columns if c != label_col]
    X = df[feature_cols].fillna(0).copy()
    y = df[label_col].astype(int)
    print(f"[INFO] Class dist — 0:{sum(y==0)}  1:{sum(y==1)}\n")

    cols = X.columns.tolist()

    # Similarity features
    sim_cols = [c for c in cols if any(k in c.lower() for k in
                ["sim","similar","jaccard","token","levenshtein","ast"])]
    if sim_cols:
        X["avg_similarity"]  = X[sim_cols].mean(axis=1)
        X["max_similarity"]  = X[sim_cols].max(axis=1)
        X["min_similarity"]  = X[sim_cols].min(axis=1)
        X["std_similarity"]  = X[sim_cols].std(axis=1).fillna(0)
        X["sim_range"]       = X["max_similarity"] - X["min_similarity"]
        X["high_sim_count"]  = (X[sim_cols] > 0.8).sum(axis=1)
        X["very_high_sim"]   = (X[sim_cols] > 0.95).sum(axis=1)
        X["plagiarism_score"]= X["avg_similarity"]*0.5 + X["max_similarity"]*0.3 + X["high_sim_count"]/max(len(sim_cols),1)*0.2

    # Length features
    len_cols = [c for c in cols if "length" in c.lower()]
    if len(len_cols) >= 2:
        X["length_ratio"]     = X[len_cols[0]] / (X[len_cols[1]] + 1e-9)
        X["length_diff"]      = abs(X[len_cols[0]] - X[len_cols[1]])
        X["length_min_ratio"] = X[len_cols].min(axis=1) / (X[len_cols].max(axis=1) + 1e-9)

    # Function features
    func_cols = [c for c in cols if "function" in c.lower()]
    if len(func_cols) >= 2:
        X["func_ratio"] = X[func_cols[0]] / (X[func_cols[1]] + 1e-9)
        X["func_diff"]  = abs(X[func_cols[0]] - X[func_cols[1]])
        X["func_same"]  = (X[func_cols[0]] == X[func_cols[1]]).astype(int)

    # Variable features
    var_cols = [c for c in cols if "variable" in c.lower()]
    if len(var_cols) >= 2:
        X["var_ratio"] = X[var_cols[0]] / (X[var_cols[1]] + 1e-9)
        X["var_diff"]  = abs(X[var_cols[0]] - X[var_cols[1]])

    # Cyclomatic features
    cyc_cols = [c for c in cols if "cyclo" in c.lower()]
    if len(cyc_cols) >= 2:
        X["cyclo_ratio"] = X[cyc_cols[0]] / (X[cyc_cols[1]] + 1e-9)
        X["cyclo_diff"]  = abs(X[cyc_cols[0]] - X[cyc_cols[1]])
        X["cyclo_same"]  = (X[cyc_cols[0]] == X[cyc_cols[1]]).astype(int)

    # Comment features
    com_cols = [c for c in cols if "comment" in c.lower()]
    if len(com_cols) >= 2:
        X["comment_diff"]      = abs(X[com_cols[0]] - X[com_cols[1]])
        X["comment_both_zero"] = ((X[com_cols[0]]==0) & (X[com_cols[1]]==0)).astype(int)

    print(f"[INFO] Total features after engineering: {X.shape[1]}\n")
    return X, y


def train_all(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = RobustScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    # SMOTETomek — best balancing
    if SMOTE_OK:
        try:
            sm = SMOTETomek(random_state=42)
            X_tr, y_tr = sm.fit_resample(X_tr, y_train)
            print(f"[INFO] SMOTETomek — 0:{sum(y_tr==0)}  1:{sum(y_tr==1)}\n")
        except Exception:
            sm = SMOTE(random_state=42, k_neighbors=3)
            X_tr, y_tr = sm.fit_resample(X_tr, y_train)
    else:
        y_tr = y_train

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=500, class_weight="balanced",
            max_features="sqrt", random_state=42, n_jobs=-1),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=500, class_weight="balanced",
            random_state=42, n_jobs=-1),

        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300, learning_rate=0.05,
            max_depth=5, subsample=0.8, random_state=42),
    }

    if XGB_OK:
        models["XGBoost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05,
            max_depth=6, subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42, verbosity=0)

    if LGB_OK:
        models["LightGBM"] = LGBMClassifier(
            n_estimators=300, learning_rate=0.05,
            max_depth=6, class_weight="balanced",
            random_state=42, verbose=-1)

    # Stacking — most powerful
    base = [
        ("rf",  RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)),
        ("et",  ExtraTreesClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)),
        ("gb",  GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, random_state=42)),
        ("svm", SVC(kernel="rbf", C=10, class_weight="balanced", probability=True, random_state=42)),
    ]
    if XGB_OK:
        base.append(("xgb", XGBClassifier(n_estimators=150, learning_rate=0.05,
                     use_label_encoder=False, eval_metric="logloss",
                     random_state=42, verbosity=0)))

    models["⭐ Stacking Ensemble"] = StackingClassifier(
        estimators=base,
        final_estimator=LogisticRegression(C=1.0, max_iter=1000),
        cv=5, passthrough=False, n_jobs=-1
    )

    results = {}
    best_acc, best_name, best_model = 0, "", None

    print("=" * 72)
    print(f"{'Model':<24} {'Test Acc':>9} {'F1':>8} {'AUC':>8} {'CV Acc':>9} {'Prec':>8}")
    print("=" * 72)

    for name, model in models.items():
        try:
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)
            y_prob = model.predict_proba(X_te)[:, 1]

            acc  = accuracy_score(y_test, y_pred)
            f1   = f1_score(y_test, y_pred, zero_division=0)
            prec = precision_score(y_test, y_pred, zero_division=0)
            auc  = roc_auc_score(y_test, y_prob)
            cvs  = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy").mean()

            results[name] = dict(model=model, acc=acc, f1=f1,
                                  prec=prec, auc=auc, cv=cvs, y_pred=y_pred)

            print(f"{name:<24} {acc*100:>8.2f}% {f1*100:>7.2f}% "
                  f"{auc*100:>7.2f}% {cvs*100:>8.2f}% {prec*100:>7.2f}%")

            joblib.dump({"model": model, "scaler": scaler,
                         "feature_cols": list(X.columns)},
                        os.path.join(MODEL_DIR,
                        f"{name.lower().replace(' ','_').replace('⭐_','')}.pkl"))

            if acc > best_acc:
                best_acc, best_name, best_model = acc, name, model

        except Exception as e:
            print(f"{name:<24} ❌ {e}")

    print("=" * 72)
    print(f"\n⭐ Best Model : {best_name}")
    print(f"   Test Acc   : {best_acc*100:.2f}%")
    print(f"   F1 Score   : {results[best_name]['f1']*100:.2f}%")
    print(f"   AUC        : {results[best_name]['auc']*100:.2f}%\n")

    print("Classification Report:")
    print(classification_report(y_test, results[best_name]["y_pred"],
          target_names=["Original", "Plagiarized"]))

    joblib.dump({"model": best_model, "scaler": scaler,
                 "feature_cols": list(X.columns)},
                os.path.join(MODEL_DIR, "best_model.pkl"))
    print("[INFO] Saved: models/best_model.pkl")

    _plot_confusion(y_test, results[best_name]["y_pred"], best_name)
    _plot_comparison(results)
    _plot_importance(best_model, list(X.columns), best_name)
    return results, best_name


def _plot_confusion(y_test, y_pred, name):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6,5))
    fig.patch.set_facecolor("#1e1e2e"); ax.set_facecolor("#2a2a3d")
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Original","Plagiarized"],
                yticklabels=["Original","Plagiarized"], ax=ax)
    ax.set_title(f"Confusion Matrix — {name}", color="white")
    ax.set_ylabel("Actual", color="#8888aa")
    ax.set_xlabel("Predicted", color="#8888aa")
    ax.tick_params(colors="white")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=130)
    plt.close()
    print("[INFO] Saved: outputs/confusion_matrix.png")


def _plot_comparison(results):
    names = list(results.keys())
    accs  = [results[n]["acc"]*100 for n in names]
    f1s   = [results[n]["f1"]*100  for n in names]
    aucs  = [results[n]["auc"]*100 for n in names]
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(13,5))
    fig.patch.set_facecolor("#1e1e2e"); ax.set_facecolor("#2a2a3d")
    b1 = ax.bar(x-0.25, accs, 0.25, label="Accuracy", color="#7c6af7")
    b2 = ax.bar(x,      f1s,  0.25, label="F1",        color="#1d9e75")
    b3 = ax.bar(x+0.25, aucs, 0.25, label="AUC",       color="#ef9f27")
    ax.set_xticks(x); ax.set_xticklabels(names, color="white", fontsize=8, rotation=20)
    ax.set_ylim(0,120); ax.set_ylabel("Score (%)", color="#8888aa")
    ax.set_title("Model Comparison", color="white")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#2a2a3d", labelcolor="white")
    ax.spines[:].set_visible(False)
    for bar in list(b1)+list(b2)+list(b3):
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.5,
                f"{h:.0f}", ha="center", color="white", fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=130)
    plt.close()
    print("[INFO] Saved: outputs/model_comparison.png")


def _plot_importance(model, feature_names, name):
    if not hasattr(model, "feature_importances_"):
        return
    imp  = model.feature_importances_
    idxs = np.argsort(imp)[-15:]
    fig, ax = plt.subplots(figsize=(8,6))
    fig.patch.set_facecolor("#1e1e2e"); ax.set_facecolor("#2a2a3d")
    colors = ["#7c6af7" if i==idxs[-1] else "#3a3a55" for i in idxs]
    ax.barh([feature_names[i] for i in idxs], [imp[i]*100 for i in idxs], color=colors)
    ax.set_xlabel("Importance (%)", color="#8888aa")
    ax.set_title(f"Top 15 Features — {name}", color="white")
    ax.tick_params(colors="white"); ax.spines[:].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=130)
    plt.close()
    print("[INFO] Saved: outputs/feature_importance.png")


if __name__ == "__main__":
    print("\n" + "="*72)
    print("  PLAGIARISM DETECTOR — MAXIMUM ACCURACY")
    print("="*72 + "\n")

    X, y = load_and_engineer(CSV_PATH)
    results, best_name = train_all(X, y)

    print(f"\n✅ Done! Best: {best_name} — {results[best_name]['acc']*100:.2f}%")
    print("   Ab 'python 06_gui_app.py' chalao!\n")