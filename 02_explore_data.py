"""
=============================================================
  STEP 2: DATA EXPLORATION & ANALYSIS
  Run: python 02_explore_data.py
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os, glob

# ── Auto-detect CSV file ─────────────────────────────────────
def find_dataset():
    patterns = [
        "data/*.csv", "*.csv",
        "data/**/*.csv",
        "student-code-similarity*/*.csv",
    ]
    for p in patterns:
        files = glob.glob(p, recursive=True)
        if files:
            return files[0]
    return None

print("=" * 60)
print("  STEP 2: DATA EXPLORATION")
print("=" * 60)

csv_path = find_dataset()

if csv_path is None:
    print("\n⚠  Dataset not found! Please:")
    print("   1. Download from Kaggle (see 01_setup_and_download.py)")
    print("   2. Place the CSV in the 'data/' folder")
    print("\n   Running with DEMO data instead...\n")
    # ── Generate demo data matching expected schema ──────────
    from sklearn.datasets import make_classification
    np.random.seed(42)
    n = 500
    demo_data = {
        'code1': [f"def solve_{i}():\n    x = {i}\n    return x" for i in range(n)],
        'code2': [
            f"def solve_{i}():\n    x = {i}\n    return x" if np.random.rand() < 0.4
            else f"def compute_{i}():\n    result = {i*2}\n    return result"
            for i in range(n)
        ],
        'similarity_score': np.clip(np.random.beta(2, 3, n) + np.random.normal(0, 0.1, n), 0, 1),
        'label': np.random.choice([0, 1], n, p=[0.6, 0.4])
    }
    df = pd.DataFrame(demo_data)
    df.to_csv("data/demo_plagiarism_data.csv", index=False)
    csv_path = "data/demo_plagiarism_data.csv"
    print(f"  ✓ Demo dataset created: {csv_path}")
else:
    df = pd.read_csv(csv_path)
    print(f"\n  ✓ Dataset loaded: {csv_path}")

# ── Basic Info ───────────────────────────────────────────────
print(f"\n{'─'*60}")
print(f"  DATASET SHAPE: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"{'─'*60}")
print(f"\n  Columns: {list(df.columns)}\n")
print(df.head(3).to_string())

print(f"\n\n  DATA TYPES:")
print(df.dtypes.to_string())

print(f"\n\n  MISSING VALUES:")
print(df.isnull().sum().to_string())

# ── Label distribution ───────────────────────────────────────
label_col = None
for col in df.columns:
    if 'label' in col.lower() or 'plagiar' in col.lower() or 'class' in col.lower():
        label_col = col
        break
if label_col is None:
    label_col = df.columns[-1]

print(f"\n\n  LABEL DISTRIBUTION (column: '{label_col}'):")
vc = df[label_col].value_counts()
for val, count in vc.items():
    pct = count / len(df) * 100
    bar = "█" * int(pct // 3)
    print(f"  Label {val:>5}: {count:>5} samples ({pct:>5.1f}%)  {bar}")

# ── Similarity score stats ───────────────────────────────────
sim_col = None
for col in df.columns:
    if 'sim' in col.lower() or 'score' in col.lower():
        sim_col = col
        break

if sim_col:
    print(f"\n\n  SIMILARITY SCORE STATS (column: '{sim_col}'):")
    print(df[sim_col].describe().round(4).to_string())

# ── Save EDA plots ───────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Plagiarism Dataset - EDA", fontsize=14, fontweight='bold')
fig.patch.set_facecolor('#0f1117')
for ax in axes:
    ax.set_facecolor('#1a1d27')
    ax.tick_params(colors='white')
    ax.title.set_color('white')
    ax.xaxis.label.set_color('white')
    ax.yaxis.label.set_color('white')

# Plot 1: Label distribution
colors = ['#22c55e', '#ef4444']
vc.plot(kind='bar', ax=axes[0], color=colors, edgecolor='none')
axes[0].set_title("Label Distribution")
axes[0].set_xlabel("Label (0=Original, 1=Plagiarism)")
axes[0].set_ylabel("Count")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)

# Plot 2: Similarity distribution (if exists)
if sim_col:
    df[sim_col].hist(ax=axes[1], bins=30, color='#6c63ff', edgecolor='none')
    axes[1].set_title("Similarity Score Distribution")
    axes[1].set_xlabel("Similarity Score")
    axes[1].set_ylabel("Frequency")
else:
    axes[1].text(0.5, 0.5, "No similarity\ncolumn found",
                 ha='center', va='center', color='white', transform=axes[1].transAxes)

# Plot 3: Similarity by label (if both exist)
if sim_col and label_col:
    for lbl, color in zip(sorted(df[label_col].unique()), ['#22c55e', '#ef4444']):
        subset = df[df[label_col] == lbl][sim_col]
        axes[2].hist(subset, bins=25, alpha=0.6, color=color,
                     label=f"Label {lbl}", edgecolor='none')
    axes[2].set_title("Similarity Score by Label")
    axes[2].set_xlabel("Similarity Score")
    axes[2].legend(facecolor='#1a1d27', labelcolor='white')
else:
    axes[2].text(0.5, 0.5, "Need both\nsim & label cols",
                 ha='center', va='center', color='white', transform=axes[2].transAxes)

plt.tight_layout()
os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/01_eda_plots.png", dpi=120, bbox_inches='tight', facecolor='#0f1117')
print("\n\n  ✓ EDA plots saved: outputs/01_eda_plots.png")

# Save dataset info
df.to_csv("data/cleaned_data.csv", index=False)
print(f"  ✓ Cleaned data saved: data/cleaned_data.csv")
print(f"\n  Next: run 03_feature_engineering.py\n")
