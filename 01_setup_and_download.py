"""
=============================================================
  STEP 1: SETUP & DATASET DOWNLOAD
  Run this first in VS Code terminal:
      pip install -r requirements.txt
      python 01_setup_and_download.py
=============================================================
"""

import os, sys, subprocess

# ── Install required packages ────────────────────────────────
PACKAGES = [
    "kaggle", "pandas", "numpy", "scikit-learn",
    "matplotlib", "seaborn", "xgboost", "nltk",
    "imbalanced-learn", "joblib"
]

print("=" * 60)
print("  PLAGIARISM DETECTOR - NLP PROJECT SETUP")
print("=" * 60)
print("\n[1/3] Installing required packages...\n")

for pkg in PACKAGES:
    subprocess.run([sys.executable, "-m", "pip", "install", pkg, "-q"], check=False)
    print(f"  ✓ {pkg}")

# ── Download NLTK data ───────────────────────────────────────
import nltk
print("\n[2/3] Downloading NLTK resources...")
for resource in ['stopwords', 'punkt', 'wordnet']:
    nltk.download(resource, quiet=True)
    print(f"  ✓ nltk/{resource}")

# ── Dataset instructions ─────────────────────────────────────
print("\n[3/3] DATASET DOWNLOAD INSTRUCTIONS")
print("-" * 60)
print("""
  OPTION A — Kaggle API (Recommended):
  ─────────────────────────────────────
  1. Go to: https://www.kaggle.com/settings/account
  2. Scroll to 'API' section → click 'Create New Token'
  3. This downloads 'kaggle.json' file
  4. Place kaggle.json in:
       Windows:  C:\\Users\\YourName\\.kaggle\\kaggle.json
       Mac/Linux: ~/.kaggle/kaggle.json
  5. Then run:
       kaggle datasets download -d ehsankhani/student-code-similarity-and-plagiarism-labels
       (A zip file will download — extract it here in this folder)

  OPTION B — Manual Download:
  ─────────────────────────────
  1. Visit: https://www.kaggle.com/datasets/ehsankhani/student-code-similarity-and-plagiarism-labels
  2. Click the Download button
  3. Extract the ZIP file into this project folder
  4. Your folder should look like:
       plagiarism_project/
       ├── data/
       │   └── student_code_plagiarism.csv   ← CSV goes here
       ├── 01_setup_and_download.py
       ├── 02_explore_data.py
       ├── 03_feature_engineering.py
       ├── 04_train_models.py
       └── 05_gui_app.py
""")

# ── Create folders ───────────────────────────────────────────
os.makedirs("data",    exist_ok=True)
os.makedirs("models",  exist_ok=True)
os.makedirs("outputs", exist_ok=True)
print("  ✓ Folders created: data/, models/, outputs/")
print("\n✅ Setup complete! Next: run 02_explore_data.py after placing dataset.\n")
