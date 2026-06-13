# 🔍 Plagiarism Detector — NLP Project
## Student Code Similarity & Plagiarism Detection

**Dataset:** [Kaggle - Student Code Similarity & Plagiarism Labels](https://www.kaggle.com/datasets/ehsankhani/student-code-similarity-and-plagiarism-labels)

---

## 📁 Project Structure
```
plagiarism_project/
├── data/                          ← Put dataset CSV here
│   └── student_code_plagiarism.csv
├── models/                        ← Trained models saved here (auto-created)
├── outputs/                       ← Plots & reports (auto-created)
├── requirements.txt
├── 01_setup_and_download.py       ← FIRST: Install & download dataset
├── 02_explore_data.py             ← EDA & visualization
├── 03_feature_engineering.py      ← Extract NLP features
├── 04_train_models.py             ← Train 6 ML models + accuracy
├── 05_predict.py                  ← Predict on new code pairs
└── 06_gui_app.py                  ← Tkinter GUI application
```

---

## 🚀 Step-by-Step Instructions (VS Code)

### 1. Open project in VS Code
```
File → Open Folder → select this folder
```

### 2. Open Terminal in VS Code
```
Ctrl + ` (backtick)
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download Dataset from Kaggle
**Option A (Kaggle API):**
- Go to https://www.kaggle.com/settings → API → Create New Token
- Place `kaggle.json` in `C:\Users\YourName\.kaggle\` (Windows)
- Run:
```bash
kaggle datasets download -d ehsankhani/student-code-similarity-and-plagiarism-labels
```
- Extract the ZIP → put CSV inside `data/` folder

**Option B (Manual):**
- Go to https://www.kaggle.com/datasets/ehsankhani/student-code-similarity-and-plagiarism-labels
- Click Download → extract → put CSV in `data/` folder

### 5. Run files in order
```bash
python 01_setup_and_download.py    # Setup check
python 02_explore_data.py          # EDA + plots
python 03_feature_engineering.py   # Feature extraction (may take 1-2 min)
python 04_train_models.py          # Train all models + accuracy
python 05_predict.py               # Test predictions
python 06_gui_app.py               # Launch GUI
```

---

## 🧠 NLP Features Used
| Feature | Description |
|---------|-------------|
| TF-IDF Cosine | Character n-gram TF-IDF similarity |
| Jaccard | Word set overlap |
| Bigram/Trigram | N-gram token overlap |
| SequenceMatcher | LCS-based similarity |
| Fingerprinting | Winnowing/Rabin-Karp hashing |
| Keyword Overlap | Python keyword similarity |
| Variable Names | Shared identifier ratio |
| Import Overlap | Shared library imports |
| Length Ratio | Code length comparison |

## 🤖 ML Models Trained
- Logistic Regression
- Random Forest (★ usually best)
- Gradient Boosting
- SVM (RBF kernel)
- K-Nearest Neighbors
- XGBoost

## 📊 Output Files
- `outputs/01_eda_plots.png` — EDA visualization
- `outputs/02_model_evaluation.png` — Model comparison plots
- `outputs/model_results_summary.csv` — Accuracy table
- `models/best_model.pkl` — Best trained model
- `models/scaler.pkl` — Feature scaler
