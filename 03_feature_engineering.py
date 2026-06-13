"""
=============================================================
  STEP 3: FEATURE ENGINEERING
  Extracts NLP features from code pairs for ML models.
  Run: python 03_feature_engineering.py
=============================================================
"""

import pandas as pd
import numpy as np
import re, math, hashlib, string, os
from collections import Counter
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("  STEP 3: FEATURE ENGINEERING")
print("=" * 60)

# ── Load data ────────────────────────────────────────────────
df = pd.read_csv("data/cleaned_data.csv")
print(f"\n  Loaded: {df.shape[0]} rows\n  Columns: {list(df.columns)}")

# ── Auto-detect column names ─────────────────────────────────
def find_col(df, keywords):
    for kw in keywords:
        for col in df.columns:
            if kw in col.lower():
                return col
    return None

col1 = find_col(df, ['code1','text1','doc1','submission1','program1','source1'])
col2 = find_col(df, ['code2','text2','doc2','submission2','program2','source2'])
label_col = find_col(df, ['label','plagiar','class','target'])
sim_col   = find_col(df, ['similarity','score','sim'])

if col1 is None or col2 is None:
    # Fallback: use first two string columns
    str_cols = [c for c in df.columns if df[c].dtype == object]
    col1, col2 = str_cols[0], str_cols[1] if len(str_cols) >= 2 else (str_cols[0], str_cols[0])

if label_col is None:
    label_col = df.columns[-1]

print(f"\n  Detected columns:")
print(f"    Code 1  : {col1}")
print(f"    Code 2  : {col2}")
print(f"    Label   : {label_col}")
print(f"    Sim col : {sim_col if sim_col else 'Not found (will compute)'}")

# ── Preprocessing ────────────────────────────────────────────
PYTHON_KWS = {'def','return','if','else','elif','for','while','import','from',
               'class','try','except','with','as','in','not','and','or','True',
               'False','None','lambda','yield','pass','break','continue','print'}

def preprocess_code(code):
    if not isinstance(code, str): return ""
    code = re.sub(r'#.*', '', code)           # remove comments
    code = re.sub(r'""".*?"""', '', code, flags=re.DOTALL)  # docstrings
    code = re.sub(r"'''.*?'''", '', code, flags=re.DOTALL)
    code = re.sub(r'\s+', ' ', code).strip()
    return code.lower()

def tokenize_code(code):
    return re.findall(r'[a-zA-Z_]\w*|\d+|[+\-*/=<>!&|^~%]+|[()[\]{},.:;]', code)

def get_ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]

# ── Feature Functions ─────────────────────────────────────────

def jaccard_similarity(t1, t2):
    s1, s2 = set(t1.split()), set(t2.split())
    if not s1 and not s2: return 1.0
    return len(s1 & s2) / len(s1 | s2) if s1 | s2 else 0.0

def sequence_sim(t1, t2):
    return SequenceMatcher(None, t1, t2).ratio()

def ngram_overlap(t1, t2, n=2):
    tok1, tok2 = tokenize_code(t1), tokenize_code(t2)
    ng1, ng2 = set(get_ngrams(tok1, n)), set(get_ngrams(tok2, n))
    if not ng1 and not ng2: return 1.0
    if not ng1 or not ng2: return 0.0
    return len(ng1 & ng2) / len(ng1 | ng2)

def fingerprint_sim(t1, t2, k=5):
    def kg(s,k): return [s[i:i+k] for i in range(len(s)-k+1)]
    def h(x): return int(hashlib.md5(x.encode()).hexdigest(), 16) % (10**9)
    kg1 = set(h(g) for g in kg(t1.replace(' ',''), k))
    kg2 = set(h(g) for g in kg(t2.replace(' ',''), k))
    if not kg1 or not kg2: return 0.0
    return len(kg1 & kg2) / len(kg1 | kg2)

def keyword_overlap(t1, t2):
    kw1 = set(w for w in t1.split() if w in PYTHON_KWS)
    kw2 = set(w for w in t2.split() if w in PYTHON_KWS)
    if not kw1 and not kw2: return 1.0
    return len(kw1 & kw2) / len(kw1 | kw2) if kw1 | kw2 else 0.0

def len_ratio(t1, t2):
    l1, l2 = len(t1), len(t2)
    if l1 == 0 and l2 == 0: return 1.0
    return min(l1, l2) / max(l1, l2) if max(l1, l2) > 0 else 0.0

def token_len_ratio(t1, t2):
    l1, l2 = len(tokenize_code(t1)), len(tokenize_code(t2))
    return min(l1, l2) / max(l1, l2) if max(l1, l2) > 0 else 0.0

def unique_token_ratio(code):
    toks = tokenize_code(code)
    return len(set(toks)) / len(toks) if toks else 0.0

def shared_variable_names(t1, t2):
    # Extract identifiers (non-keywords)
    id1 = set(re.findall(r'\b[a-zA-Z_]\w*\b', t1)) - PYTHON_KWS
    id2 = set(re.findall(r'\b[a-zA-Z_]\w*\b', t2)) - PYTHON_KWS
    if not id1 and not id2: return 1.0
    return len(id1 & id2) / len(id1 | id2) if id1 | id2 else 0.0

def function_count(code):
    return len(re.findall(r'\bdef\s+\w+', code))

def loop_count(code):
    return len(re.findall(r'\b(for|while)\b', code))

def import_overlap(t1, t2):
    def get_imports(c): return set(re.findall(r'(?:import|from)\s+(\w+)', c))
    i1, i2 = get_imports(t1), get_imports(t2)
    if not i1 and not i2: return 1.0
    return len(i1 & i2) / len(i1 | i2) if i1 | i2 else 0.0

# ── TF-IDF Cosine similarity (batch) ─────────────────────────
print("\n  Computing TF-IDF cosine similarities...")
tfidf = TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=10000)

code1_list = df[col1].fillna("").apply(preprocess_code).tolist()
code2_list = df[col2].fillna("").apply(preprocess_code).tolist()
all_codes  = code1_list + code2_list

tfidf_matrix = tfidf.fit_transform(all_codes)
n = len(df)
tfidf_cosine_list = []
for i in range(n):
    v1 = tfidf_matrix[i]
    v2 = tfidf_matrix[i + n]
    score = sk_cosine(v1, v2)[0][0]
    tfidf_cosine_list.append(round(score, 6))

# ── Build feature matrix ─────────────────────────────────────
print("  Computing all NLP features...")
features = []
for i, (c1, c2) in enumerate(zip(code1_list, code2_list)):
    if i % 100 == 0:
        print(f"    Processing row {i}/{n}...")
    features.append({
        'tfidf_cosine':       tfidf_cosine_list[i],
        'jaccard':            jaccard_similarity(c1, c2),
        'sequence_matcher':   sequence_sim(c1, c2),
        'bigram_overlap':     ngram_overlap(c1, c2, n=2),
        'trigram_overlap':    ngram_overlap(c1, c2, n=3),
        'fingerprint_sim':    fingerprint_sim(c1, c2),
        'keyword_overlap':    keyword_overlap(c1, c2),
        'len_ratio':          len_ratio(c1, c2),
        'token_len_ratio':    token_len_ratio(c1, c2),
        'unique_tok_ratio_1': unique_token_ratio(c1),
        'unique_tok_ratio_2': unique_token_ratio(c2),
        'shared_var_names':   shared_variable_names(c1, c2),
        'func_count_1':       function_count(c1),
        'func_count_2':       function_count(c2),
        'loop_count_1':       loop_count(c1),
        'loop_count_2':       loop_count(c2),
        'import_overlap':     import_overlap(c1, c2),
    })

feat_df = pd.DataFrame(features)

# Add dataset's own similarity score if available
if sim_col:
    feat_df['dataset_similarity'] = df[sim_col].values

# Add label
feat_df['label'] = df[label_col].values

print(f"\n  ✓ Features extracted: {feat_df.shape[1]-1} features × {feat_df.shape[0]} samples")
print(f"\n  Feature columns:")
for col in feat_df.columns[:-1]:
    print(f"    {col:<30}: {feat_df[col].mean():.4f} (mean)")

feat_df.to_csv("data/features.csv", index=False)
print(f"\n  ✓ Features saved: data/features.csv")
print(f"\n  Next: run 04_train_models.py\n")
