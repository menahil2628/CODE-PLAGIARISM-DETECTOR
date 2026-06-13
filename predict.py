"""
STEP 5: PREDICT ON NEW CODE PAIRS — Fixed Version
"""
import numpy as np, pandas as pd, re, os, hashlib, joblib
from difflib import SequenceMatcher

PYTHON_KWS = {'def','return','if','else','elif','for','while','import','from',
               'class','try','except','with','as','in','not','and','or',
               'True','False','None','lambda','yield','pass','break','continue','print'}

def preprocess_code(code):
    if not isinstance(code, str): return ""
    code = re.sub(r'#.*','',code)
    code = re.sub(r'""".*?"""','',code,flags=re.DOTALL)
    code = re.sub(r"'''.*?'''","",code,flags=re.DOTALL)
    return re.sub(r'\s+',' ',code).strip().lower()

def tokenize_code(code):
    return re.findall(r'[a-zA-Z_]\w*|\d+|[+\-*/=<>!&|^~%]+|[()[\]{},.:;]',code)

def get_ngrams(toks,n):
    return [tuple(toks[i:i+n]) for i in range(len(toks)-n+1)]

def compute_features(c1, c2):
    def jac(a,b):
        s1,s2=set(a.split()),set(b.split())
        return len(s1&s2)/len(s1|s2) if s1|s2 else 0.0
    def seq(a,b): return SequenceMatcher(None,a,b).ratio()
    def ng(a,b,n):
        ng1=set(get_ngrams(tokenize_code(a),n))
        ng2=set(get_ngrams(tokenize_code(b),n))
        return len(ng1&ng2)/len(ng1|ng2) if ng1|ng2 else 0.0
    def fp(a,b,k=5):
        def kgs(s,k): return [s[i:i+k] for i in range(len(s)-k+1)]
        def h(x): return int(hashlib.md5(x.encode()).hexdigest(),16)%(10**9)
        s1=set(h(g) for g in kgs(a.replace(' ',''),k))
        s2=set(h(g) for g in kgs(b.replace(' ',''),k))
        return len(s1&s2)/len(s1|s2) if s1|s2 else 0.0
    def kw(a,b):
        k1=set(w for w in a.split() if w in PYTHON_KWS)
        k2=set(w for w in b.split() if w in PYTHON_KWS)
        return len(k1&k2)/len(k1|k2) if k1|k2 else 0.0
    def var(a,b):
        id1=set(re.findall(r'\b[a-zA-Z_]\w*\b',a))-PYTHON_KWS
        id2=set(re.findall(r'\b[a-zA-Z_]\w*\b',b))-PYTHON_KWS
        return len(id1&id2)/len(id1|id2) if id1|id2 else 0.0
    def imp(a,b):
        def gi(c): return set(re.findall(r'(?:import|from)\s+(\w+)',c))
        i1,i2=gi(a),gi(b)
        return len(i1&i2)/len(i1|i2) if i1|i2 else 0.0
    def lr(a,b):
        l1,l2=len(a),len(b)
        return min(l1,l2)/max(l1,l2) if max(l1,l2) else 0.0
    def utr(c):
        t=tokenize_code(c)
        return len(set(t))/len(t) if t else 0.0

    return {
        'tfidf_cosine':       seq(c1,c2),
        'jaccard':            jac(c1,c2),
        'sequence_matcher':   seq(c1,c2),
        'bigram_overlap':     ng(c1,c2,2),
        'trigram_overlap':    ng(c1,c2,3),
        'fingerprint_sim':    fp(c1,c2),
        'keyword_overlap':    kw(c1,c2),
        'var_name_overlap':   var(c1,c2),
        'import_overlap':     imp(c1,c2),
        'len_ratio':          lr(c1,c2),
        'unique_tok_ratio_1': utr(c1),
        'unique_tok_ratio_2': utr(c2),
        'func_count_1':       len(re.findall(r'\bdef\s+\w+',c1)),
        'func_count_2':       len(re.findall(r'\bdef\s+\w+',c2)),
        'loop_count_diff':    abs(len(re.findall(r'\bfor\b|\bwhile\b',c1))-
                                   len(re.findall(r'\bfor\b|\bwhile\b',c2))),
        'token_count_1':      len(tokenize_code(c1)),
        'token_count_2':      len(tokenize_code(c2)),
    }

def predict_plagiarism(code1_text, code2_text):
    c1 = preprocess_code(code1_text)
    c2 = preprocess_code(code2_text)
    raw_feats = compute_features(c1, c2)

    ML_READY = all(os.path.exists(f"models/{f}")
                   for f in ['best_model.pkl','scaler.pkl','feature_names.pkl'])

    if ML_READY:
        try:
            model      = joblib.load("models/best_model.pkl")
            scaler     = joblib.load("models/scaler.pkl")
            feat_names = joblib.load("models/feature_names.pkl")
            threshold  = joblib.load("models/best_threshold.pkl") if \
                         os.path.exists("models/best_threshold.pkl") else 0.5

            # ── KEY FIX: always pass pure numpy array, never DataFrame ──
            feat_vec = np.array(
                [raw_feats.get(f, 0.0) for f in feat_names],
                dtype=np.float64
            ).reshape(1, -1)

            # RobustScaler / StandardScaler both accept numpy array fine
            X_scaled = scaler.transform(feat_vec)

            prob  = float(model.predict_proba(X_scaled)[0][1]) \
                    if hasattr(model, 'predict_proba') else 0.5
            label = int(prob >= threshold)
            mode  = "ML Model"

        except Exception as e:
            # Fallback to rule-based if anything goes wrong
            print(f"[WARN] ML predict failed ({e}), using rule-based")
            avg   = sum(raw_feats.values()) / len(raw_feats)
            prob  = avg
            label = int(avg >= 0.45)
            mode  = "Rule-based (ML error)"
    else:
        avg   = sum(raw_feats.values()) / len(raw_feats)
        prob  = avg
        label = int(avg >= 0.45)
        mode  = "Rule-based"

    # Verdict
    if   prob >= 0.75: verdict, level = "HIGH PLAGIARISM",     "high"
    elif prob >= 0.50: verdict, level = "MODERATE PLAGIARISM", "moderate"
    elif prob >= 0.25: verdict, level = "LOW PLAGIARISM",      "low"
    else:              verdict, level = "ORIGINAL",            "none"

    return {
        'label':      label,
        'verdict':    verdict,
        'level':      level,
        'confidence': round(prob * 100, 2),
        'mode':       mode,
        'features':   {k: round(v, 4) for k, v in raw_feats.items()},
    }

# ── CLI demo ────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*55)
    print("  PREDICTION DEMO")
    print("="*55)
    tests = [
        ("HIGH similarity",
         "def calc(nums):\n    t=0\n    for n in nums: t+=n\n    return t",
         "def calculate(numbers):\n    total=0\n    for num in numbers: total+=num\n    return total"),
        ("LOW similarity",
         "def binary_search(arr,t):\n    l,r=0,len(arr)-1\n    while l<=r:\n        m=(l+r)//2\n        if arr[m]==t: return m\n        elif arr[m]<t: l=m+1\n        else: r=m-1\n    return -1",
         "import random\nfor i in range(10): print(random.randint(0,100))"),
        ("EXACT copy",
         "x=[1,2,3]\nprint(sum(x))",
         "x=[1,2,3]\nprint(sum(x))"),
    ]
    for title, c1, c2 in tests:
        r = predict_plagiarism(c1, c2)
        print(f"\n  {title}")
        print(f"  Verdict    : {r['verdict']}")
        print(f"  Confidence : {r['confidence']}%  |  {r['mode']}")