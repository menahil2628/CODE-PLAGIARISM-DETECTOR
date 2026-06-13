"""
=============================================================
  STEP 6: TKINTER GUI APPLICATION
  Run: python 06_gui_app.py
  (Run 04_train_models.py first for ML predictions)
=============================================================
"""

import tkinter as tk
from tkinter import ttk, scrolledtext, filedialog, messagebox
import threading, os, sys, re, hashlib, math
from difflib import SequenceMatcher

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Try importing trained model ───────────────────────────────
try:
    import joblib, numpy as np, pandas as pd
    MODEL  = joblib.load("models/best_model.pkl")  if os.path.exists("models/best_model.pkl")  else None
    SCALER = joblib.load("models/scaler.pkl")       if os.path.exists("models/scaler.pkl")       else None
    ML_READY = MODEL is not None and SCALER is not None
except Exception:
    ML_READY = False

from predict import predict_plagiarism, preprocess_code, compute_features
# ── Theme ─────────────────────────────────────────────────────
BG      = "#0f1117"; CARD   = "#1a1d27"; INPUT  = "#12151f"
ACCENT  = "#6c63ff"; TEXT   = "#e2e8f0"; SUB    = "#94a3b8"
GREEN   = "#22c55e"; YELLOW = "#f59e0b"; ORANGE = "#f97316"; RED = "#ef4444"
BORDER  = "#2d3142"
F_HEAD  = ("Segoe UI", 13, "bold"); F_BODY = ("Segoe UI", 10)
F_MONO  = ("Consolas", 10);         F_BIG  = ("Segoe UI", 34, "bold")
F_TITLE = ("Segoe UI", 20, "bold")

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Plagiarism Detector — NLP Project")
        self.geometry("1280x820"); self.minsize(1000, 650)
        self.configure(bg=BG)
        self.last_result = None
        self._build()

    def _build(self):
        # Header
        hdr = tk.Frame(self, bg=CARD, pady=12)
        hdr.pack(fill="x")
        tk.Label(hdr, text="🔍  PLAGIARISM DETECTOR", font=F_TITLE, bg=CARD, fg=ACCENT).pack(side="left", padx=20)
        status_txt = "✅ ML Model Loaded" if ML_READY else "⚠ Rule-based Mode (run 04_train_models.py first)"
        tk.Label(hdr, text=status_txt, font=F_BODY, bg=CARD,
                 fg=GREEN if ML_READY else YELLOW).pack(side="right", padx=20)
        tk.Label(hdr, text="Student Code Similarity & Plagiarism Detection | NLP Project",
                 font=F_BODY, bg=CARD, fg=SUB).pack(side="left")

        # Body
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=8)

        # Left: code inputs
        left = tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", expand=True)
        self._code_panel(left, "📄  Student Code A", "code_a")
        self._code_panel(left, "📄  Student Code B", "code_b")

        # Right: results
        right = tk.Frame(body, bg=BG, width=400)
        right.pack(side="right", fill="y", padx=(14, 0))
        right.pack_propagate(False)
        self._results_panel(right)

        # Bottom bar
        bar = tk.Frame(self, bg=CARD, pady=8)
        bar.pack(fill="x")
        self._btn(bar, "⚡  ANALYZE", self._analyze, bg=ACCENT, padx=30).pack(side="left", padx=16)
        self._btn(bar, "🗑  Clear",   self._clear,   bg=INPUT, fg=SUB).pack(side="left", padx=4)
        self._btn(bar, "💾  Save Report", self._save, bg=INPUT, fg=SUB).pack(side="left", padx=4)
        self._btn(bar, "📂  Load CSV Pair", self._load_csv, bg=INPUT, fg=SUB).pack(side="left", padx=4)
        self.status = tk.StringVar(value="Ready — paste two code snippets and click Analyze")
        tk.Label(bar, textvariable=self.status, bg=CARD, fg=SUB, font=F_BODY).pack(side="right", padx=16)

    def _code_panel(self, parent, title, attr):
        fr = tk.LabelFrame(parent, text=f"  {title}  ", font=F_HEAD,
                           bg=BG, fg=ACCENT, bd=1, relief="solid", pady=4, padx=6)
        fr.pack(fill="both", expand=True, pady=(0, 8))
        tb = tk.Frame(fr, bg=BG); tb.pack(fill="x", pady=(0,4))
        def load_file():
            p = filedialog.askopenfilename(filetypes=[("Python","*.py"),("Text","*.txt"),("All","*.*")])
            if p:
                with open(p, encoding='utf-8', errors='ignore') as f:
                    w = getattr(self, attr); w.delete("1.0","end"); w.insert("1.0", f.read())
        self._btn(tb, "📂 Load File", load_file, bg=INPUT, fg=SUB, font=F_BODY).pack(side="left")
        self._btn(tb, "✕ Clear", lambda: getattr(self, attr).delete("1.0","end"),
                  bg=INPUT, fg=SUB, font=F_BODY).pack(side="left", padx=4)
        w = scrolledtext.ScrolledText(fr, wrap="word", font=F_MONO, bg=INPUT, fg=TEXT,
                                       insertbackground=ACCENT, relief="flat", bd=0,
                                       height=9, padx=8, pady=8, selectbackground=ACCENT)
        w.pack(fill="both", expand=True)
        setattr(self, attr, w)

    def _results_panel(self, parent):
        tk.Label(parent, text="ANALYSIS RESULTS", font=F_HEAD, bg=BG, fg=ACCENT).pack(anchor="w", pady=(2,8))

        # Score ring
        sf = tk.Frame(parent, bg=CARD); sf.pack(fill="x", pady=(0,10))
        self.canvas = tk.Canvas(sf, width=120, height=120, bg=CARD, highlightthickness=0)
        self.canvas.pack(side="left", padx=12, pady=10)
        self._ring(0, "none")

        vf = tk.Frame(sf, bg=CARD); vf.pack(side="left", fill="both", expand=True, pady=10)
        self.verdict_v = tk.StringVar(value="—")
        self.verdict_l = tk.Label(vf, textvariable=self.verdict_v, font=("Segoe UI",11,"bold"),
                                   bg=CARD, fg=TEXT, wraplength=220, justify="left")
        self.verdict_l.pack(anchor="w")
        self.score_v = tk.StringVar(value="0%")
        tk.Label(vf, textvariable=self.score_v, font=F_BIG, bg=CARD, fg=ACCENT).pack(anchor="w")
        tk.Label(vf, text="Confidence Score", font=F_BODY, bg=CARD, fg=SUB).pack(anchor="w")
        self.mode_v = tk.StringVar(value="")
        tk.Label(vf, textvariable=self.mode_v, font=F_BODY, bg=CARD, fg=SUB).pack(anchor="w")

        # Metric bars
        mf = tk.LabelFrame(parent, text="  Feature Scores  ", font=F_HEAD,
                            bg=BG, fg=SUB, bd=1, relief="solid", pady=6, padx=8)
        mf.pack(fill="x", pady=(0,8))
        self.bars = {}
        METRICS = ["tfidf_cosine","jaccard","sequence_matcher","bigram_overlap",
                   "trigram_overlap","fingerprint_sim","keyword_overlap",
                   "shared_var_names","import_overlap"]
        LABELS  = ["TF-IDF Cosine","Jaccard","Seq.Matcher","Bigram","Trigram",
                   "Fingerprint","Keywords","Var Names","Imports"]
        for m, lbl in zip(METRICS, LABELS):
            row = tk.Frame(mf, bg=BG); row.pack(fill="x", pady=2)
            tk.Label(row, text=lbl, font=F_BODY, bg=BG, fg=SUB, width=14, anchor="w").pack(side="left")
            bg_bar = tk.Frame(row, bg=BORDER, height=10, width=140); bg_bar.pack(side="left", padx=4)
            fill = tk.Frame(bg_bar, bg=ACCENT, height=10, width=0); fill.place(x=0,y=0,height=10)
            pct = tk.Label(row, text="0%", font=F_BODY, bg=BG, fg=TEXT, width=6); pct.pack(side="left")
            self.bars[m] = (fill, pct, 140)

        # Matching lines
        lf = tk.LabelFrame(parent, text="  Matching Code Lines  ", font=F_HEAD,
                            bg=BG, fg=SUB, bd=1, relief="solid", pady=6, padx=6)
        lf.pack(fill="both", expand=True)
        self.match_box = scrolledtext.ScrolledText(
            lf, wrap="word", font=("Segoe UI",9), bg=INPUT, fg=TEXT,
            relief="flat", bd=0, height=8, padx=6, pady=6, state="disabled"
        )
        self.match_box.pack(fill="both", expand=True)

    def _btn(self, p, text, cmd, bg=ACCENT, fg="white", padx=12, font=None):
        f = font or F_BODY
        b = tk.Button(p, text=text, command=cmd, bg=bg, fg=fg, font=f,
                      bd=0, relief="flat", cursor="hand2", padx=padx, pady=7,
                      activebackground=ACCENT, activeforeground="white")
        b.bind("<Enter>", lambda e: b.configure(bg=ACCENT if bg==ACCENT else "#23263a"))
        b.bind("<Leave>", lambda e: b.configure(bg=bg))
        return b

    def _ring(self, score, level):
        c = self.canvas; c.delete("all")
        cm = {"none":GREEN,"low":ORANGE,"moderate":YELLOW,"high":RED}
        col = cm.get(level, ACCENT)
        c.create_arc(10,10,110,110,start=90,extent=360,style="arc",width=12,outline=BORDER)
        if score > 0:
            c.create_arc(10,10,110,110,start=90,extent=-int(score/100*360),style="arc",width=12,outline=col)
        c.create_text(60,60,text=f"{score:.0f}%",font=("Segoe UI",18,"bold"),fill=TEXT)

    def _analyze(self):
        t1 = self.code_a.get("1.0","end").strip()
        t2 = self.code_b.get("1.0","end").strip()
        if not t1 or not t2:
            messagebox.showwarning("Input Missing","Paste code in both panels first."); return
        self.status.set("⏳ Analyzing...")
        threading.Thread(target=self._run, args=(t1,t2), daemon=True).start()

    def _run(self, t1, t2):
        try:
            result = predict_plagiarism(t1, t2)
            self.last_result = result
            self.after(0, self._update, result)
        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Error", str(e)))

    def _update(self, r):
        conf  = r['confidence']
        level = "high" if conf >= 75 else "moderate" if conf >= 50 else "low" if conf >= 25 else "none"
        # Update ring
        self._ring(conf, level)
        self.score_v.set(f"{conf:.1f}%")
        self.verdict_v.set(r['verdict'])
        cm = {"high":RED,"moderate":YELLOW,"low":ORANGE,"none":GREEN}
        self.verdict_l.configure(fg=cm.get(level, TEXT))
        self.mode_v.set("🤖 ML Model" if ML_READY else "📐 Rule-based")

        # Metric bars
        for m, (fill, pct, maxw) in self.bars.items():
            val = r['features'].get(m, 0) * 100
            w = int(val / 100 * maxw)
            fill.place(x=0,y=0,height=10,width=max(w,0))
            bc = GREEN if val < 30 else YELLOW if val < 60 else RED
            fill.configure(bg=bc)
            pct.configure(text=f"{val:.0f}%")

        # Matching lines
        self.match_box.configure(state="normal")
        self.match_box.delete("1.0","end")
        self.match_box.insert("end", f"Confidence: {conf:.1f}%  |  Label: {r['label']}\n\n")
        self.match_box.insert("end", f"Verdict: {r['verdict']}\n\n")
        top_feats = sorted(r['features'].items(), key=lambda x: x[1], reverse=True)[:6]
        for k,v in top_feats:
            bar = "█"*int(v*20)
            self.match_box.insert("end", f"  {k:<25}: {v:.4f}  {bar}\n")
        self.match_box.configure(state="disabled")
        self.status.set(f"✅ Done  |  {'ML Model' if ML_READY else 'Rule-based'}  |  Confidence: {conf:.1f}%")

    def _clear(self):
        self.code_a.delete("1.0","end"); self.code_b.delete("1.0","end")
        self.score_v.set("0%"); self.verdict_v.set("—")
        self._ring(0,"none")
        for fill,pct,_ in self.bars.values():
            fill.place(width=0); pct.configure(text="0%")
        self.match_box.configure(state="normal"); self.match_box.delete("1.0","end")
        self.match_box.configure(state="disabled")
        self.status.set("Cleared")

    def _save(self):
        if not self.last_result:
            messagebox.showinfo("No Report","Run an analysis first."); return
        p = filedialog.asksaveasfilename(defaultextension=".txt",
                                          filetypes=[("Text","*.txt"),("All","*.*")])
        if p:
            r = self.last_result
            report = [
                "PLAGIARISM DETECTION REPORT", "="*50,
                f"Verdict    : {r['verdict']}",
                f"Confidence : {r['confidence']}%",
                f"Label      : {r['label']} ({'Plagiarism' if r['label']==1 else 'Original'})",
                "", "FEATURE SCORES:", "-"*50,
            ] + [f"  {k:<25}: {v:.4f}" for k,v in r['features'].items()]
            with open(p, "w") as f: f.write("\n".join(report))
            messagebox.showinfo("Saved", f"Report saved: {p}")

    def _load_csv(self):
        p = filedialog.askopenfilename(filetypes=[("CSV","*.csv"),("All","*.*")])
        if not p: return
        try:
            import pandas as pd
            df = pd.read_csv(p)
            # Try to find code columns
            str_cols = [c for c in df.columns if df[c].dtype == object]
            if len(str_cols) >= 2:
                row = df.iloc[0]
                self.code_a.delete("1.0","end"); self.code_a.insert("1.0", str(row[str_cols[0]]))
                self.code_b.delete("1.0","end"); self.code_b.insert("1.0", str(row[str_cols[1]]))
                self.status.set(f"Loaded first row from: {os.path.basename(p)}")
            else:
                messagebox.showwarning("CSV Error","Could not detect code columns.")
        except Exception as e:
            messagebox.showerror("Error", str(e))

if __name__ == "__main__":
    App().mainloop()
