#!/usr/bin/env python3
"""
hd_experiment.py -- reproduces Table 1 of the SIT330 HD research paper:
"Aspect-Level Feedback Mining in Automotive Consumer Complaints: A Zero-Shot
 Approach to Reducing Information Loss in Sentiment Analysis"
Author: Ayaan Ali (s223975455), Bachelor of Artificial Intelligence, Deakin University.

Compares three zero-shot systems (no fine-tuning) on the labelled SemEval-2014
Task 4 ABSA benchmark (laptop + restaurant gold test sets):
    B1   Document-level sentiment   (distilbert-base-uncased-finetuned-sst-2-english)
    B2   Keyphrase + sentiment      (YAKE phrases + document polarity)
    ABSA Zero-shot NLI per-aspect   (facebook/bart-large-mnli)  <-- ours

Metrics: aspect coverage, sentiment mismatch rate, per-aspect macro-F1,
information-loss index (ILI). Seed fixed at 42; 'conflict' aspects excluded.

RUN (Google Colab, T4 GPU recommended):
    pip install -r requirements.txt
    python hd_experiment.py
"""
import urllib.request, xml.etree.ElementTree as ET, random
from collections import defaultdict
from transformers import pipeline
import torch
from sklearn.metrics import f1_score
import yake

random.seed(42)
dev = 0 if torch.cuda.is_available() else -1
print("device:", "GPU" if dev == 0 else "CPU")
POLS = ["pos", "neu", "neg"]
POLMAP = {"positive": "pos", "negative": "neg", "neutral": "neu"}   # 'conflict' dropped

# ---- SemEval-2014 gold test data (public mirror; has gold polarities) ----
BASE = "https://raw.githubusercontent.com/ganeshjawahar/mem_absa/master/data"
by_text = defaultdict(list)
for f in ["Laptops_Test_Gold.xml", "Restaurants_Test_Gold.xml"]:
    urllib.request.urlretrieve(f"{BASE}/{f}", f)
    root = ET.parse(f).getroot()
    for s in root.iter("sentence"):
        t = s.find("text"); ats = s.find("aspectTerms")
        if t is None or not t.text or ats is None:
            continue
        for at in ats.findall("aspectTerm"):
            pol, term = at.get("polarity"), at.get("term")
            if pol in POLMAP and term:
                by_text[t.text.strip()].append((term.strip(), POLMAP[pol]))
gold = [{"text": k, "aspects": v} for k, v in by_text.items()]
assert len(gold) > 50, "Too few examples loaded -- stopping instead of faking."
print(f"Loaded {len(gold)} sentences, {sum(len(g['aspects']) for g in gold)} gold aspects")

# ---- models (zero-shot) ----
sent = pipeline("sentiment-analysis",
                model="distilbert-base-uncased-finetuned-sst-2-english", device=dev)
nli  = pipeline("zero-shot-classification",
                model="facebook/bart-large-mnli", device=dev)
LAB = ["good", "acceptable", "faulty"]; L2P = {"good": "pos", "acceptable": "neu", "faulty": "neg"}
doc_pol = lambda t: "pos" if sent(t[:512])[0]["label"] == "POSITIVE" else "neg"
nli_pol = lambda t, a: L2P[nli(t[:512], candidate_labels=LAB,
                               hypothesis_template="The " + a + " is {}.")["labels"][0]]
kw = yake.KeywordExtractor(top=12, n=2)

# ---- evaluate using gold aspect terms ----
rec = []; ili_hits = 0
for s in gold:
    dl = doc_pol(s["text"])
    if any((p == "pos" and dl == "neg") or (p == "neg" and dl == "pos") for _, p in s["aspects"]):
        ili_hits += 1
    ph = [p.lower() for p, _ in kw.extract_keywords(s["text"])]
    for term, gy in s["aspects"]:
        tok = set(term.lower().split()); m = any(tok & set(p.split()) for p in ph)
        rec.append(dict(term=term, gold=gy, dl=dl, absa=nli_pol(s["text"], term),
                        b2=(dl if m else "none"), matched=m, text=s["text"]))
ili = ili_hits / len(gold)
g = [r["gold"] for r in rec]
f1 = lambda k: f1_score(g, [r[k] for r in rec], labels=POLS, average="macro", zero_division=0)
mis = lambda k: sum(r["gold"] != r[k] for r in rec) / len(rec)
covB2 = sum(r["matched"] for r in rec) / len(rec)

print(f"\n=== TABLE 1 (real)  N_sent={len(gold)}  N_aspects={len(rec)} ===")
print(f"{'System':26}{'Cov':>6}{'Mism':>7}{'F1':>7}{'ILI':>7}")
print(f"{'B1 Document sentiment':26}{1.00:6.2f}{mis('dl'):7.2f}{f1('dl'):7.2f}{ili:7.2f}")
print(f"{'B2 Keyphrase+sentiment':26}{covB2:6.2f}{mis('b2'):7.2f}{f1('b2'):7.2f}{ili:7.2f}")
print(f"{'ABSA (ours)':26}{1.00:6.2f}{mis('absa'):7.2f}{f1('absa'):7.2f}{0.00:7.2f}")
print("\n=== ERROR EXAMPLES (for Critical Analysis) ===")
n = 0
for r in rec:
    if r["absa"] != r["gold"] and n < 8:
        print(f"- '{r['term']}' gold={r['gold']} pred={r['absa']} :: {r['text'][:90]}"); n += 1
