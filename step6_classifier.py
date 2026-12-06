# step6_classifier.py
# ------------------------------------------------------------
# Step 4 of the Term Project prompt: logistic-regression classifier
# Propiedad vs Cuerpo, trained on the weak labels of Step 5 (Week 9).
#
# Two warnings because my data are novels:
#   1) the cue words are MASKED from the TF-IDF features, so the model cannot
#      just re-learn the rules;
#   2) cross-validation holds out whole novels (GroupKFold), so the model cannot
#      just recognise which novel a passage comes from.
# I compare two feature sets:
#   - TF-IDF of the masked ±40-word window  -> "honest" lower bound
#   - BETO vector of "tierra" (Step 3)      -> upper bound (it saw the cue words)
# Then it is necessary to apply the better model to the unlabeled occurrences and cross the
# senses with voice, clusters, named entities and novels.
# ------------------------------------------------------------

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             accuracy_score, ConfusionMatrixDisplay)

from tierra_rules import PROP_CUES, CUERPO_CUES   # same cue lists as Step 5

DATA, FIG = Path("data"), Path("figures")
meta = pd.read_csv(DATA / "weak_labels.csv", encoding="utf-8-sig")
meta[[c for c in meta.columns if c.endswith("_cues")]] = meta[[c for c in meta.columns if c.endswith("_cues")]].fillna("")
with open(DATA / "tierra_embeddings.json", "r", encoding="utf-8") as f:
    X_bert = np.array(json.load(f)["embeddings"])
assert len(meta) == len(X_bert)

# ------------------------------------------------------------
# 1. Balanced training set: max 15 per novel and class
# ------------------------------------------------------------
CAP = 15
lab = (meta[meta["weak"].isin(["propiedad", "cuerpo"])]
       .sample(frac=1, random_state=42)
       .groupby(["novela", "weak"]).head(CAP))
print(f"Labeled set after the cap of {CAP} per novel and class:")
print(lab["weak"].value_counts().to_string())
print("Novels contributing:", lab["novela"].nunique())
assert lab["weak"].value_counts().min() >= 25, "Fewer than 25 in a class"

y = (lab["weak"] == "cuerpo").astype(int).values     # 1 = cuerpo, 0 = propiedad
groups = lab["novela"].values
cv = GroupKFold(n_splits=5)

# ------------------------------------------------------------
# 2. Model A: TF-IDF of the window with cue words and "tierra" masked
#    vocabulary = words used in at least 3 novels (no character names)
# ------------------------------------------------------------
ALL_CUES = "|".join(PROP_CUES + CUERPO_CUES) + r"|\btierras?\b"
meta["masked"] = meta["window"].str.replace(r"\b\w*(?:" + ALL_CUES + r")\w*", " ", regex=True, case=False)

word_novels = {}
for t, n in zip(meta["masked"], meta["novela"]):
    for w in set(re.findall(r"\b[^\W\d_]{2,}\b", t.lower())):
        word_novels.setdefault(w, set()).add(n)
VOCAB = sorted(w for w, ns in word_novels.items() if len(ns) >= 3)

tfidf_clf = make_pipeline(
    TfidfVectorizer(vocabulary=VOCAB, token_pattern=r"\b[^\W\d_]{2,}\b", sublinear_tf=True),
    LogisticRegression(max_iter=3000, class_weight="balanced", C=2.0),
)
p_tfidf = cross_val_predict(tfidf_clf, meta.loc[lab.index, "masked"], y, groups=groups,
                            cv=cv, method="predict_proba")[:, 1]

print("\n=== Model A: TF-IDF, cues masked, novels held out ===")
print(f"Accuracy: {accuracy_score(y, p_tfidf >= .5):.3f}    ROC AUC: {roc_auc_score(y, p_tfidf):.3f}")
print(classification_report(y, (p_tfidf >= .5).astype(int), target_names=["propiedad", "cuerpo"], digits=3))

tfidf_clf.fit(meta.loc[lab.index, "masked"], y)
names = np.array(tfidf_clf.named_steps["tfidfvectorizer"].get_feature_names_out())
coef = tfidf_clf.named_steps["logisticregression"].coef_[0]
print("Top features for CUERPO:   ", ", ".join(names[np.argsort(coef)[::-1][:20]]))
print("Top features for PROPIEDAD:", ", ".join(names[np.argsort(coef)[:20]]))

# ------------------------------------------------------------
# 3. Model B: BETO vector of "tierra"
# ------------------------------------------------------------
Xn = normalize(X_bert)
p_bert = cross_val_predict(LogisticRegression(max_iter=3000, class_weight="balanced"),
                           Xn[lab.index], y, groups=groups, cv=cv, method="predict_proba")[:, 1]

print("\n=== Model B: BETO vectors, novels held out (upper bound) ===")
print(f"Accuracy: {accuracy_score(y, p_bert >= .5):.3f}    ROC AUC: {roc_auc_score(y, p_bert):.3f}")
print(classification_report(y, (p_bert >= .5).astype(int), target_names=["propiedad", "cuerpo"], digits=3))

# Control: is the model just learning singular vs plural?
# In Step 4, the cluster of agrarian property was almost all "tierras" (plural).

plural = lab["match"].str.lower().eq("tierras").values
print("Labeled examples by number (rows) and weak label (cols):")
print(pd.crosstab(np.where(plural, "tierras", "tierra"), lab["weak"].values, rownames=["form"], colnames=["weak label"]).to_string())
sing = ~plural
p_sing = cross_val_predict(LogisticRegression(max_iter=3000, class_weight="balanced"),
                           Xn[lab.index][sing], y[sing], groups=groups[sing], cv=cv,
                           method="predict_proba")[:, 1]
print("=== Model B on SINGULAR 'tierra' only (the plural cannot help here) ===")
print(f"n={sing.sum()}   Accuracy: {accuracy_score(y[sing], p_sing >= .5):.3f}    "
      f"ROC AUC: {roc_auc_score(y[sing], p_sing):.3f}")
print(classification_report(y[sing], (p_sing >= .5).astype(int), target_names=["propiedad", "cuerpo"], digits=3))

best_is_bert = roc_auc_score(y, p_bert) > roc_auc_score(y, p_tfidf)
p_best = p_bert if best_is_bert else p_tfidf
cm = confusion_matrix(y, (p_best >= .5).astype(int))
print("Confusion matrix of the better model (rows = weak label, cols = prediction):\n", cm)
fig, ax = plt.subplots(figsize=(4.5, 4))
ConfusionMatrixDisplay(cm, display_labels=["propiedad", "cuerpo"]).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(("BETO vectors" if best_is_bert else "Masked TF-IDF") + ", novels held out")
plt.tight_layout(); plt.savefig(FIG / "fig4_confusion.png", dpi=150); plt.close()

# ------------------------------------------------------------
# 4. Apply to the rest (like in Week 9: threshold 0.7)
#    Rules decide first (labeled rows, origen, mundo, modismo); the model decides the rest.
# ------------------------------------------------------------
if best_is_bert:
    model = LogisticRegression(max_iter=3000, class_weight="balanced").fit(Xn[lab.index], y)
    meta["p_cuerpo"] = model.predict_proba(Xn)[:, 1]
    print("\nApplying Model B (BETO vectors)")
else:
    meta["p_cuerpo"] = tfidf_clf.predict_proba(meta["masked"])[:, 1]
    print("\nApplying Model A (masked TF-IDF)")

meta["sense"] = np.where(meta["p_cuerpo"] >= 0.7, "cuerpo",
                np.where(meta["p_cuerpo"] <= 0.3, "propiedad", "incierto"))
by_rule = meta["weak"].isin(["propiedad", "cuerpo", "cultivo", "origen", "mundo", "sagrado", "suelo", "modismo"])
meta.loc[by_rule, "sense"] = meta.loc[by_rule, "weak"]
meta["source"] = np.where(by_rule, "rule", "model")

ORDER = ["propiedad", "cultivo", "origen", "incierto", "modismo", "suelo", "mundo", "sagrado", "cuerpo"]
print("\n=== Final sense of every occurrence ===")
print(pd.crosstab(meta["sense"], meta["source"], margins=True)
        .reindex([s for s in ORDER if s in set(meta["sense"])] + ["All"]).to_string())

model_rows = meta[meta["source"] == "model"]
print("\nMost confident CUERPO decided by the model:")
for _, r in model_rows.sort_values("p_cuerpo", ascending=False).head(8).iterrows():
    print(f"  p={r['p_cuerpo']:.2f} [{r['novela']}] ({r['voz']}) ...{r['local'][:150]}...")
print("\nMost confident PROPIEDAD decided by the model:")
for _, r in model_rows.sort_values("p_cuerpo").head(5).iterrows():
    print(f"  p={r['p_cuerpo']:.2f} [{r['novela']}] ({r['voz']}) ...{r['local'][:150]}...")
print("\nWhere both cues meet (AMBAS) and what the model says:")
for _, r in meta[meta["weak"] == "AMBAS"].iterrows():
    print(f"  p={r['p_cuerpo']:.2f} [{r['novela']}] P='{r['prop_cues']}' C='{r['cuerpo_cues']}' ...{r['clause'][:140]}...")

# ------------------------------------------------------------
# 5. Cross-tabulations (Week 13 s 8), row %
# ------------------------------------------------------------
def pct(rows, cols):
    t = pd.crosstab(rows, cols, normalize="index") * 100
    return t[[c for c in ORDER if c in t.columns]].round(0)

print("\n=== Sense by voice (row %) ===")
print(pct(meta["voz"], meta["sense"]).to_string())
print("\n=== Sense by BETO cluster (row %) ===")
print(pct(meta["cluster"], meta["sense"]).to_string())

k2 = KMeans(n_clusters=2, random_state=42, n_init=20).fit_predict(Xn)
print("\n=== The k=2 split (best silhouette) against the k=4 clusters ===")
print(pd.crosstab(meta["cluster"], k2, rownames=["k=4"], colnames=["k=2"]).to_string())
print("Share of plural 'tierras' by k=4 cluster:")
print(meta.groupby("cluster")["match"].apply(lambda s: s.str.lower().eq("tierras").mean()).round(3).to_string())

print("\n=== Named entities by sense (share of contexts with at least one) ===")
print(meta.assign(has_PER=meta.n_PER > 0, has_LOC=meta.n_LOC > 0)
          .groupby("sense")[["has_PER", "has_LOC"]].mean()
          .reindex([s for s in ORDER if s in set(meta["sense"])]).round(3).to_string())

# Context variables suggested by the literature review. I'm not convinced by the gender one.
# author gender (Perea Anda: woman-nature) and period (Maíz: regional vs. "new" novel)
WOMEN = ("Bombal", "Loynaz", "Somers", "Garro", "Castellanos", "Poniatowska", "Gallardo", "Orphee")
meta["genero_autor"] = np.where(meta["novela"].str.startswith(WOMEN), "mujer", "hombre")
meta["year"] = meta["novela"].str[-4:].astype(int)
meta["periodo"] = np.where(meta["year"] < 1950, "1938-1949", "1950-1971")

for var in ["genero_autor", "periodo"]:
    print(f"\n=== Sense by {var} (row %; n = occurrences, novels) ===")
    t = pct(meta[var], meta["sense"])
    t["n"] = meta[var].value_counts()
    t["novels"] = meta.groupby(var)["novela"].nunique()
    print(t.to_string())

by_nov = pct(meta["novela"], meta["sense"]).sort_values("cuerpo")
by_nov["n"] = meta["novela"].value_counts()          # raw counts: short novels have few uses
print("\n=== Sense by novel (row %, n = occurrences of 'tierra') ===")
print(by_nov.to_string())

# Figure: the nine senses grouped into five bands, so the figure stays readable
GROUPS = {"propiedad": ["propiedad"], "cultivo": ["cultivo"],
          "otros sentidos": ["origen", "modismo", "suelo", "mundo", "sagrado"],
          "incierto": ["incierto"], "cuerpo": ["cuerpo"]}
COLORS = {"propiedad": "#1f5fa8", "cultivo": "#8bb8e8", "otros sentidos": "#c9c2b8",
          "incierto": "#ececec", "cuerpo": "#e0662a"}
fig, ax = plt.subplots(figsize=(9.5, 7))
left = np.zeros(len(by_nov))
for g, members in GROUPS.items():
    vals = by_nov[[m for m in members if m in by_nov.columns]].sum(axis=1).values
    ax.barh(by_nov.index, vals, left=left, color=COLORS[g], label=g, edgecolor="white", linewidth=1)
    left += vals
ax.set_yticks(range(len(by_nov)))
ax.set_yticklabels([f"{nov}  (n={n})" for nov, n in zip(by_nov.index, by_nov["n"])])
ax.set_xlim(0, 100); ax.set_xlabel("% of occurrences of 'tierra'")
ax.set_title("Senses of 'tierra' by novel (rules + classifier)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=5, fontsize=8, frameon=False)
ax.tick_params(axis="y", labelsize=7)
for sp in ["top", "right"]:
    ax.spines[sp].set_visible(False)
plt.tight_layout(); plt.savefig(FIG / "fig5_senses_by_novel.png", dpi=150); plt.close()

meta.drop(columns=["window", "masked"]).to_csv(DATA / "tierra_senses.csv", index=False, encoding="utf-8-sig")
print("\nSaved data/tierra_senses.csv, figures/fig4_confusion.png, figures/fig5_senses_by_novel.png")