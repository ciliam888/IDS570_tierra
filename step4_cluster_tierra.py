# step4_cluster_tierra.py
# ------------------------------------------------------------
# Step 3b: cluster the contextual embeddings of "tierra",
# visualize them, interpret the clusters and look at the borderline cases.
# Logic adapted from Week 13, steps 6, 7 and 8.
# Plus the test Prof. Giugni suggested: can a classifier recover the voice
# (dialogue vs narration) from the embeddings alone?
# ------------------------------------------------------------

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, balanced_accuracy_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline

DATA, FIG = Path("data"), Path("figures")
FIG.mkdir(exist_ok=True)

with open(DATA / "tierra_embeddings.json", "r", encoding="utf-8") as f:
    data = json.load(f)
X = np.array(data["embeddings"])
meta = pd.DataFrame(data["metadata"])
print(f"Loaded {len(X)} embeddings of 'tierra' ({X.shape[1]} dimensions) from {data['model']}")

# To normalise every vector to length 1, so k-means groups by direction
# (= cosine similarity, the measure used in Week 11) and not by vector length.
Xn = normalize(X)

# ------------------------------------------------------------
# 1. How many clusters? Silhouette, as in Week 13 Step 6
# ------------------------------------------------------------
k_range = range(2, 9)
sil = []
for k in k_range:
    labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(Xn)
    sil.append(silhouette_score(Xn, labels, metric="cosine"))
    print(f"  k={k}: silhouette={sil[-1]:.3f}")
best_k = list(k_range)[int(np.argmax(sil))]
print(f"\nBest k by silhouette: {best_k}")

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(list(k_range), sil, "o-", color="#257de0")
ax.set_xlabel("Number of clusters (k)"); ax.set_ylabel("Silhouette (cosine)")
ax.set_title("How many senses of 'tierra'? Silhouette by k")
ax.grid(alpha=.3); plt.tight_layout()
plt.savefig(FIG / "fig2_silhouette.png", dpi=150); plt.close()

# Like Week 13, I also look at a fixed k that matches the question.
# The hypothesis has more than two senses (property, body/burial, world, matter),
# so k = 4 is a good reading size. 
K = 4
km = KMeans(n_clusters=K, random_state=42, n_init=20).fit(Xn)
meta["cluster"] = km.labels_
print(f"\nClusters with k={K}:")
print(meta["cluster"].value_counts().sort_index().to_string())

# ------------------------------------------------------------
# 2. What is each cluster about? (Week 13 Step 3: interpret with TF-IDF top terms)
# ------------------------------------------------------------
STOP = set("""a al algo ante antes como con cual cuando de del desde donde dos el ella ellas ellos en entre
era eran es esa esas ese eso esos esta estaba este esto estos fue ha había han hasta hay la las le les lo
los me mi mis muy más nada ni no nos o otra otro para pero por porque que qué se ser si sí sin sobre su sus
también tan te tenía todo todos tu un una uno unos usted y ya yo él tierra tierras cada pues entonces así
aquí allí mismo tú vez son están está iba fueron hacia sólo solo""".split())

# Only words used in at least 3 novels: this removes character names (Úrsula, Odiseo...)
# so the top terms describe a sense, not a novel.
word_novels = {}
for t, n in zip(meta["window"], meta["novela"]):
    for w in set(re.findall(r"\b[^\W\d_]{3,}\b", t.lower())):
        word_novels.setdefault(w, set()).add(n)
vocab = sorted(w for w, ns in word_novels.items() if len(ns) >= 3 and w not in STOP)

tfidf = TfidfVectorizer(vocabulary=vocab, token_pattern=r"\b[^\W\d_]{3,}\b", sublinear_tf=True)
T = tfidf.fit_transform(meta["window"])
terms = np.array(tfidf.get_feature_names_out())

# Position of this occurrence inside its window (same rule as Step 3: the k-th
# "tierra" of the sentence, then ±40 words around it)
TIERRA = re.compile(r"\b([Tt]ierras?)\b")
_seen = {}
targets = []
for _, r in meta.iterrows():
    key = (r["novela"], r["sent_index"])
    k = _seen.get(key, 0); _seen[key] = k + 1
    ms = list(TIERRA.finditer(r["sentence"]))
    mm = ms[min(k, len(ms) - 1)]
    start = r["context"].find(r["sentence"]) + mm.start()
    left = r["context"][:start].split()[-40:]
    targets.append(len(" ".join(left)) + (1 if left else 0))
meta["target_start"] = targets


def show_in_context(row, width=90):
    w, pos = row["window"], int(row["target_start"])
    return "..." + w[max(0, pos - width): pos + width] + "..."

dist_to_centre = np.linalg.norm(Xn[:, None, :] - km.cluster_centers_[None, :, :], axis=2)

for c in range(K):
    mask = (meta["cluster"] == c).values
    diff = np.asarray(T[mask].mean(0) - T[~mask].mean(0)).ravel()
    print(f"\n===== Cluster {c}  (n={mask.sum()}) =====")
    print("Top terms:", ", ".join(terms[np.argsort(diff)[::-1][:15]]))
    top_novels = meta.loc[mask, "novela"].value_counts().head(4)
    print("Main novels:", "; ".join(f"{n} ({v})" for n, v in top_novels.items()))
    print("Closest to the centre:")
    for i in np.where(mask)[0][np.argsort(dist_to_centre[mask, c])[:5]]:
        r = meta.iloc[i]
        print(f"   [{r['novela']}] ({r['voz']}) {show_in_context(r)}")

# ------------------------------------------------------------
# 3. Visualization (PCA, as in Week 13 Step 6): by cluster and by voice
# ------------------------------------------------------------
xy = PCA(n_components=2, random_state=42).fit_transform(Xn)
COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#f2a600", "#ee7fac", "#008a17", "#ec4647"]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for c in range(K):
    m = meta["cluster"] == c
    axes[0].scatter(xy[m, 0], xy[m, 1], s=8, alpha=.6, color=COLORS[c], label=f"Cluster {c}")
axes[0].set_title(f"Contextual embeddings of 'tierra' (BETO, k={K})")
for v, col in [("narracion", "#bbbbbb"), ("dialogo", "#6a4ce2"), ("cita", "#f2a600"), ("inciso", "#00b894")]:
    m = meta["voz"] == v
    axes[1].scatter(xy[m, 0], xy[m, 1], s=8, alpha=.6, color=col, label=v, zorder=0 if v == "narracion" else 1)
axes[1].set_title("Same points, coloured by voice (rule-based)")
for a in axes:
    a.set_xlabel("PC1"); a.set_ylabel("PC2"); a.legend(fontsize=8, markerscale=2); a.grid(alpha=.2)
plt.tight_layout(); plt.savefig(FIG / "fig3_pca_clusters.png", dpi=150); plt.close()

# ------------------------------------------------------------
# 4. Clusters x novel, x voice, x named entities (Week 13 Step 8: cross-tabulation)
# ------------------------------------------------------------
print("\n=== Cluster by novel (row %) ===")
print((pd.crosstab(meta["novela"], meta["cluster"], normalize="index") * 100).round(0).to_string())

print("\n=== Cluster by voice (row %) ===")
print((pd.crosstab(meta["voz"], meta["cluster"], normalize="index") * 100).round(0).to_string())

print("\n=== Named entities by cluster (share of contexts with at least one) ===")
print(meta.assign(has_PER=meta.n_PER > 0, has_LOC=meta.n_LOC > 0)
          .groupby("cluster")[["has_PER", "has_LOC"]].mean().round(3).to_string())

# ------------------------------------------------------------
# 5. Borderline cases (Week 13): torn between two clusters
# ------------------------------------------------------------
sorted_d = np.sort(dist_to_centre, axis=1)
meta["ambiguity"] = sorted_d[:, 1] - sorted_d[:, 0]
closest_two = np.argsort(dist_to_centre, axis=1)[:, :2]
meta["torn_between"] = [f"{a}-{b}" for a, b in closest_two]

print("\n=== 12 most ambiguous uses of 'tierra' (where the senses merge) ===")
for rank, (_, r) in enumerate(meta.sort_values("ambiguity").head(12).iterrows(), 1):
    print(f"\n{rank}. cluster {r['cluster']}, torn between {r['torn_between']} (gap {r['ambiguity']:.4f})")
    print(f"   [{r['novela']}] ({r['voz']}) {show_in_context(r)}")

meta.sort_values("ambiguity").head(40)[["novela", "voz", "cluster", "torn_between", "ambiguity", "context"]] \
    .to_csv(DATA / "borderline_cases.csv", index=False, encoding="utf-8-sig")

# ------------------------------------------------------------
# 6. Voice probe 
# To train a logistic regression to predict dialogue vs narration from the vectors only.
# Whole novels are held out (GroupKFold), so the model cannot just recognise a novel.
# Control: the same model with the labels shuffled (= chance level).
# ------------------------------------------------------------
m = meta["voz"].isin(["dialogo", "narracion"]).values
Xv, yv, gv = X[m], meta.loc[m, "voz"].values, meta.loc[m, "novela"].values
probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
cv = GroupKFold(n_splits=5)
pred = cross_val_predict(probe, Xv, yv, groups=gv, cv=cv)
y_shuf = np.random.default_rng(42).permutation(yv)
pred_s = cross_val_predict(probe, Xv, y_shuf, groups=gv, cv=cv)
print("\n=== Voice probe: dialogue vs narration from BETO vectors (novels held out) ===")
print(f"  dialogue: {(yv == 'dialogo').sum()}   narration: {(yv == 'narracion').sum()}")
print(f"  balanced accuracy:                 {balanced_accuracy_score(yv, pred):.3f}")
print(f"  balanced accuracy, shuffled labels: {balanced_accuracy_score(y_shuf, pred_s):.3f}  (chance ≈ 0.5)")

meta.drop(columns=["context"]).to_csv(DATA / "tierra_clusters.csv", index=False, encoding="utf-8-sig")
print("\nSaved data/tierra_clusters.csv, data/borderline_cases.csv, "
      "figures/fig2_silhouette.png, figures/fig3_pca_clusters.png")
