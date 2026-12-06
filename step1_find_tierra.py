# step1_find_tierra.py
# ------------------------------------------------------------
# Step 1 (Term Project prompt): find every occurrence of "tierra", choose the
# unit of analysis, and describe its distribution across the corpus.
# Logic adapted from Week 13, Step 4.
#
# Unit of analysis: the sentence that contains "tierra/tierras" plus the two
# sentences before and after it (±2 sentences).
# ------------------------------------------------------------

import re
import json
from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt

TEXT_DIR = Path("texts")

# The four novels of my data exploration stay in the corpus no matter what (core).
# Every other novel needs at least 20 occurrences (threshold decided in advance).
CORE = {"Bombal_La_amortajada_1938", "Castellanos_Balun_Canan_1957",
        "Garro_Los_recuerdos_del_porvenir_1963", "Somers_La_mujer_desnuda_1950"}
THRESHOLD = 20

# "tierra" and "tierras"; \b = word boundary, so "aterrizar" or "tierrita" are not counted
TIERRA = re.compile(r"\b([Tt]ierras?)\b")

# ------------------------------------------------------------
# 1. Load the novels
# ------------------------------------------------------------
documents = []
for path in sorted(TEXT_DIR.glob("*.txt")):
    text = path.read_text(encoding="utf-8", errors="replace")
    documents.append({"novela": path.stem, "text": text})

print(f"Loaded {len(documents)} novels.\n")

# ------------------------------------------------------------
# 2. Split into sentences
# In Week 13 the sentence splitter used re.split(r"[.;!?]+"). Spanish novels need two changes.
#  - no split on ";" (Yáñez or Fuentes use it inside long sentences)
#  - keep the punctuation and split also after "…" and closing quotes
# We split each paragraph separately, so we also know whether a sentence is dialogue.
# ------------------------------------------------------------
SENT_SPLIT = re.compile(r"(?<=[.?!…])[»”\"’)]*\s+(?=[—–\-«“\"¿¡(]?\s*[A-ZÁÉÍÓÚÑÜ])")


def split_sentences(paragraph):
    return [s.strip() for s in SENT_SPLIT.split(paragraph) if s.strip()]


def voice_of(paragraph, position):
    """Rule-based voice label (no model involved):
       dialogo   = inside a character's speech (paragraph opened by a dash)
       inciso    = the narrator's tag inside dialogue ('—dijo él—')
       cita      = inside « » or “ ” in a narrated paragraph
       narracion = everything else"""
    p = paragraph.lstrip()
    if p.startswith(("—", "–")) or re.match(r"^-(?=\S)", p):
        dashes = len(re.findall(r"[—–]", paragraph[:position]))
        return "dialogo" if dashes % 2 == 1 else "inciso"
    before = paragraph[:position]
    if before.count("«") > before.count("»") or before.count("“") > before.count("”"):
        return "cita"
    return "narracion"


# ------------------------------------------------------------
# 3. Find "tierra" and save the ±2-sentence context
# ------------------------------------------------------------
occurrences = []

for doc in documents:
    # paragraphs are separated by blank lines in the cleaned texts
    paragraphs = [re.sub(r"\s*\n\s*", " ", p) for p in doc["text"].split("\n\n") if p.strip()]

    # flat list of sentences, remembering the paragraph and the position inside it
    sentences = []
    for par in paragraphs:
        cursor = 0
        for s in split_sentences(par):
            start = par.find(s, cursor)
            sentences.append({"text": s, "paragraph": par, "offset": start})
            cursor = start + len(s)

    for i, sent in enumerate(sentences):
        for m in TIERRA.finditer(sent["text"]):
            context = " ".join(s["text"] for s in sentences[max(0, i - 2): i + 3])
            occurrences.append({
                "novela": doc["novela"],
                "sent_index": i,
                "position": round(i / max(1, len(sentences) - 1), 4),  # 0 = beginning, 1 = end
                "match": m.group(1),                                    # tierra / tierras / Tierra
                "voz": voice_of(sent["paragraph"], sent["offset"] + m.start()),
                "sentence": sent["text"],
                "context": context,
            })

print(f"Found {len(occurrences)} occurrences of 'tierra/tierras' "
      f"in {len(set(o['novela'] for o in occurrences))} novels.\n")

# ------------------------------------------------------------
# 4. Which novels enter the corpus?
# ------------------------------------------------------------
counts = Counter(o["novela"] for o in occurrences)
in_corpus = {n for n, c in counts.items() if c >= THRESHOLD} | (CORE & set(counts))

print("Novels below the threshold (kept only if they are core):")
for n, c in sorted(counts.items(), key=lambda x: x[1]):
    if c < THRESHOLD:
        print(f"  {c:>4}  {n}  {'(core: kept)' if n in CORE else '(dropped)'}")

occurrences = [o for o in occurrences if o["novela"] in in_corpus]
print(f"\nCorpus: {len(in_corpus)} novels, {len(occurrences)} occurrences.\n")

# ------------------------------------------------------------
# 5. Look at some examples (sanity check, as in Week 13 step_4_sanity)
# ------------------------------------------------------------
def show_in_context(o, width=90):
    s = o["sentence"]
    pos = s.find(o["match"])
    return "..." + s[max(0, pos - width): pos + width] + "..."

print("=== Sample occurrences ===\n")
for o in occurrences[::300][:8]:
    print(f"[{o['novela']}] ({o['voz']})")
    print(f"  {show_in_context(o)}\n")

# ------------------------------------------------------------
# 6. Distribution across documents
# ------------------------------------------------------------
df = pd.DataFrame(occurrences)
words = {d["novela"]: len(d["text"].split()) for d in documents}

by_novel = (df.groupby("novela")
              .agg(n=("match", "size"),
                   plural=("match", lambda m: m.str.lower().str.endswith("s").mean()),
                   dialogo=("voz", lambda v: (v == "dialogo").mean()))
              .reset_index())
by_novel["palabras"] = by_novel["novela"].map(words)
by_novel["por_10k"] = by_novel["n"] / by_novel["palabras"] * 10_000
by_novel["core"] = by_novel["novela"].isin(CORE)
by_novel = by_novel.sort_values("por_10k", ascending=False).round(3)

print("=== Occurrences per novel ===")
print(by_novel[["novela", "n", "por_10k", "plural", "dialogo"]].to_string(index=False))

print("\n=== Voice (rule-based) ===")
print(df["voz"].value_counts(normalize=True).round(3).to_string())
print("\nShare of plural 'tierras':", round(df["match"].str.lower().str.endswith("s").mean(), 3))

# ------------------------------------------------------------
# 7. Save
# ------------------------------------------------------------
Path("data").mkdir(exist_ok=True)
with open(Path("data") / "tierra_occurrences.json", "w", encoding="utf-8") as f:
    json.dump(occurrences, f, ensure_ascii=False, indent=2)
by_novel.to_csv(Path("data") / "tierra_by_novel.csv", index=False)

# Figure: occurrences per 10,000 words, core novels in blue
Path("figures").mkdir(exist_ok=True)
plot = by_novel.sort_values("por_10k")
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(plot["novela"], plot["por_10k"],
        color=["#257de0" if c else "#f47230" for c in plot["core"]])
for y, (v, n) in enumerate(zip(plot["por_10k"], plot["n"])):
    ax.text(v + 0.2, y, f"n={n}", va="center", fontsize=8)
ax.set_xlabel("Occurrences of tierra/tierras per 10,000 words")
ax.set_title(f"'Tierra' in the corpus: {len(df)} occurrences in {len(plot)} novels (blue = core)")
plt.tight_layout()
plt.savefig(Path("figures") / "fig1_tierra_by_novel.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nSaved data/tierra_occurrences.json, data/tierra_by_novel.csv "
      "and figures/fig1_tierra_by_novel.png")
