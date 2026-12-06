# step2_ner.py
# ------------------------------------------------------------
# Step 2 (Term Project prompt): Named Entity Recognition with spaCy.
# Logic adapted from Week 10 (Steps 2-3).
#
# Differences with Week 10:
#  - Spanish model: es_core_news_lg. Its labels are PER, LOC, ORG, MISC.
#    There is NO GPE: countries, cities and regions are all LOC.
#  - We run spaCy on the ±2-sentence context of each occurrence, not on whole
#    novels. The contexts are short, so we do not need the 50,000-character chunks.
# ------------------------------------------------------------

import json
import re
import random
from pathlib import Path
from collections import Counter

import pandas as pd
import spacy

DATA = Path("data")

# Load the occurrences from Step 1
with open(DATA / "tierra_occurrences.json", "r", encoding="utf-8") as f:
    occurrences = json.load(f)
print(f"Loaded {len(occurrences)} occurrences.")

# Load the Spanish model. We switch off the parts we do not need (faster).
nlp = spacy.load("es_core_news_lg", disable=["parser", "lemmatizer"])
print("spaCy model loaded:", nlp.meta["name"], nlp.meta["version"])

# ------------------------------------------------------------
# 1. Try one context first (as in Week 10, Step 2)
# ------------------------------------------------------------
doc = nlp(occurrences[0]["context"])
print("\nOne example context:\n", occurrences[0]["context"][:300], "...")
for ent in doc.ents:
    print("  ", ent.text, "|", ent.label_)

# ------------------------------------------------------------
# 2. Run on all contexts
# nlp.pipe processes the texts in batches: much faster than a loop with nlp(text)
# ------------------------------------------------------------
print("\nRunning spaCy on all contexts...")
all_entities = []
tierra_as_entity = Counter()   # spaCy sometimes tags "La tierra" itself as LOC. report it, then drop it
contexts = [o["context"] for o in occurrences]

for i, (occ, doc) in enumerate(zip(occurrences, nlp.pipe(contexts, batch_size=64))):
    seen = set()            # count each entity once per context
    for ent in doc.ents:
        text = ent.text.strip()
        # the word I am studying is not a co-occurring entity: drop any entity that
        # contains it ("La tierra", "la Tierra", "Tierra Santa"...), but keep a count
        if re.search(r"\b[Tt]ierras?\b", text):
            tierra_as_entity[(text, ent.label_)] += 1
            continue
        if (text, ent.label_) in seen:
            continue
        seen.add((text, ent.label_))
        all_entities.append({"occ_index": i, "novela": occ["novela"],
                             "entity_text": text, "entity_label": ent.label_})
    labels_here = Counter(lab for _, lab in seen)
    occ["n_PER"] = labels_here.get("PER", 0)
    occ["n_LOC"] = labels_here.get("LOC", 0)
    occ["n_ORG"] = labels_here.get("ORG", 0)
    occ["n_MISC"] = labels_here.get("MISC", 0)
    if (i + 1) % 250 == 0:
        print(f"  processed {i + 1}/{len(occurrences)}")

print(f"\nTotal entities extracted: {len(all_entities)}")

print(f"\nEntities that contained 'tierra' itself (dropped): {sum(tierra_as_entity.values())}")
for (t, lab), n in tierra_as_entity.most_common(10):
    print(f"{n:>6}  {t} | {lab}")

# Save the raw mentions (Important step in Week 10: spaCy is the slow part, save once)
with open(DATA / "tierra_entities_raw.json", "w", encoding="utf-8") as f:
    json.dump(all_entities, f, ensure_ascii=False, indent=2)
with open(DATA / "tierra_occurrences_ner.json", "w", encoding="utf-8") as f:
    json.dump(occurrences, f, ensure_ascii=False, indent=2)

# ------------------------------------------------------------
# 3. Frequency table by entity type (required output)
# ------------------------------------------------------------
def normalize_ent(text):
    """Same minimal normalization as Week 10: trim and collapse whitespace.
    We do NOT lowercase: in Spanish the capital letter is what marks a proper name."""
    return re.sub(r"\s+", " ", text.strip())

ents = pd.DataFrame(all_entities)
ents["entity_norm"] = ents["entity_text"].map(normalize_ent)

print("\nEntity mentions by type:")
print(ents["entity_label"].value_counts().to_string())

freq = (ents.groupby(["entity_label", "entity_norm"]).size()
            .rename("contexts").reset_index()
            .sort_values(["entity_label", "contexts"], ascending=[True, False]))
freq.to_csv(DATA / "ner_frequency.csv", index=False)

for lab in ["LOC", "PER", "ORG", "MISC"]:
    print(f"\nTop 15 {lab}:")
    for _, r in freq[freq.entity_label == lab].head(15).iterrows():
        print(f"{r.contexts:>6}  {r.entity_norm}")

# ------------------------------------------------------------
# 4. Which novel does each top LOC come from?
# (a place name usually belongs to one novel: Comala, Ixtepec, Tierra Santa...)
# ------------------------------------------------------------
top_loc = freq[freq.entity_label == "LOC"].head(10)["entity_norm"]
print("\nTop LOC by novel:")
print(ents[ents.entity_norm.isin(top_loc)]
      .groupby(["entity_norm", "novela"]).size().sort_values(ascending=False).head(15).to_string())

# ------------------------------------------------------------
# 5. Co-occurrence examples: tierra + a place / a person (required output)
# ------------------------------------------------------------
def show_in_context(occ, width=110):
    s = occ["context"]
    pos = s.find(occ["match"], s.find(occ["sentence"]))
    return "..." + s[max(0, pos - width): pos + width] + "..."

random.seed(570)
for lab in ["LOC", "PER"]:
    print(f"\n=== Examples: tierra + {lab} ===")
    sample = random.sample([e for e in all_entities if e["entity_label"] == lab], 5)
    for e in sample:
        occ = occurrences[e["occ_index"]]
        print(f"[{e['entity_text']}] {occ['novela']} ({occ['voz']})")
        print(f"   {show_in_context(occ)}\n")

# ------------------------------------------------------------
# 6. Density: share of contexts with at least one PER / LOC, by novel
# ------------------------------------------------------------
occ_df = pd.DataFrame(occurrences)
density = (occ_df.assign(has_PER=occ_df.n_PER > 0, has_LOC=occ_df.n_LOC > 0)
                 .groupby("novela")[["has_PER", "has_LOC"]].mean().round(3)
                 .sort_values("has_LOC", ascending=False))
print("\nShare of contexts with at least one PER / LOC:")
print(density.to_string())
print("\nWhole corpus:", density.mean().round(3).to_dict())

# ------------------------------------------------------------
# 7. Errors: export 50 random entities to check by hand
# ------------------------------------------------------------
check = ents.sample(50, random_state=570).copy()
check["context"] = [show_in_context(occurrences[i], 80) for i in check["occ_index"]]
check["correct"] = ""
check[["novela", "entity_text", "entity_label", "context", "correct"]].to_csv(
    DATA / "ner_check_manual.csv", index=False, encoding="utf-8-sig")
print("\nSaved data/ner_check_manual.csv: fill the 'correct' column by hand (1/0).")