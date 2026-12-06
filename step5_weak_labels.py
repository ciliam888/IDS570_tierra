# step5_weak_labels.py
# ------------------------------------------------------------
# Weak supervision (Week 8): label occurrences of "tierra" with cue-word rules.
#
# Target senses (the two classes of the classifier in Step 6):
#     PROPIEDAD = land that is owned, worked, inherited or fought over
#     CUERPO    = earth that receives / covers / decomposes bodies
# Other senses, set aside by rule (not used to train the classifier):
#     CULTIVO   = worked land ("sembrar la tierra", "tierra de labor")
#     ORIGEN    = homeland, place of origin ("mi tierra", "tierra natal")
#     MUNDO     = the world, the cosmos ("el cielo y la tierra", "la faz de la tierra")
#     SAGRADO   = sacred / mother earth ("tierra sagrada", "madre tierra")
#     SUELO     = ground, floor, building material ("piso de tierra", "cayó a tierra")
#     MODISMO   = idioms ("echar por tierra", "tierra firme", "tierra de nadie")
# The categories follow the RAE dictionary and academic discourse (see tierra_rules.py).
#
# The rules were refined after a first manual check (see Step 7), which showed
# four kinds of error, and then after the literature review. Fixes:
#   1. cue word in another sentence  -> cues only count in the same clause as "tierra"
#   2. "tierra" = homeland            -> origen
#   3. "tierra" = world               -> mundo
#   4. metaphor / idiom               -> modismo, and figurative cue words are ignored
#   5. literature review              -> cultivo split from propiedad; sagrado and suelo;
#                                        new cues (terrateniente, hacendado, cacique, cerco,
#                                        dar tierra...); "echar tierra al asunto" = idiom
#
# ------------------------------------------------------------

import re
from pathlib import Path

import pandas as pd

DATA = Path("data")
meta = pd.read_csv(DATA / "tierra_clusters.csv")
print(f"Loaded {len(meta)} occurrences of 'tierra'")

LOCAL = 15   # maximum distance (in words) between a cue and "tierra"

# ------------------------------------------------------------
# 1. The context to look for cues
#    local  = ±15 words around "tierra" (what I read when checking by hand)
#    clause = only the clause that contains "tierra", still max ±15 words  (fix 1)
# ------------------------------------------------------------
BOUND = re.compile(r"[.!?…;—¡¿]")


def local_words(row):
    w, ts = row["window"], int(row["target_start"])
    return " ".join(w[:ts].split()[-LOCAL:] + w[ts:].split()[:LOCAL + 1]).lower()


def clause(row):
    w, ts = row["window"], int(row["target_start"])
    starts = [m.end() for m in BOUND.finditer(w[:ts])]
    start = starts[-1] if starts else 0
    nxt = BOUND.search(w, ts + len(row["match"]))
    end = nxt.start() if nxt else len(w)
    left = w[start:ts].split()[-LOCAL:]
    right = w[ts:end].split()[:LOCAL + 1]          # +1 = the word "tierra" itself
    return " ".join(left + right).lower()


meta["local"] = meta.apply(local_words, axis=1)
meta["clause"] = meta.apply(clause, axis=1)

# ------------------------------------------------------------
# 2. Cue words: defined in tierra_rules.py (shared with Step 6)
# ------------------------------------------------------------
from tierra_rules import RULES, find_cues, assign_label

for name in RULES:
    meta[f"{name}_cues"] = meta["clause"].apply(lambda t, n=name: find_cues(n, t))

# ------------------------------------------------------------
# 3. From cues to a weak label (the order of priority is in tierra_rules.assign_label):
#    property and body win; if both appear -> AMBAS; then idiom, sacred, ground,
#    cultivation, origin, world; no cue -> MAYBE
# ------------------------------------------------------------
has = {n: meta[f"{n}_cues"] != "" for n in RULES}
meta["weak"] = [assign_label({n: has[n].iloc[i] for n in RULES}) for i in range(len(meta))]

print("\nWeak labels (rules only):")
print(meta["weak"].value_counts().to_string())

print("\nThree examples per label:")
for lab in ["propiedad", "cuerpo", "cultivo", "origen", "mundo", "sagrado", "suelo", "modismo", "AMBAS"]:
    for _, r in meta[meta.weak == lab].sample(min(3, (meta.weak == lab).sum()), random_state=1).iterrows():
        cues = "; ".join(f"{n}='{r[n + '_cues']}'" for n in RULES if r[n + "_cues"])
        print(f"  [{lab}] {cues} [{r['novela']}] ...{r['clause'][:140]}...")

# ------------------------------------------------------------
# 4. Save
# ------------------------------------------------------------
meta.to_csv(DATA / "weak_labels.csv", index=False, encoding="utf-8-sig")

# Template for a manual check: 15 propiedad + 15 cuerpo not checked in round 1.
# Written only once, so my annotations are never overwritten.
template = DATA / "manual_check_round2.csv"
if not template.exists():
    seen = set()
    r1 = DATA / "manual_check_round1.csv"
    if r1.exists():
        old = pd.read_csv(r1, encoding="utf-8-sig")
        seen = set(zip(old["novela"], old["local"]))
    pool = meta[meta["weak"].isin(["propiedad", "cuerpo"])]
    pool = pool[[(n, l) not in seen for n, l in zip(pool["novela"], pool["local"])]]
    chk = (pool.sample(frac=1, random_state=7).groupby("weak").head(15)
           [["novela", "voz", "weak", "prop_cues", "cuerpo_cues", "local"]])
    chk["correct"] = ""
    chk.to_csv(template, index=False, encoding="utf-8-sig")
    print(f"\nWrote {template} ({len(chk)} rows to check by hand)")

print("Saved data/weak_labels.csv")