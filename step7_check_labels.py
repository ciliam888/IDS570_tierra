# step7_check_labels.py
# ------------------------------------------------------------
# How good are the weak labels? 
# Round 1 (data/manual_check_round1.csv): checked BEFORE the rules were refined.
#   -> precision of the first rules, and what the refined rules (Step 5) do with
#      each row I marked: wrong labels removed, right labels kept.
#      (Optimistic for the refined rules: they were fixed looking at these rows.)
# Round 2 (data/manual_check_round2.csv): fresh rows labeled by the refined rules.
# I filled the column 'correct' with 1 (label right) or 0 (label wrong); empty = ignored.
# ------------------------------------------------------------

from pathlib import Path

import pandas as pd

DATA = Path("data")
current = pd.read_csv(DATA / "weak_labels.csv", encoding="utf-8-sig")[["novela", "local", "weak", "clause"]]
current = current.drop_duplicates(["novela", "local"])


def load(path):
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    return df.dropna(subset=["correct"])


def precision(df, label_col):
    t = df.groupby(label_col)["correct"].agg(["count", "mean"]).rename(columns={"mean": "precision"})
    print(t.round(3).to_string())
    print(f"overall: {df['correct'].mean():.3f}  (n={len(df)})")


# ---------------- Round 1 ----------------
r1_path = DATA / "manual_check_round1.csv"
if r1_path.exists():
    r1 = load(r1_path).rename(columns={"weak": "first_rules"})
    r1 = r1.merge(current.rename(columns={"weak": "refined_rules"}), on=["novela", "local"], how="left")
    print("=== Round 1: precision of the FIRST rules ===")
    precision(r1, "first_rules")

    print("\nWhat the refined rules do with the rows you checked:")
    print(pd.crosstab([r1["first_rules"], r1["correct"].map({1: "right", 0: "wrong"})],
                      r1["refined_rules"]).to_string())
    kept = r1["first_rules"] == r1["refined_rules"]
    wrong, right = r1["correct"] == 0, r1["correct"] == 1
    print(f"\nWrong labels removed: {(wrong & ~kept).sum()} of {wrong.sum()}")
    print(f"Right labels kept:    {(right & kept).sum()} of {right.sum()}")
    if kept.any():
        print(f"Precision of the refined rules on these rows: {r1.loc[kept, 'correct'].mean():.3f} (optimistic)")
    print("\nWrong labels the refined rules still keep:")
    for _, r in r1[wrong & kept].iterrows():
        print(f"  [{r['refined_rules']}] [{r['novela']}] ...{r['clause'][:150]}...")
else:
    print(f"(no {r1_path}: skipping round 1)")

# ---------------- Round 2 ----------------
r2_path = DATA / "manual_check_round2.csv"
if r2_path.exists() and len(load(r2_path)):
    r2 = load(r2_path)
    print("\n=== Round 2: precision of the REFINED rules (fresh rows) ===")
    precision(r2, "weak")
    print("\nLabels you marked wrong:")
    for _, r in r2[r2["correct"] == 0].iterrows():
        cue = r["cuerpo_cues"] if r["weak"] == "cuerpo" else r["prop_cues"]
        print(f"  [{r['weak']}] cue='{cue}' [{r['novela']}] ...{str(r['local'])[:150]}...")
else:
    print("\n(round 2 not filled in yet: data/manual_check_round2.csv)")