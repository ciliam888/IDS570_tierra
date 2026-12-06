# step3_tierra_embeddings.py
# ------------------------------------------------------------
# Step 3a: contextual embeddings of "tierra" with BETO.
# Logic adapted from Week 13, s 5 (Extracting Contextual Embeddings for 'Credit').
#
# Model: BETO (dccuchile/bert-base-spanish-wwm-cased), a BERT-base model pretrained
# on Spanish. Like bert-base in Week 11, it gives one 768-dimension vector per token
# OCCURRENCE: the vector of "tierra" changes with its context.
# Two differences with Week 13:
#  1. Text window: ±40 words around "tierra" inside the ±2-sentence unit. Some
#     sentences by Yáñez or Fuentes have 500+ words and would pass BERT's 512-token
#     limit.
#  2. We find the target by its character position (offset_mapping), not by
#     rebuilding words from ## pieces. A context can contain "tierra" twice, and
#     we want the vector of THIS occurrence, not of the first one.
# ------------------------------------------------------------

import json
import re
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

DATA = Path("data")
MODEL_NAME = "dccuchile/bert-base-spanish-wwm-cased"   
WINDOW = 40                                            
TIERRA = re.compile(r"\b([Tt]ierras?)\b")

# ------------------------------------------------------------
# Load the model (as in Week 13: model.eval())
# ------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME)
model.eval()

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():       
    device = "mps"
else:
    device = "cpu"
model.to(device)
print(f"Loaded {MODEL_NAME} on {device}")

# Occurrences with the NER columns from Step 2
with open(DATA / "tierra_occurrences_ner.json", "r", encoding="utf-8") as f:
    occurrences = json.load(f)
print(f"Loaded {len(occurrences)} occurrences.\n")


# ------------------------------------------------------------
# 1. Build the window around THIS occurrence
# ------------------------------------------------------------
# If a sentence has "tierra" twice, Step 1 saved two records with the same sentence.
# I count them in order to know which one each record refers to.
nth_in_sentence = defaultdict(int)


def build_window(occ):
    key = (occ["novela"], occ["sent_index"])
    k = nth_in_sentence[key]
    nth_in_sentence[key] += 1

    sentence, context = occ["sentence"], occ["context"]
    matches = list(TIERRA.finditer(sentence))
    m = matches[min(k, len(matches) - 1)]
    sent_start = context.find(sentence)
    start = sent_start + m.start()                 # position of the target in the context
    end = start + len(m.group(1))

    left = context[:start].split()[-WINDOW:]
    right = context[end:].split()[:WINDOW]
    left_text = " ".join(left)
    window = (left_text + " " if left else "") + m.group(1) + (" " + " ".join(right) if right else "")
    target_start = len(left_text) + (1 if left else 0)
    return window, target_start, target_start + len(m.group(1))


# ------------------------------------------------------------
# 2. Embedding of the target word (Week 13 get_word_embedding, with offsets)
# ------------------------------------------------------------
def get_word_embedding(text, start, end):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512,
                       return_offsets_mapping=True)
    offsets = inputs.pop("offset_mapping")[0].tolist()
    # the sub-word tokens whose characters fall inside the target word
    target_indices = [i for i, (a, b) in enumerate(offsets) if b > a and a < end and b > start]
    if not target_indices:
        return None
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
    hidden = outputs.last_hidden_state[0].cpu()
    # if "tierras" is split into pieces (tierra + ##s), lets obtain an average, as in Week 13
    return hidden[target_indices].mean(dim=0).numpy()


# Quick check: is "tierra" one token or several in BETO?
for w in ["tierra", "tierras", "Tierra"]:
    print(f"  {w:8s} -> {tokenizer.tokenize(w)}")

# ------------------------------------------------------------
# 3. Extract all embeddings
# ------------------------------------------------------------
print("\nExtracting contextual embeddings for 'tierra'...\n")
embeddings, metadata = [], []
for i, occ in enumerate(occurrences):
    window, s, e = build_window(occ)
    emb = get_word_embedding(window, s, e)
    if emb is not None:
        embeddings.append(emb.tolist())
        occ["window"] = window
        metadata.append(occ)
    if (i + 1) % 100 == 0:
        print(f"  Processed {i + 1}/{len(occurrences)}...")

print(f"\nExtracted {len(embeddings)} embeddings out of {len(occurrences)} occurrences.")

# Sanity check: the same word in two contexts should NOT have the same vector
a, b = np.array(embeddings[0]), np.array(embeddings[1])
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print(f"Cosine similarity between occurrence 0 and 1: {cos:.3f}  (below 1.0 = contextual)")

with open(DATA / "tierra_embeddings.json", "w", encoding="utf-8") as f:
    json.dump({"model": MODEL_NAME, "embeddings": embeddings, "metadata": metadata}, f, ensure_ascii=False)
print("Saved to data/tierra_embeddings.json")
