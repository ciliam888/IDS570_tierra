# step0_setup.py
# ------------------------------------------------------------
# IDS 570 Term Project - "tierra" in mid-century Latin American novels
# Step 0: check the project folder and the environment before doing anything else
# (same logic as Week 08, Step 0)
# ------------------------------------------------------------

from pathlib import Path
import sys

print("Python version:", sys.version.split()[0])   # the class recommends 3.11.x

TEXT_DIR = Path("texts")

# 1. Can Python see the texts?
files = sorted(TEXT_DIR.glob("*.txt"))
print(f"\nFound {len(files)} .txt files in {TEXT_DIR.resolve()}")
for f in files:
    print("  ", f.name)

if not files:
    print("\nNo files found: are you running this from the project folder? "
          "Is the folder called 'texts'?")

# 2. Read one file to make sure the encoding is right (accents, ñ, rayas de diálogo)
if files:
    example = files[0]
    text = example.read_text(encoding="utf-8", errors="replace")
    print(f"\nReading: {example.name}")
    print("Characters:", len(text))
    print("Replacement characters (�):", text.count("�"), " <- should be 0")
    print("\nFirst 400 characters:\n")
    print(text[:400])

# 3. Packages
print("\nChecking packages...")
for pkg in ["pandas", "numpy", "sklearn", "matplotlib", "spacy", "torch", "transformers", "gensim"]:
    try:
        __import__(pkg)
        print(f"  {pkg:13s} OK")
    except ImportError:
        print(f"  {pkg:13s} MISSING  -> pip install {pkg if pkg != 'sklearn' else 'scikit-learn'}")

# 4. Create the output folders
Path("data").mkdir(exist_ok=True)
Path("figures").mkdir(exist_ok=True)
print("\nFolders data/ and figures/ are ready.")
