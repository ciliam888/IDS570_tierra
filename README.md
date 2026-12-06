
# Property and Body: Two Meanings of the Word Tierra across Twenty-Two Latin American Novels (1938–1971)

Code for the analysis of property and body senses of *tierra* [earth, land].

1. `step0_setup.py` (checks texts and packages)
2. `step1_find_tierra.py` (occurrences, sentences, voice, corpus threshold)
3. `step2_ner.py` (spaCy NER (es_core_news_lg))
4. `step3_tierra_embeddings.py` (BETO embeddings (dccuchile/bert-base-spanish-wwm-cased))
5. `step4_cluster_tierra.py` (silhouette, KMeans, PCA, borderline cases, voice probe)
6. `step5_weak_labels.py` (cue-word rules (defined in `tierra_rules.py`))
7. `step6_classifier.py` (logistic regression, evaluation by novel, application)
8. `step7_check_labels.py` (precision from manual checks)

Python 3.11, `pip install -r requirements.txt`, `python -m spacy download es_core_news_lg`.

## Data
The novels are under copyright and are not included. 
