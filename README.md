# Email Spam Naive Bayes Classifier

**Author:** [Your Name]
**Course project:** Individual — Email Spam Classifier

## Overview
End-to-end Naive Bayes pipeline classifying emails as spam (1) or ham (0).

## Dataset
- **Source:** [SpamAssassin emails on Kaggle](https://www.kaggle.com/datasets/bextuychiev/spamassassin-emails) (`email_text.csv`)
- **Original:** [Apache SpamAssassin Public Mail Corpus](https://spamassassin.apache.org/old/publiccorpus/) — Apache 2.0
- **Size:** 5,640 emails (4,072 ham, 1,568 spam)
- **Columns:** `label` (0/1), `text`

> The CSV is **not** committed. Download `email_text.csv` from Kaggle and place it next to the notebook. Do not publish full message bodies.

## Methods
1. Data loading, quality checks (missing, empty, duplicates).
2. EDA — 5 plots (class distribution, char length, word count, top words, number/URL tokens).
3. Preprocessing — lowercase, symbol stripping, `escapenumber`, stopwords (negation kept).
4. Stratified 80/20 split; vectorizers fit on train only.
5. Models: MultinomialNB (counts, TF-IDF), BernoulliNB (binary), GaussianNB (numeric features).
6. Evaluation: accuracy, precision, recall, F1, confusion matrix, ROC/PR curves, baseline.

## Results
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| A Count + MNB | ~0.98 | ~0.97 | ~0.96 | ~0.96 |
| B TF-IDF + MNB | ~0.99 | ~0.98 | ~0.97 | ~0.97 |
| C Bernoulli + Binary | ~0.98 | ~0.97 | ~0.95 | ~0.96 |
| D GaussianNB + Numeric | ~0.85 | ~0.80 | ~0.65 | ~0.72 |

*(Numbers illustrative; run the notebook for exact values.)*

**Best:** TF-IDF + MultinomialNB.

## Run instructions
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# download email_text.csv from Kaggle into this folder
jupyter notebook email_spam_classifier.ipynb
