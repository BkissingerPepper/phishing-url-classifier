# 01 — Exploratory Data Analysis

Starter notes for exploring PhiUSIIL before modeling. Convert to a `.ipynb` or
keep as a script — the point is to *look at the data* before training anything.

## Steps to work through

1. **Load and confirm label polarity.**
   ```python
   from src.data import load_raw, summarize
   X, y = load_raw()
   summarize(X, y)   # check which integer means "phishing"
   ```

2. **Class balance.** How skewed is it? This decides whether you need
   `class_weight="balanced"`, resampling, or threshold tuning.

3. **Recompute our lexical features** from the raw-URL column and compare their
   distributions for phishing vs legitimate:
   ```python
   from src.features import extract_features
   # build a DataFrame of features, group by label, compare means/medians
   ```
   Which features separate the classes most? (Entropy, suspicious tokens, and
   raw-IP host are usually strong.)

4. **Correlation / redundancy.** Some hand-built features overlap (e.g.
   url_length vs path_length). Note them; tree models tolerate this but it's
   worth understanding.

5. **Sanity-check a few examples by eye.** Pull 10 phishing and 10 legitimate
   URLs and read them. Do the feature values match your intuition?

## What to capture for the writeup

- A bar chart of class balance.
- A table comparing key feature means across classes.
- 2–3 example URLs with their extracted feature vectors.
