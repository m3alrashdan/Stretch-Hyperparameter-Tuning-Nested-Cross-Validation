# Stretch 5B-S1 — Hyperparameter Tuning & Nested Cross-Validation

**Module 5 Week B | Honors Track**


---

## What

Systematic hyperparameter tuning (GridSearchCV) + honest performance estimation
(Nested Cross-Validation) on the Petra Telecom churn dataset (~4,500 rows, 16% churn rate).

**Prerequisite:** Lab 5B base + Challenge Tier 1 (Threshold Tuning).

---

## Why

`GridSearchCV.best_score_` is optimistically biased — the same data informed both
hyperparameter *selection* and performance  *evaluation* . Nested CV separates these
two concerns to expose the real selection bias gap.

---

## How to Run

```bash
pip install -r requirements.txt
python stretch_5b_s1.py
```

Outputs saved to `results/`:

* `heatmap_gridsearch.png` — Part 1 heatmap
* `nested_cv_comparison.png` — Part 2 bar chart
* `nested_cv_table.csv` — Part 2 summary table

---

## Results

### Part 1 — GridSearchCV (45 combos × 5 folds = 225 fits)

| Metric             | Value                                                         |
| ------------------ | ------------------------------------------------------------- |
| Best params        | `max_depth=5`,`min_samples_split=10`,`n_estimators=200` |
| Best CV F1 (inner) | 0.5017                                                        |

![Heatmap](results/heatmap_gridsearch.png)

**Analysis:**
`max_depth` has the largest impact on F1: shallow trees (depth=3) underfit noticeably,
while performance plateaus from depth=5 onward, suggesting the dataset signal is
captured within moderate-depth trees. `n_estimators` shows diminishing returns beyond
100 — going from 50 to 100 gives a small lift, but 100 to 200 adds almost nothing on
this dataset size. `min_samples_split` has the smallest effect; the best value (10) adds
slight regularisation by preventing splits on very small groups. The flat plateau across
`depth >= 5` indicates the model is neither severely underfitting nor overfitting. If
expanding the grid, exploring `max_features` and `min_samples_leaf` would be more
informative than pushing depth further, since trees deeper than 10 give no measurable
F1 improvement on this ~3,600-row training set.

---

### Part 2 — Nested Cross-Validation

**Outer CV:** `StratifiedKFold(5, random_state=0)` — honest evaluation
**Inner CV:** `GridSearchCV` with `StratifiedKFold(5, random_state=42)` — hyperparameter selection

| Metric                                           | Random Forest     | Decision Tree      |
| ------------------------------------------------ | ----------------- | ------------------ |
| Inner best_score_ (mean ± std)                  | 0.4936 ± 0.0060  | 0.4685 ± 0.0056   |
| Outer nested CV score (mean ± std)              | 0.4887 ± 0.0221  | 0.4694 ± 0.0069   |
| **Gap (inner − outer) ← selection bias** | **+0.0050** | **−0.0009** |

![Nested CV](results/nested_cv_comparison.png)

**Analysis:**
The Random Forest shows a gap of +0.0050 (inner 0.4936 vs outer 0.4887), while the
Decision Tree gap is −0.0009 (inner 0.4685 vs outer 0.4694). The RF gap is larger
because the RF grid is 3× bigger (45 vs 15 combinations), giving GridSearchCV more
chances to find a configuration that scores well on the inner folds by chance. The DT
has higher per-tree variance but its smaller grid limits how much the inner CV can
overfit to a specific combination. On this moderate-sized dataset (~4,500 rows) both
gaps are small in absolute terms, because inner and outer folds draw from the same
distribution with enough samples to be representative.

The GridSearchCV `best_score_` from Part 1 (0.5017) is reasonably trustworthy for the
random forest: the gap of +0.0050 is small relative to the score, so the inner estimate
only slightly overestimates true performance. For the decision tree the gap (−0.0009)
is negligible. Selection bias would grow on a much larger grid or a noisier dataset,
and shrinks with more data — more data makes each inner fold more representative of the
full distribution, so lucky configurations become less likely to be chosen.

This mirrors the Week A principle exactly: just as the held-out test set must never be
used to make training decisions, the outer folds in nested CV act as the held-out
evaluator for the entire tuning procedure. Any data that informed a decision cannot
honestly evaluate that same decision.
