# Engineering Decisions Log

### 1. Project Setup & Repo Hygiene
- **Decision:** Keep `models/`, `data/`, and `*.db` out of Git via `.gitignore`.
- **Alternative(s):** Commit the trained DistilBERT weights (~250 MB) and dataset CSVs directly into GitHub.
- **Why:** GitHub rejects files over 100 MB, bloats clone times, and mixing code with regenerable artifacts is bad ML engineering hygiene.

## Decision 2: Leak Removal & Stratified 80/20 Validation Split
- **Context:** Auditing BANKING77 revealed 0 NaNs/duplicates, 6 normalized (lowercase + stripped) train–test overlapping queries, and a 5.3x class imbalance across the 77 intents (`187` down to `35` rows per intent).
- **Decision:**
  1. Dropped the 6 leaked queries from `train` only (9,997 remaining) while keeping the official 3,080-row `test` split untouched.
  2. Split the cleaned training data 80/20 into `train.csv` (7,997) and `val.csv` (2,000) using `stratify=train_df["label"]` and `random_state=42`.
- **Rationale:**
  - Removing leaks from `train` prevents train-to-test memorization while keeping test metrics comparable to published BANKING77 benchmarks.
  - A dedicated validation split allows hyperparameter tuning, checkpoint selection, and confidence-threshold tuning without touching `test.csv`.
  - Stratification ensures rare classes like `contactless_not_working` (35 rows) retain proportional representation (28 train / 7 val) for reliable Macro-F1 evaluation.