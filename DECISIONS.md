# Engineering Decisions Log

## Format
- **Decision:** What we chose
- **Alternative(s):** What we skipped
- **Why:** What breaks or gets worse with the alternative

---

### 1. Project Setup & Repo Hygiene
- **Decision:** Keep `models/`, `data/`, and `*.db` out of Git via `.gitignore`.
- **Alternative(s):** Commit the trained DistilBERT weights (~250 MB) and dataset CSVs directly into GitHub.
- **Why:** GitHub rejects files over 100 MB, bloats clone times, and mixing code with regenerable artifacts is bad ML engineering hygiene.