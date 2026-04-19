# L18 — Recommender systems (content-based + collaborative filtering)

**Repository:** [https://github.com/ahmedali05252001/recommenderSystem](https://github.com/ahmedali05252001/recommenderSystem)

Ky hands-on përmbush kërkesën **“i njëjti dataset, dy qasje”**:

- **Content-based filtering:** ndërton **vektorë artikulli** nga **metadata** (zanret binare nga `u.item` + **vit** nga `release_date`) dhe **profile përdoruesi** nga filmat me vlerësim të lartë.
- **Collaborative filtering:** përdor **vetëm historinë e vlerësimeve** për të ndërtuar një matricë **përdorues × film** dhe zbaton **user–user** dhe **item–item** neighborhood CF me **cosine similarity** mbi vlerësimet e **qendruara** (mean-centering për çdo përdorues).

This is a **teaching-grade** recommender lab (not a production recommender service).

---

## Dataset (real, single dataset for both parts)

- **MovieLens 100K** (GroupLens): [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/)
- **Download in notebook:** `https://files.grouplens.org/datasets/movielens/ml-100k.zip` → extracts `u.data` + `u.item` under `data/ml-100k/`.
- **Why one dataset fits both tasks:** it contains both **item metadata** (genres/year in `u.item`) and **dense enough rating logs** (`u.data`) for neighborhood CF after a controlled subsample.

---

## What the notebook contains

File: `notebooks/l18_recommender_movielens.ipynb`

1. **Download + load** MovieLens 100K (`u.data`, `u.item`).
2. **Subsample** active users/movies (speed + denser neighborhoods).
3. **Content-based**
   - Item features: **19 genre indicators + `year_zscore`**.
   - User profile: mesatarja e vektorëve të filmave me `rating ≥ LIKE_THRESHOLD`.
   - Recommendations: **cosine similarity** midis profilit dhe filmave të pa-shikuara.
4. **Collaborative filtering (metadata-free inside CF)**
   - Pivot rating matrix, mean-center rows, **cosine** user–user + item–item similarities.
   - Neighborhood prediction + **blended ranking** (`0.5` user–user + `0.5` item–item) for demo recommendations.
5. **Evaluation:** **holdout RMSE** by masking random observed ratings, rebuilding similarities on the masked training matrix, and predicting the held-out values (coarse but honest lab metric).
6. **Discussion prompts** for GitHub/report (cold start, sparsity, filter bubbles).

---

## Tools & pinned dependencies

```bash
python -m pip install -r requirements.txt
```

| Package | Version | Role |
|---------|---------|------|
| **pandas** / **numpy** | 2.2.3 / 2.1.3 | tables, linear algebra |
| **scipy** | 1.14.1 | installed as a common scientific stack dependency |
| **scikit-learn** | 1.5.2 | `cosine_similarity` |
| **matplotlib** / **seaborn** | 3.9.2 / 0.13.2 | plots (optional extensions) |
| **ipykernel** / **notebook** | 6.29.5 / 7.2.2 | run `.ipynb` |

---

## Local quickstart

```bash
cd recommender_system
python -m venv .venv
.\.venv\Scripts\activate          # Windows PowerShell
python -m pip install -r requirements.txt
```

Open `notebooks/l18_recommender_movielens.ipynb` and run **Run All**.

**First run** downloads `ml-100k.zip` (~4–5 MB). `data/` is gitignored except you can keep the zip locally.

---

## Repository layout

```
notebooks/l18_recommender_movielens.ipynb
requirements.txt
.gitignore
tools/build_notebook.py          # regenerates the notebook JSON (optional)
```

---

## License / attribution

Educational / coursework. Cite **GroupLens / MovieLens** and respect their usage terms: [https://grouplens.org/datasets/movielens/100k/](https://grouplens.org/datasets/movielens/100k/).
