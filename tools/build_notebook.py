"""Emit notebooks/l18_recommender_movielens.ipynb."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "l18_recommender_movielens.ipynb"
OUT.parent.mkdir(parents=True, exist_ok=True)


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in text.split("\n")]}


def code(text: str) -> dict:
    lines = text.split("\n")
    src = [line + "\n" for line in lines[:-1]] + ([lines[-1] + "\n"] if lines else [])
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}


cells = [
    md(
        "# L18 — Recommender systems: content-based vs collaborative filtering\n\n"
        "**Dataset:** [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) (GroupLens). "
        "The notebook downloads **`ml-100k.zip`** (official mirror) and reads **`u.data`** + **`u.item`**.\n\n"
        "**Part A — Content-based filtering:** item vectors from **19 genre flags + release year** (movie analog of book metadata) "
        "and **user profiles** from movies rated **≥ LIKE_THRESHOLD**.\n\n"
        "**Part B — Collaborative filtering:** **only** the user–movie **rating matrix** (no metadata in the CF formulas) with "
        "**user–user** and **item–item** neighborhood CF (cosine similarity on **centered** ratings).\n\n"
        "**Note:** we subsample dense-enough users/movies for laptop runtime.\n"
    ),
    code(
        "from __future__ import annotations\n\n"
        "import urllib.request\n"
        "import zipfile\n\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n"
        "import seaborn as sns\n"
        "from pathlib import Path\n"
        "from sklearn.metrics.pairwise import cosine_similarity\n\n"
        "sns.set_theme(style=\"whitegrid\", context=\"talk\")\n"
        "plt.rcParams[\"figure.figsize\"] = (10, 5)\n\n"
        "DATA = Path(\"data\")\n"
        "DATA.mkdir(parents=True, exist_ok=True)\n"
        "ZIP_URL = \"https://files.grouplens.org/datasets/movielens/ml-100k.zip\"\n"
        "zip_path = DATA / \"ml-100k.zip\"\n"
        "extract_dir = DATA / \"ml-100k\"\n\n"
        "if not extract_dir.joinpath(\"u.data\").exists():\n"
        "    if not zip_path.exists():\n"
        "        print(\"Downloading\", ZIP_URL)\n"
        "        urllib.request.urlretrieve(ZIP_URL, zip_path)\n"
        "    with zipfile.ZipFile(zip_path, \"r\") as zf:\n"
        "        zf.extractall(DATA)\n\n"
        "ratings = pd.read_csv(\n"
        "    extract_dir / \"u.data\",\n"
        "    sep=r\"\\s+\",\n"
        "    header=None,\n"
        "    names=[\"userId\", \"movieId\", \"rating\", \"timestamp\"],\n"
        "    engine=\"python\",\n"
        ")\n\n"
        "genre_cols = [\n"
        "    \"unknown\",\n"
        "    \"Action\",\n"
        "    \"Adventure\",\n"
        "    \"Animation\",\n"
        "    \"Childrens\",\n"
        "    \"Comedy\",\n"
        "    \"Crime\",\n"
        "    \"Documentary\",\n"
        "    \"Drama\",\n"
        "    \"Fantasy\",\n"
        "    \"FilmNoir\",\n"
        "    \"Horror\",\n"
        "    \"Musical\",\n"
        "    \"Mystery\",\n"
        "    \"Romance\",\n"
        "    \"SciFi\",\n"
        "    \"Thriller\",\n"
        "    \"War\",\n"
        "    \"Western\",\n"
        "]\n\n"
        "usecols = list(range(24))\n"
        "movies = pd.read_csv(\n"
        "    extract_dir / \"u.item\",\n"
        "    sep=\"|\",\n"
        "    header=None,\n"
        "    names=[\"movieId\", \"title\", \"release_date\", \"video_release_date\", \"imdb_url\"] + genre_cols,\n"
        "    usecols=usecols,\n"
        "    encoding=\"latin-1\",\n"
        "    engine=\"python\",\n"
        ")\n\n"
        "movies[\"genres\"] = movies.apply(\n"
        "    lambda r: \"|\".join([g for g in genre_cols if int(r[g]) == 1]), axis=1\n"
        ")\n\n"
        "print(\"movies:\", movies.shape, \"ratings:\", ratings.shape)\n"
        "display(movies.head(2))\n"
        "display(ratings.head(2))"
    ),
    md("## 1) Subsample (speed) + basic hygiene"),
    code(
        "MIN_RATINGS_PER_USER = 35\n"
        "MIN_RATINGS_PER_MOVIE = 8\n"
        "MAX_USERS = 300\n\n"
        "user_counts = ratings[\"userId\"].value_counts()\n"
        "users_keep = user_counts[user_counts >= MIN_RATINGS_PER_USER].head(MAX_USERS).index\n"
        "ratings_s = ratings[ratings[\"userId\"].isin(users_keep)].copy()\n\n"
        "movie_counts = ratings_s[\"movieId\"].value_counts()\n"
        "movies_keep = movie_counts[movie_counts >= MIN_RATINGS_PER_MOVIE].index\n"
        "ratings_s = ratings_s[ratings_s[\"movieId\"].isin(movies_keep)].copy()\n\n"
        "movies_s = movies[movies[\"movieId\"].isin(ratings_s[\"movieId\"].unique())].copy()\n\n"
        "print(\"After subsampling:\", ratings_s.shape, \"users:\", ratings_s[\"userId\"].nunique(), \"movies:\", ratings_s[\"movieId\"].nunique())"
    ),
    md(
        "## 2) Content-based item features (genres + year)\n\n"
        "For books you might use author/publisher/year; here we use **genre flags** from `u.item` plus **year** parsed from `release_date`.\n"
    ),
    code(
        "movies_s[\"year\"] = pd.to_datetime(movies_s[\"release_date\"], format=\"%d-%b-%Y\", errors=\"coerce\").dt.year\n"
        "year_z = (movies_s[\"year\"] - movies_s[\"year\"].mean()) / (movies_s[\"year\"].std() + 1e-9)\n"
        "genre_mat = movies_s[genre_cols].astype(int)\n"
        "item_features = pd.concat([genre_mat.reset_index(drop=True), year_z.rename(\"year_zscore\").reset_index(drop=True)], axis=1)\n"
        "item_features.index = movies_s[\"movieId\"].values\n"
        "item_features = item_features.loc[~item_features.index.duplicated(keep=\"first\")]\n\n"
        "print(\"Item feature dim:\", item_features.shape[1])\n"
        "item_features.head(3)"
    ),
    md("## 3) Content-based user profiles from preferences"),
    code(
        "LIKE_THRESHOLD = 4.0\n\n"
        "liked = ratings_s[ratings_s[\"rating\"] >= LIKE_THRESHOLD].copy()\n"
        "liked = liked.merge(item_features, left_on=\"movieId\", right_index=True, how=\"inner\")\n\n"
        "feat_cols = list(item_features.columns)\n"
        "user_profiles = liked.groupby(\"userId\")[feat_cols].mean()\n\n"
        "print(\"Users with a profile:\", user_profiles.shape[0])\n"
        "user_profiles.head(3)"
    ),
    code(
        "def cos_vec(a: np.ndarray, b: np.ndarray) -> float:\n"
        "    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12\n"
        "    return float(np.dot(a, b) / denom)\n\n\n"
        "def recommend_content(user_id: int, top_k: int = 8) -> pd.DataFrame:\n"
        "    if user_id not in user_profiles.index:\n"
        "        raise KeyError(\"User has no profile (not enough liked movies).\")\n"
        "    prof = user_profiles.loc[user_id].to_numpy(dtype=float)\n"
        "    seen = set(ratings_s.loc[ratings_s[\"userId\"] == user_id, \"movieId\"])\n"
        "    rows = []\n"
        "    for mid, vec in item_features.iterrows():\n"
        "        if mid in seen:\n"
        "            continue\n"
        "        v = vec.to_numpy(dtype=float)\n"
        "        rows.append((mid, cos_vec(prof, v)))\n"
        "    rows.sort(key=lambda t: t[1], reverse=True)\n"
        "    top = rows[:top_k]\n"
        "    out = pd.DataFrame(top, columns=[\"movieId\", \"content_score\"])\n"
        "    out = out.merge(movies_s[[\"movieId\", \"title\", \"genres\"]], on=\"movieId\", how=\"left\")\n"
        "    return out\n\n\n"
        "DEMO_USER = int(user_profiles.index[0])\n"
        "print(\"Demo user:\", DEMO_USER)\n"
        "display(recommend_content(DEMO_USER))"
    ),
    md(
        "## 4) Collaborative filtering — rating matrix only\n\n"
        "We build a **user × movie** matrix from `ratings_s` only (IDs + ratings). No metadata is used inside CF predictions.\n"
    ),
    code(
        "pivot = ratings_s.pivot_table(index=\"userId\", columns=\"movieId\", values=\"rating\", aggfunc=\"mean\")\n"
        "user_ids = pivot.index.to_numpy()\n"
        "movie_ids = pivot.columns.to_numpy()\n"
        "R = pivot.to_numpy(dtype=float)\n"
        "O = ~np.isnan(R)\n"
        "user_cnt = O.sum(axis=1)\n"
        "user_sum = np.nansum(R, axis=1)\n"
        "user_mean = user_sum / np.maximum(user_cnt, 1)\n\n"
        "R_center = R - user_mean[:, None]\n"
        "R_center[~O] = 0.0\n\n"
        "sim_u = cosine_similarity(R_center)\n"
        "np.fill_diagonal(sim_u, 0.0)\n\n"
        "sim_i = cosine_similarity(R_center.T)\n"
        "np.fill_diagonal(sim_i, 0.0)\n\n"
        "movie_id_to_col = {int(mid): j for j, mid in enumerate(movie_ids)}\n"
        "user_id_to_row = {int(uid): i for i, uid in enumerate(user_ids)}"
    ),
    code(
        "def predict_user_user(user_id: int, movie_id: int, k: int = 35) -> float:\n"
        "    u = user_id_to_row[user_id]\n"
        "    j = movie_id_to_col[movie_id]\n"
        "    cand = np.where(O[:, j])[0]\n"
        "    cand = cand[cand != u]\n"
        "    if cand.size == 0:\n"
        "        return float(user_mean[u])\n"
        "    w = sim_u[u, cand]\n"
        "    top = np.argsort(-w)[:k]\n"
        "    sel = cand[top]\n"
        "    ww = w[top]\n"
        "    num = float(np.sum(ww * (R[sel, j] - user_mean[sel])))\n"
        "    den = float(np.sum(np.abs(ww)) + 1e-9)\n"
        "    return float(user_mean[u] + num / den)\n\n\n"
        "def predict_item_item(user_id: int, movie_id: int, k: int = 35) -> float:\n"
        "    u = user_id_to_row[user_id]\n"
        "    j = movie_id_to_col[movie_id]\n"
        "    cand = np.where(O[u])[0]\n"
        "    cand = cand[cand != j]\n"
        "    if cand.size == 0:\n"
        "        return float(user_mean[u])\n"
        "    w = sim_i[j, cand]\n"
        "    top = np.argsort(-w)[:k]\n"
        "    sel = cand[top]\n"
        "    ww = w[top]\n"
        "    num = float(np.sum(ww * (R[u, sel] - user_mean[u])))\n"
        "    den = float(np.sum(np.abs(ww)) + 1e-9)\n"
        "    return float(user_mean[u] + num / den)\n\n\n"
        "def recommend_cf(user_id: int, top_k: int = 8, k_neighbors: int = 35) -> pd.DataFrame:\n"
        "    u = user_id_to_row[user_id]\n"
        "    unseen = np.where(~O[u])[0]\n"
        "    if unseen.size == 0:\n"
        "        return pd.DataFrame(columns=[\"movieId\", \"pred_user_user\", \"pred_item_item\"])\n"
        "    mids = movie_ids[unseen]\n"
        "    preds_uu = []\n"
        "    preds_ii = []\n"
        "    for j in unseen:\n"
        "        mid = int(movie_ids[j])\n"
        "        preds_uu.append(predict_user_user(user_id, mid, k=k_neighbors))\n"
        "        preds_ii.append(predict_item_item(user_id, mid, k=k_neighbors))\n"
        "    out = pd.DataFrame({\"movieId\": mids, \"pred_user_user\": preds_uu, \"pred_item_item\": preds_ii})\n"
        "    out[\"blend\"] = 0.5 * out[\"pred_user_user\"] + 0.5 * out[\"pred_item_item\"]\n"
        "    out = out.sort_values(\"blend\", ascending=False).head(top_k)\n"
        "    return out.merge(movies_s[[\"movieId\", \"title\", \"genres\"]], on=\"movieId\", how=\"left\")\n\n\n"
        "display(recommend_cf(DEMO_USER))"
    ),
    md(
        "## 5) Holdout RMSE on ratings (masked training matrix)\n\n"
        "We randomly hide a subset of observed ratings, rebuild similarities on the masked matrix, predict held-out values, "
        "and report RMSE for **user–user** vs **item–item**.\n"
    ),
    code(
        "rng = np.random.default_rng(7)\n"
        "obs = list(zip(*np.where(O)))\n"
        "rng.shuffle(obs)\n"
        "hold_n = min(400, max(50, len(obs) // 15))\n"
        "hold = obs[:hold_n]\n"
        "train_mask = O.copy()\n"
        "for i, j in hold:\n"
        "    train_mask[i, j] = False\n\n"
        "R_tr = R.copy()\n"
        "R_tr[~train_mask] = np.nan\n"
        "user_cnt_tr = train_mask.sum(axis=1)\n"
        "user_sum_tr = np.nansum(R_tr, axis=1)\n"
        "user_mean_tr = user_sum_tr / np.maximum(user_cnt_tr, 1)\n"
        "R_center_tr = R_tr - user_mean_tr[:, None]\n"
        "R_center_tr[~train_mask] = 0.0\n"
        "sim_u_tr = cosine_similarity(R_center_tr)\n"
        "np.fill_diagonal(sim_u_tr, 0.0)\n"
        "sim_i_tr = cosine_similarity(R_center_tr.T)\n"
        "np.fill_diagonal(sim_i_tr, 0.0)\n\n"
        "sim_u_old, sim_i_old, user_mean_old, O_old = sim_u, sim_i, user_mean, O\n"
        "sim_u, sim_i, user_mean, O = sim_u_tr, sim_i_tr, user_mean_tr, train_mask\n\n"
        "errs_uu = []\n"
        "errs_ii = []\n"
        "for i, j in hold:\n"
        "    uid = int(user_ids[i])\n"
        "    mid = int(movie_ids[j])\n"
        "    true = float(R[i, j])\n"
        "    errs_uu.append((true - predict_user_user(uid, mid)) ** 2)\n"
        "    errs_ii.append((true - predict_item_item(uid, mid)) ** 2)\n\n"
        "sim_u, sim_i, user_mean, O = sim_u_old, sim_i_old, user_mean_old, O_old\n\n"
        "print(\"Holdout RMSE user-user:\", float(np.sqrt(np.mean(errs_uu))))\n"
        "print(\"Holdout RMSE item-item:\", float(np.sqrt(np.mean(errs_ii))))"
    ),
    md(
        "## 6) Discussion (GitHub report / slides)\n\n"
        "- **Content-based:** good when you have **metadata** and need **cold-start** for new items (still needs enough user history to build a profile).\n"
        "- **CF:** leverages **collective ratings**; struggles with **sparsity**, **cold users/items**, and popularity bias.\n"
        "- **User–user vs item–item:** user–user can be noisy for users with eccentric tastes; item–item can be more stable when item neighborhoods are dense.\n"
        "- **Ethics:** recommender systems can create **filter bubbles** and **manipulation** risks; this lab is educational only.\n"
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print("Wrote", OUT)
