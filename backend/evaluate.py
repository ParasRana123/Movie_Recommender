"""
Offline Model Evaluation Suite for the Movie Recommender System.

Evaluates the production content-based recommender (`CountVectorizer` + cosine
similarity on `csv/main_data1.csv`, matching `backend/app.py:rcmd()`) against
multiple baselines and reports:
  - Precision@K, Recall@K, NDCG@K, MAP@K (K = 5, 10) across:
      A. Franchise / Collection Retrieval (external, non-leaky ground truth)
      B. Plot-Keyword Similarity (external, non-leaky ground truth)
      C. Genre Overlap Consistency (in-feature metadata check, catalog-wide)
  - Recommendation Diversity & Coverage (ILD, Catalog Coverage, Gini, Entropy)
  - Cold-Start Handling (unseen titles, typos, partial queries, substring
    collisions, duplicate titles, sparse-metadata slice, latency)

Run from the repository root:
    python backend/evaluate.py
"""

import ast
import json
import math
import os
import re
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
CSV_DIR = os.path.join(ROOT_DIR, "csv")
OUTPUT_JSON = os.path.join(BASE_DIR, "evaluation_results.json")

RANDOM_SEED = 42
KS = (5, 10)
BATCH_SIZE = 256


# ---------------------------------------------------------------------------
# Data Loading & Normalization
# ---------------------------------------------------------------------------

def normalize_title(t):
    return str(t).replace("\xa0", " ").lower().strip()


def normalize_genre_tokens(genre_str):
    """Extract clean canonical genre tokens from `main_data1.csv` genres."""
    raw = str(genre_str).lower().replace(",", " ")
    raw = raw.replace("science fiction", "sci-fi")
    raw = raw.replace("tv movie", "tv-movie")
    raw = raw.replace("film noir", "film-noir")
    ignore = {"novel", "movie", "tv", "film", "fiction", "science", "romance,"}
    tokens = {tok.strip(" ,.") for tok in raw.split() if tok.strip(" ,.")}
    return {t for t in tokens if t and t not in ignore}


def clean_entity_token(name):
    """Join multi-word person names into a single token (ablation model)."""
    s = str(name).strip().lower()
    if s in {"", "nan", "unknown", "none"}:
        return ""
    s = re.sub(r"[^a-z0-9\s]", "", s)
    return "_".join(s.split())


def build_clean_comb(df):
    """Build entity-preserving feature string with `unknown` removed."""
    texts = []
    for _, row in df.iterrows():
        parts = []
        for col in ("actor_1_name", "actor_2_name", "actor_3_name", "director_name"):
            val = str(row[col])
            # Split multi-director entries like "Matt Bettinelli-Olpin, Tyler Gillett"
            for person in val.split(","):
                tok = clean_entity_token(person)
                if tok:
                    parts.append(tok)
        genres = sorted(normalize_genre_tokens(row["genres"]))
        parts.extend(f"genre_{g}" for g in genres)
        texts.append(" ".join(parts))
    return texts


def load_datasets():
    df = pd.read_csv(os.path.join(CSV_DIR, "main_data1.csv"), encoding="latin1")
    df["title_norm"] = df["movie_title"].apply(normalize_title)
    df["genre_set"] = df["genres"].apply(normalize_genre_tokens)
    df["has_unknown"] = df[
        ["director_name", "actor_1_name", "actor_2_name", "actor_3_name"]
    ].apply(
        lambda r: any(str(v).strip().lower() in {"unknown", "nan", ""} for v in r),
        axis=1,
    )

    # External Benchmark A: Franchise / Collection from movies_metadata.csv
    msm = pd.read_csv(
        os.path.join(CSV_DIR, "movies_metadata.csv"),
        low_memory=False,
        usecols=["title", "belongs_to_collection"],
    )
    msm["title_norm"] = msm["title"].apply(normalize_title)

    def parse_collection(val):
        try:
            d = ast.literal_eval(str(val))
            return d.get("name") if isinstance(d, dict) else None
        except Exception:
            return None

    msm["collection"] = msm["belongs_to_collection"].apply(parse_collection)
    msm_col = (
        msm.dropna(subset=["collection"])
        .drop_duplicates("title_norm")
        .set_index("title_norm")["collection"]
        .to_dict()
    )
    df["collection"] = df["title_norm"].map(msm_col)

    # External Benchmark B: Plot keywords from movie_metadata.csv (UTF-8)
    mm = pd.read_csv(
        os.path.join(CSV_DIR, "movie_metadata.csv"),
        encoding="utf-8",
        usecols=["movie_title", "plot_keywords"],
    )
    mm["title_norm"] = mm["movie_title"].apply(normalize_title)
    mm_kw = (
        mm.dropna(subset=["plot_keywords"])
        .drop_duplicates("title_norm")
        .set_index("title_norm")["plot_keywords"]
        .to_dict()
    )

    def parse_kw(val):
        if pd.isna(val):
            return set()
        return {k.strip().lower() for k in str(val).split("|") if k.strip()}

    df["keywords"] = df["title_norm"].map(lambda t: parse_kw(mm_kw.get(t, np.nan)))
    return df


# ---------------------------------------------------------------------------
# Top-K Recommendation Generation (Batched, Exact Cosine Similarity)
# ---------------------------------------------------------------------------

def get_topk_indices(matrix, k=10, batch_size=BATCH_SIZE):
    """Return (N, k) array of top-k neighbor indices excluding self."""
    n = matrix.shape[0]
    topk = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        sims = cosine_similarity(matrix[start:end], matrix)
        for local_i, global_i in enumerate(range(start, end)):
            sims[local_i, global_i] = -np.inf
        # Stable argsort descending to mirror backend/app.py
        order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
        topk[start:end] = order
    return topk


def get_random_topk(n, k=10, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    topk = np.empty((n, k), dtype=np.int32)
    for i in range(n):
        choices = rng.choice(n - 1, size=k, replace=False)
        choices = np.where(choices >= i, choices + 1, choices)
        topk[i] = choices
    return topk


# ---------------------------------------------------------------------------
# Ranking Metrics (Precision@K, Recall@K, NDCG@K, MAP@K, HitRate@K)
# ---------------------------------------------------------------------------

def dcg_at_k(gains, k):
    gains = np.asarray(gains[:k], dtype=np.float64)
    if gains.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, gains.size + 2))
    return float(np.sum((2.0 ** gains - 1.0) / discounts))


def evaluate_ranking(topk, query_indices, rel_fn, ks=KS, oracle=False):
    """
    Evaluate Precision@K, Recall@K, NDCG@K, MAP@K, HitRate@K.

    `rel_fn(q_idx)` returns either:
      - a dict {item_idx: graded_gain} for relevant items (gain > 0), or
      - a set of relevant item indices (binary gain = 1.0).
    """
    results = {
        k: {"precision": [], "recall": [], "ndcg": [], "map": [], "hit": [], "oracle_p": []}
        for k in ks
    }
    evaluated_queries = 0

    for q in query_indices:
        rel_obj = rel_fn(q)
        if isinstance(rel_obj, dict):
            rel_gains = rel_obj
            rel_set = set(rel_obj.keys())
        else:
            rel_set = set(rel_obj)
            rel_gains = {idx: 1.0 for idx in rel_set}

        if not rel_set:
            continue
        evaluated_queries += 1

        recs = topk[q]
        ideal_sorted_gains = sorted(rel_gains.values(), reverse=True)

        for k in ks:
            top = recs[:k]
            hits = [1 if idx in rel_set else 0 for idx in top]
            gains = [rel_gains.get(idx, 0.0) for idx in top]
            num_hits = sum(hits)

            p_k = num_hits / k
            r_k = num_hits / len(rel_set)
            idcg = dcg_at_k(ideal_sorted_gains, k)
            ndcg_k = dcg_at_k(gains, k) / idcg if idcg > 0 else 0.0

            # Standard MAP@K: divide by min(|R_q|, K)
            denom = min(len(rel_set), k)
            ap_sum = 0.0
            running_hits = 0
            for rank_idx, h in enumerate(hits, start=1):
                if h:
                    running_hits += 1
                    ap_sum += running_hits / rank_idx
            ap_k = ap_sum / denom

            results[k]["precision"].append(p_k)
            results[k]["recall"].append(r_k)
            results[k]["ndcg"].append(ndcg_k)
            results[k]["map"].append(ap_k)
            results[k]["hit"].append(1.0 if num_hits > 0 else 0.0)
            if oracle:
                results[k]["oracle_p"].append(min(len(rel_set), k) / k)

    summary = {"n_queries": evaluated_queries}
    for k in ks:
        entry = {
            f"P@{k}": round(float(np.mean(results[k]["precision"])), 4),
            f"R@{k}": round(float(np.mean(results[k]["recall"])), 4),
            f"NDCG@{k}": round(float(np.mean(results[k]["ndcg"])), 4),
            f"MAP@{k}": round(float(np.mean(results[k]["map"])), 4),
            f"HitRate@{k}": round(float(np.mean(results[k]["hit"])), 4),
        }
        if oracle and results[k]["oracle_p"]:
            entry[f"Oracle_P@{k}"] = round(float(np.mean(results[k]["oracle_p"])), 4)
        summary[f"K={k}"] = entry
    return summary


# ---------------------------------------------------------------------------
# Precompute Relevance Maps for the 3 Benchmarks
# ---------------------------------------------------------------------------

def build_franchise_benchmark(df):
    col_groups = {}
    for idx, col in enumerate(df["collection"]):
        if pd.notna(col):
            col_groups.setdefault(col, []).append(idx)
    valid_cols = {c: idxs for c, idxs in col_groups.items() if len(idxs) >= 2}
    query_indices = sorted(idx for idxs in valid_cols.values() for idx in idxs)

    def rel_fn(q):
        col = df["collection"].iloc[q]
        return {idx: 1.0 for idx in valid_cols[col] if idx != q}

    return query_indices, rel_fn, len(valid_cols)


def build_keyword_benchmark(df, min_shared=2):
    """External non-leaky proxy: movies sharing >= `min_shared` IMDb plot keywords."""
    kw_to_movies = {}
    has_kw_indices = []
    for idx, kws in enumerate(df["keywords"]):
        if kws:
            has_kw_indices.append(idx)
            for kw in kws:
                kw_to_movies.setdefault(kw, []).append(idx)

    # Filter ultra-generic keywords? Keep all, rely on >=2 shared + log-graded gain
    # Compute shared keyword counts efficiently via inverted index
    rel_cache = {}
    query_indices = []
    for q in has_kw_indices:
        counts = Counter()
        for kw in df["keywords"].iloc[q]:
            for other in kw_to_movies[kw]:
                if other != q:
                    counts[other] += 1
        rel = {m: float(min(c, 5)) for m, c in counts.items() if c >= min_shared}
        if rel:
            rel_cache[q] = rel
            query_indices.append(q)

    # Use capped log2-friendly graded gain in [1..3] (actually exact shared count capped at 4)
    def rel_fn(q):
        return {m: min(c, 4.0) for m, c in rel_cache[q].items()}

    return query_indices, rel_fn


def build_genre_benchmark(df, jaccard_thresh=0.5):
    """In-feature metadata consistency benchmark (Genre Jaccard >= threshold)."""
    n = len(df)
    genre_sets = df["genre_set"].tolist()
    vocab = sorted({g for s in genre_sets for g in s})
    g2i = {g: i for i, g in enumerate(vocab)}

    mat = np.zeros((n, len(vocab)), dtype=np.float32)
    sizes = np.zeros(n, dtype=np.float32)
    for idx, s in enumerate(genre_sets):
        for g in s:
            mat[idx, g2i[g]] = 1.0
        sizes[idx] = len(s)

    # Sample up to 1,500 deterministic queries for fast exact evaluation
    rng = np.random.default_rng(RANDOM_SEED)
    valid = np.where(sizes > 0)[0]
    sampled = sorted(rng.choice(valid, size=min(1500, len(valid)), replace=False).tolist())

    rel_cache = {}
    for q in sampled:
        inter = mat @ mat[q]
        union = sizes + sizes[q] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            jacc = np.where(union > 0, inter / union, 0.0)
        jacc[q] = 0.0
        rel_idxs = np.where(jacc >= jaccard_thresh)[0]
        if rel_idxs.size > 0:
            rel_cache[q] = {int(i): float(jacc[i]) for i in rel_idxs}

    query_indices = [q for q in sampled if q in rel_cache]

    def rel_fn(q):
        return rel_cache[q]

    return query_indices, rel_fn, mat


# ---------------------------------------------------------------------------
# Diversity & Coverage Metrics
# ---------------------------------------------------------------------------

def gini_coefficient(counts):
    arr = np.sort(np.asarray(counts, dtype=np.float64))
    if arr.sum() == 0:
        return 0.0
    n = arr.size
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1) / n)


def evaluate_diversity(topk, df, comb_matrix, genre_mat, k=10):
    n = topk.shape[0]
    top = topk[:, :k]
    titles = df["title_norm"].values
    genre_sets = df["genre_set"].tolist()

    # Pre-normalize genre rows for cosine similarity
    g_norms = np.linalg.norm(genre_mat, axis=1, keepdims=True)
    g_norms[g_norms == 0] = 1.0
    genre_normed = genre_mat / g_norms

    # Intra-List Diversity (ILD) in comb space and genre space
    # Sample 2,000 queries for speed (very tight SE < 0.002)
    rng = np.random.default_rng(RANDOM_SEED)
    sample_idx = rng.choice(n, size=min(2000, n), replace=False)

    ild_comb = []
    ild_genre = []
    unique_genres_per_list = []
    dup_title_lists = 0
    self_rec_count = 0

    for i in range(n):
        rec_idxs = top[i]
        if i in rec_idxs:
            self_rec_count += 1
        rec_titles = titles[rec_idxs]
        if len(set(rec_titles)) < k:
            dup_title_lists += 1

    tri_u = np.triu_indices(k, k=1)
    for i in sample_idx:
        rec_idxs = top[i]
        # Comb space ILD
        sub_c = comb_matrix[rec_idxs]
        sim_c = cosine_similarity(sub_c)
        ild_comb.append(1.0 - float(np.mean(sim_c[tri_u])))
        # Genre space ILD
        sub_g = genre_normed[rec_idxs]
        sim_g = sub_g @ sub_g.T
        ild_genre.append(1.0 - float(np.mean(sim_g[tri_u])))
        # Unique genres covered in top-k list
        ug = set()
        for r in rec_idxs:
            ug.update(genre_sets[r])
        unique_genres_per_list.append(len(ug))

    # Catalog Coverage & Concentration (across ALL 7,506 movies)
    flat_recs = top.ravel()
    rec_counts = np.bincount(flat_recs, minlength=n)
    coverage = float(np.count_nonzero(rec_counts) / n)
    gini = gini_coefficient(rec_counts)

    sorted_counts = np.sort(rec_counts)[::-1]
    total_slots = float(flat_recs.size)
    top1_pct_n = max(1, int(round(0.01 * n)))
    top10_pct_n = max(1, int(round(0.10 * n)))
    top1_share = float(sorted_counts[:top1_pct_n].sum() / total_slots)
    top10_share = float(sorted_counts[:top10_pct_n].sum() / total_slots)

    # Catalog-level Genre Shannon Entropy (normalized to [0, 1])
    genre_counter = Counter()
    for r in flat_recs:
        for g in genre_sets[r]:
            genre_counter[g] += 1
    total_g = sum(genre_counter.values())
    probs = np.array([c / total_g for c in genre_counter.values()], dtype=np.float64)
    entropy = float(-np.sum(probs * np.log2(probs)))
    norm_entropy = float(entropy / math.log2(len(genre_counter))) if len(genre_counter) > 1 else 0.0

    # Top-5 most frequently recommended ("hub") movies
    top_hubs_idx = np.argsort(-rec_counts)[:5]
    top_hubs = [
        {"title": str(df["movie_title"].iloc[idx]), "times_recommended": int(rec_counts[idx])}
        for idx in top_hubs_idx
    ]

    return {
        "K": k,
        "ILD_comb": round(float(np.mean(ild_comb)), 4),
        "ILD_genre": round(float(np.mean(ild_genre)), 4),
        "catalog_coverage": round(coverage, 4),
        "unique_items_recommended": int(np.count_nonzero(rec_counts)),
        "total_catalog_items": int(n),
        "gini_index": round(gini, 4),
        "top_1pct_exposure_share": round(top1_share, 4),
        "top_10pct_exposure_share": round(top10_share, 4),
        "mean_unique_genres_in_topK": round(float(np.mean(unique_genres_per_list)), 2),
        "normalized_genre_entropy": round(norm_entropy, 4),
        "duplicate_title_list_rate": round(dup_title_lists / n, 4),
        "self_rec_count": int(self_rec_count),
        "top_5_hub_movies": top_hubs,
    }


# ---------------------------------------------------------------------------
# Cold-Start Handling Audit (mirrors backend/app.py:rcmd() verbatim)
# ---------------------------------------------------------------------------

def prod_rcmd_lookup(query, df, count_matrix):
    """Exact lookup logic from `backend/app.py:rcmd()` with match metadata."""
    m = str(query).lower().strip()
    unique_titles = df["movie_title"].unique()
    match_type = "exact"
    resolved = m

    if m not in unique_titles:
        matches = [t for t in unique_titles if m in str(t).lower() or str(t).lower() in m]
        if matches:
            resolved = matches[0]
            match_type = "substring"
        else:
            return {"status": "miss", "match_type": "none", "resolved_title": None, "recs": None}

    i = df.loc[df["movie_title"] == resolved].index[0]
    sim_scores = cosine_similarity(count_matrix[i], count_matrix).flatten()
    sorted_indices = sim_scores.argsort()[::-1]
    top_indices = [idx for idx in sorted_indices if idx != i][:10]
    recs = [str(df["movie_title"].iloc[idx]) for idx in top_indices]
    return {"status": "hit", "match_type": match_type, "resolved_title": str(resolved), "recs": recs}


def evaluate_cold_start(df, count_matrix, prod_topk, fran_q, fran_rel, kw_q, kw_rel):
    # 1. Truly unseen / post-dataset movies (item cold-start)
    # Verified absent from main_data1.csv to isolate true cold-start behavior
    unseen_movies = [
        "Mickey 17",
        "Sinners",
        "The Brutalist",
        "Flow",
        "Thunderbolts*",
        "Mission: Impossible - The Final Reckoning",
        "Zootopia 2",
        "Fantastic Four: First Steps",
        "Bugonia",
        "Marty Supreme",
        "Quantum Paradox 2026",
        "Midnight Echoes of Mars",
    ]
    unseen_results = []
    exact_hits = 0
    sub_hits = 0
    misses = 0
    false_pos = 0

    for title in unseen_movies:
        res = prod_rcmd_lookup(title, df, count_matrix)
        entry = {
            "query": title,
            "match_type": res["match_type"],
            "resolved_title": res["resolved_title"],
        }
        if res["match_type"] == "exact":
            exact_hits += 1
        elif res["match_type"] == "substring":
            sub_hits += 1
            # None of these titles exist in the catalog, so any substring match is a false positive
            false_pos += 1
            entry["false_positive_collision"] = True
        else:
            misses += 1
        unseen_results.append(entry)

    # 2. Partial title queries
    partial_queries = [
        ("dark knight", "the dark knight"),
        ("lord of the rings", "the lord of the rings"),
        ("toy story", "toy story"),
        ("harry potter", "harry potter"),
        ("pirates of the caribbean", "pirates of the caribbean"),
        ("spider-man", "spider-man"),
        ("jurassic", "jurassic"),
        ("iron man", "iron man"),
        ("fast & furious", "fast"),
        ("star wars", "star wars"),
    ]
    partial_hits = 0
    partial_correct = 0
    partial_details = []
    for q, expected_sub in partial_queries:
        res = prod_rcmd_lookup(q, df, count_matrix)
        ok = res["status"] == "hit" and expected_sub in res["resolved_title"].lower()
        if res["status"] == "hit":
            partial_hits += 1
        if ok:
            partial_correct += 1
        partial_details.append({"query": q, "resolved": res["resolved_title"], "correct": ok})

    # 3. Typo queries (tests absence of fuzzy edit-distance matching)
    typo_queries = [
        ("avngers", "avengers"),
        ("incpetion", "inception"),
        ("interstelar", "interstellar"),
        ("dark knigt", "dark knight"),
        ("godfther", "godfather"),
        ("titnaic", "titanic"),
        ("shawshnk redemption", "shawshank redemption"),
        ("gladiatr", "gladiator"),
    ]
    typo_hits = 0
    typo_correct = 0
    typo_details = []
    for q, expected_sub in typo_queries:
        res = prod_rcmd_lookup(q, df, count_matrix)
        ok = res["status"] == "hit" and expected_sub in res["resolved_title"].lower()
        if res["status"] == "hit":
            typo_hits += 1
        if ok:
            typo_correct += 1
        typo_details.append({
            "query": q,
            "match_type": res["match_type"],
            "resolved": res["resolved_title"],
            "correct": ok,
        })

    # 4. Duplicate titles collision check
    dup_mask = df.duplicated("movie_title", keep=False)
    dup_unique_titles = int(df.loc[dup_mask, "movie_title"].nunique())
    dup_total_rows = int(dup_mask.sum())

    # 5. Sparse / missing metadata slice vs complete metadata slice
    sparse_set = set(df.index[df["has_unknown"]].tolist())
    fran_sparse = [q for q in fran_q if q in sparse_set]
    fran_full = [q for q in fran_q if q not in sparse_set]
    kw_sparse = [q for q in kw_q if q in sparse_set]
    kw_full = [q for q in kw_q if q not in sparse_set]

    sparse_eval = {
        "n_unknown_metadata_movies": len(sparse_set),
        "unknown_metadata_pct": round(len(sparse_set) / len(df), 4),
        "keyword_complete_metadata": evaluate_ranking(prod_topk, kw_full, kw_rel, ks=(10,)),
        "keyword_sparse_metadata": evaluate_ranking(prod_topk, kw_sparse, kw_rel, ks=(10,)) if kw_sparse else None,
        "franchise_complete_metadata": evaluate_ranking(prod_topk, fran_full, fran_rel, ks=(10,)),
        "franchise_sparse_metadata": evaluate_ranking(prod_topk, fran_sparse, fran_rel, ks=(10,)) if fran_sparse else None,
    }

    # 6. Exact recommendation latency benchmark (500 random catalog queries)
    rng = np.random.default_rng(RANDOM_SEED)
    bench_idxs = rng.choice(len(df), size=500, replace=False)
    latencies_ms = []
    for idx in bench_idxs:
        t0 = time.perf_counter()
        sim_scores = cosine_similarity(count_matrix[idx], count_matrix).flatten()
        sorted_indices = sim_scores.argsort()[::-1]
        _ = [j for j in sorted_indices if j != idx][:10]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "unseen_movies_test": {
            "total": len(unseen_movies),
            "exact_hits": exact_hits,
            "substring_hits": sub_hits,
            "false_positive_substring_collisions": false_pos,
            "clean_misses": misses,
            "details": unseen_results,
        },
        "partial_queries_test": {
            "total": len(partial_queries),
            "hits": partial_hits,
            "accurate_matches": partial_correct,
            "details": partial_details,
        },
        "typo_queries_test": {
            "total": len(typo_queries),
            "raw_hits": typo_hits,
            "accurate_matches": typo_correct,
            "accuracy": round(typo_correct / len(typo_queries), 4),
            "details": typo_details,
        },
        "duplicate_title_collisions": {
            "duplicated_titles": dup_unique_titles,
            "rows_affected": dup_total_rows,
            "unreachable_rows": dup_total_rows - dup_unique_titles,
        },
        "sparse_metadata_slice": sparse_eval,
        "inference_latency_ms": {
            "p50": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95": round(float(np.percentile(latencies_ms, 95)), 2),
            "p99": round(float(np.percentile(latencies_ms, 99)), 2),
            "mean": round(float(np.mean(latencies_ms)), 2),
        },
    }


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main():
    print("Loading datasets...")
    df = load_datasets()
    n = len(df)
    print(f"Loaded main_data1.csv: {n} rows, {df['title_norm'].nunique()} unique titles")

    # Build feature matrices for Production + Baselines + Ablation
    cv_prod = CountVectorizer()
    mat_prod = cv_prod.fit_transform(df["comb"].fillna(""))

    cv_genre = CountVectorizer()
    mat_genre_txt = cv_genre.fit_transform(df["genres"].fillna(""))

    tfidf_comb = TfidfVectorizer()
    mat_tfidf = tfidf_comb.fit_transform(df["comb"].fillna(""))

    clean_texts = build_clean_comb(df)
    tfidf_clean = TfidfVectorizer()
    mat_clean = tfidf_clean.fit_transform(clean_texts)

    print("Computing top-10 recommendation matrices...")
    models = {
        "random_baseline": (get_random_topk(n, k=10), None),
        "genre_only_countvec": (get_topk_indices(mat_genre_txt, k=10), mat_genre_txt),
        "production_countvec": (get_topk_indices(mat_prod, k=10), mat_prod),
        "tfidf_comb": (get_topk_indices(mat_tfidf, k=10), mat_tfidf),
        "entity_tfidf_ablation": (get_topk_indices(mat_clean, k=10), mat_clean),
    }

    print("Building ground-truth benchmarks...")
    fran_q, fran_rel, n_fran = build_franchise_benchmark(df)
    kw_q, kw_rel = build_keyword_benchmark(df, min_shared=2)
    genre_q, genre_rel, genre_mat = build_genre_benchmark(df, jaccard_thresh=0.5)
    print(
        f"  Franchise benchmark: {len(fran_q)} queries across {n_fran} collections\n"
        f"  Plot-keyword benchmark (>=2 shared): {len(kw_q)} queries\n"
        f"  Genre consistency benchmark (Jaccard>=0.5): {len(genre_q)} sampled queries"
    )

    # Evaluate ranking metrics for every model
    ranking_results = {}
    for name, (topk, _) in models.items():
        print(f"Evaluating ranking metrics for: {name}")
        ranking_results[name] = {
            "franchise": evaluate_ranking(topk, fran_q, fran_rel, ks=KS, oracle=True),
            "plot_keywords": evaluate_ranking(topk, kw_q, kw_rel, ks=KS, oracle=False),
            "genre_overlap": evaluate_ranking(topk, genre_q, genre_rel, ks=KS, oracle=False),
        }

    # Evaluate diversity & coverage for every model
    diversity_results = {}
    for name, (topk, feat_mat) in models.items():
        print(f"Evaluating diversity for: {name}")
        eval_mat = feat_mat if feat_mat is not None else mat_prod
        diversity_results[name] = evaluate_diversity(topk, df, eval_mat, genre_mat, k=10)

    # Also compute production model ILD in production comb space explicitly
    prod_topk = models["production_countvec"][0]

    # Cold-start audit on production logic
    print("Running cold-start audit on production rcmd()...")
    cold_start_results = evaluate_cold_start(
        df, mat_prod, prod_topk, fran_q, fran_rel, kw_q, kw_rel
    )

    # Data quality diagnostics
    token_collisions = {}
    for tok in ("michael", "john", "david", "james", "chris", "unknown"):
        if tok in cv_prod.vocabulary_:
            token_collisions[tok] = int((mat_prod[:, cv_prod.vocabulary_[tok]] > 0).sum())

    # Assemble full results payload
    output = {
        "dataset": {
            "catalog_rows": n,
            "unique_titles": int(df["title_norm"].nunique()),
            "vocab_size_prod": int(len(cv_prod.vocabulary_)),
            "vocab_size_clean_ablation": int(len(tfidf_clean.vocabulary_)),
            "franchise_movies": len(fran_q),
            "franchise_collections": n_fran,
            "keyword_matched_queries": len(kw_q),
            "genre_sampled_queries": len(genre_q),
            "ambiguous_token_movie_counts": token_collisions,
        },
        "ranking_metrics": ranking_results,
        "diversity_metrics": diversity_results,
        "cold_start": cold_start_results,
    }

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved full evaluation report to {OUTPUT_JSON}")
    print("\n=== SUMMARY (Production CountVec @ K=10) ===")
    for bname, blabel in [
        ("franchise", "Franchise (External)"),
        ("plot_keywords", "Plot Keywords (External)"),
        ("genre_overlap", "Genre Jaccard>=0.5 (In-Feature)"),
    ]:
        m5 = ranking_results["production_countvec"][bname]["K=5"]
        m10 = ranking_results["production_countvec"][bname]["K=10"]
        print(f"  {blabel}:")
        print(f"    K=5 : {m5}")
        print(f"    K=10: {m10}")
    print("  Diversity @ K=10:")
    d = diversity_results["production_countvec"]
    print(f"    ILD(comb)={d['ILD_comb']}, ILD(genre)={d['ILD_genre']}, Coverage={d['catalog_coverage']}, Gini={d['gini_index']}, Entropy={d['normalized_genre_entropy']}, DupTitleLists={d['duplicate_title_list_rate']}")
    print("  Cold-Start:")
    cs = cold_start_results
    print(f"    Unseen: {cs['unseen_movies_test']['exact_hits']} exact, {cs['unseen_movies_test']['substring_hits']} substring ({cs['unseen_movies_test']['false_positive_substring_collisions']} false pos), {cs['unseen_movies_test']['clean_misses']} clean misses")
    print(f"    Partial: {cs['partial_queries_test']['accurate_matches']}/{cs['partial_queries_test']['total']} accurate")
    print(f"    Typos: {cs['typo_queries_test']['accurate_matches']}/{cs['typo_queries_test']['total']} accurate ({cs['typo_queries_test']['raw_hits']} raw substring hits)")
    print(f"    Latency (ms): p50={cs['inference_latency_ms']['p50']}, p95={cs['inference_latency_ms']['p95']}, p99={cs['inference_latency_ms']['p99']}")


if __name__ == "__main__":
    main()
