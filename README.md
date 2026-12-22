# Movie Recommendation System (React + Flask)

A machine-learning and NLP-powered Movie Recommendation web application with a modern React SPA frontend and a high-performance Flask REST API backend.

-  **Live Website**: [https://movierecommender-navy.vercel.app/](https://movierecommender-navy.vercel.app/)
-  **Demo Video**: [https://res.cloudinary.com/d3ukbssg/video/upload/v1787560286/movie_recom_record.mp4](https://res.cloudinary.com/d3ukbssg/video/upload/v1787560286/movie_recom_record.mp4)

---

## Architecture Overview

```
Movie_Recommender/
├── csv/                        # All datasets (main_data.csv, main_data1.csv, action.csv, etc.)
├── ipynb/                      # All Jupyter Notebooks for data preprocessing & NLP training
├── backend/
│   ├── app.py                  # Flask REST API server (CORS enabled)
│   ├── evaluate.py             # Offline evaluation suite (ranking, diversity, cold-start)
│   ├── evaluation_results.json # Latest reproducible evaluation report
│   ├── requirements.txt        # Backend dependencies (Flask, pandas, scikit-learn, etc.)
│   └── models/                 # Active ML & NLP models (nlp_model2.pkl, transform1.pkl)
│
└── frontend/
    ├── package.json            # React & Vite dependencies
    ├── vite.config.js          # Vite config with backend proxy
    ├── public/images/          # High-resolution genre banners and SVG icons
    └── src/
        ├── api/                # Axios/Fetch API client
        ├── context/            # Global Theme (Dark/Light) & Watchlist state
        ├── data/               # Centralized genre metadata & instant suggestions
        ├── components/         # Navbar (autocomplete), MovieCard, RecommendationView, Loader, Toast
        ├── pages/              # HomePage, MovieDetailsPage, ActorPage, WatchlistPage, GenresPage, GenreDetailPage
        └── styles/             # Exact styled CSS with Light and Dark mode
```

---

## How to Run Locally

### 1. Start the Flask Backend
Open a terminal in the project root or `backend/` directory:
```bash
python main.py
# or
cd backend && python app.py
```
*The API will start at `http://127.0.0.1:5000`*

### 2. Start the React Frontend
Open another terminal in the `frontend/` directory:
```bash
cd frontend
npm install
npm run dev
```
*The React app will open at `http://localhost:5173`*

---

## Features
- **Universal Live Autocomplete**: As you type in the search bar on any page (e.g. *avengers*), matched movie titles appear instantly in the dropdown with matched characters highlighted.
- **Content-Based Recommendations**: Machine Learning cosine similarity engine generates 10 relevant movie recommendations.
- **NLP Sentiment Analysis**: Audience reviews are classified into *Positive* or *Critical* with probability confidence scores.
- **Trailers & Direct Streaming**: YouTube trailer/teaser players and direct click-to-watch redirection on streaming services (Netflix, Prime, Disney+ Hotstar, Apple TV, JioCinema, etc.).
- **Dark & Light Mode**: Seamless theme toggle in navbar with state persistence.
- **Global Watchlist**: Saved movies persist across sessions in `localStorage`.
- **Dynamic Genre Hub**: 11 cinematic genres handled by a single optimized, reusable React component.
- **Actor Filmographies**: Deep-dive into actor biographies and top movie credits.

---

## Model Evaluation

The production recommender is a **stateless, content-based engine** (`CountVectorizer` + cosine similarity over `comb = actor_1 + actor_2 + actor_3 + director + genres` in `csv/main_data1.csv`: **7,506 rows / 7,421 unique titles / 12,366 vocabulary tokens**).

Because this repository has no user–item rating matrix or click logs, offline ranking evaluation is performed against **two independent, non-leaky external ground-truth signals** plus **one in-feature metadata-consistency check**, compared against baselines.

Reproduce all numbers from the project root:
```bash
python backend/evaluate.py
```
Full raw output is saved in [`backend/evaluation_results.json`](backend/evaluation_results.json).

### Evaluation Benchmarks
| Benchmark | Source | Queries | Relevance Definition | Leakage Status |
| :--- | :--- | ---: | :--- | :--- |
| **A. Franchise / Collection Retrieval** | `belongs_to_collection` (`csv/movies_metadata.csv`) | 723 (256 collections) | Other movies in the same franchise | **Independent (non-leaky)** |
| **B. Plot-Keyword Similarity** | `plot_keywords` (`csv/movie_metadata.csv`) | 2,476 | ≥ 2 shared IMDb plot keywords (graded gain up to 4 for NDCG) | **Independent (non-leaky)** |
| **C. Genre Overlap Consistency** | `genres` (`csv/main_data1.csv`) | 1,500 (sampled) | Genre Jaccard similarity ≥ 0.5 (graded gain = Jaccard) | In-feature consistency check |

---

### 1. Ranking Metrics (Precision@K, Recall@K, NDCG@K, MAP@K)

#### A. Franchise / Collection Retrieval — External Ground Truth (`n = 723`)
> *Note on Precision@K:* Many franchises only have 2–3 entries in the catalog, so even a **perfect Oracle** achieves `P@5 = 0.4495` and `P@10 = 0.2467`.

| Model | P@5 | R@5 | NDCG@5 | MAP@5 | HitRate@5 | P@10 | R@10 | NDCG@10 | MAP@10 | HitRate@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Baseline | 0.0006 | 0.0001 | 0.0004 | 0.0002 | 0.0014 | 0.0003 | 0.0001 | 0.0002 | 0.0001 | 0.0014 |
| Genre-Only CountVec | 0.0863 | 0.1862 | 0.1609 | 0.1246 | 0.2946 | 0.0639 | 0.2647 | 0.1888 | 0.1351 | 0.3983 |
| **Production (`CountVectorizer`)** | **0.2617** | **0.5812** | **0.5742** | **0.5253** | **0.7248** | **0.1491** | **0.6278** | **0.5868** | **0.5299** | **0.7593** |
| TF-IDF (`comb`) | 0.2141 | 0.4832 | 0.4728 | 0.4245 | 0.6376 | 0.1303 | 0.5478 | 0.4965 | 0.4370 | 0.6902 |
| Entity-Preserving TF-IDF (ablation) | 0.2357 | 0.5227 | 0.5171 | 0.4685 | 0.6777 | 0.1407 | 0.5854 | 0.5380 | 0.4789 | 0.7178 |
| *Oracle Upper Bound* | *0.4495* | *1.0000* | *1.0000* | *1.0000* | *1.0000* | *0.2467* | *1.0000* | *1.0000* | *1.0000* | *1.0000* |

- **Takeaway:** The production `CountVectorizer` model retrieves **62.8% of same-franchise movies in the top 10** (`HitRate@10 = 75.9%`, `P@10` is **60.4% of the theoretical Oracle ceiling**). It outperformed both raw TF-IDF and entity-preserving TF-IDF on franchise retrieval because IDF downweights shared franchise genres (`Action`, `Adventure`, `Sci-Fi`).

#### B. Plot-Keyword Similarity — External Ground Truth (`n = 2,476`)
| Model | P@5 | R@5 | NDCG@5 | MAP@5 | HitRate@5 | P@10 | R@10 | NDCG@10 | MAP@10 | HitRate@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Baseline | 0.0004 | 0.0005 | 0.0006 | 0.0003 | 0.0020 | 0.0004 | 0.0006 | 0.0007 | 0.0003 | 0.0036 |
| Genre-Only CountVec | 0.0123 | 0.0173 | 0.0158 | 0.0106 | 0.0493 | 0.0095 | 0.0290 | 0.0196 | 0.0109 | 0.0788 |
| **Production (`CountVectorizer`)** | **0.0140** | **0.0263** | **0.0251** | **0.0188** | **0.0602** | **0.0095** | **0.0330** | **0.0272** | **0.0189** | **0.0796** |
| TF-IDF (`comb`) | 0.0106 | 0.0220 | 0.0202 | 0.0155 | 0.0460 | 0.0068 | 0.0262 | 0.0215 | 0.0156 | 0.0582 |
| Entity-Preserving TF-IDF (ablation) | 0.0125 | 0.0251 | 0.0240 | 0.0183 | 0.0541 | 0.0081 | 0.0316 | 0.0258 | 0.0185 | 0.0679 |

- **Takeaway:** On fine-grained plot similarity (which is **not** in `main_data1.csv`), production `CountVectorizer` beats random by **23.8× on P@10** and **63× on MAP@10** (`0.0189` vs `0.0003`), but absolute scores remain low—reflecting the fundamental ceiling of cast/director/genre-only models that do not incorporate plot synopses or dense text embeddings.

#### C. Genre Overlap Consistency — In-Feature Check (`n = 1,500`, Jaccard ≥ 0.5)
| Model | P@5 | R@5 | NDCG@5 | MAP@5 | HitRate@5 | P@10 | R@10 | NDCG@10 | MAP@10 | HitRate@10 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Baseline | 0.0995 | 0.0007 | 0.0542 | 0.0516 | 0.3840 | 0.0996 | 0.0013 | 0.0553 | 0.0385 | 0.5753 |
| Genre-Only CountVec | 0.9996 | 0.0125 | 0.9976 | 0.9995 | 1.0000 | 0.9995 | 0.0250 | 0.9961 | 0.9993 | 1.0000 |
| **Production (`CountVectorizer`)** | **0.7192** | **0.0076** | **0.5269** | **0.6483** | **0.9707** | **0.6923** | **0.0143** | **0.5140** | **0.5941** | **0.9920** |
| TF-IDF (`comb`) | 0.3039 | 0.0030 | 0.2014 | 0.2205 | 0.7333 | 0.2694 | 0.0051 | 0.1836 | 0.1639 | 0.8660 |
| Entity-Preserving TF-IDF (ablation) | 0.4517 | 0.0049 | 0.3100 | 0.3631 | 0.8640 | 0.4366 | 0.0093 | 0.3044 | 0.3164 | 0.9340 |

> *Why is `R@10` low here?* Hundreds of catalog movies share the same genre set (e.g., 539 pure `Drama` films), so 10 recommendations can cover at most ~1–2% of all matching titles.

---

### 2. Recommendation Diversity & Coverage (`K = 10`, full 7,506-movie catalog)

| Model | ILD (Comb) ↑ | ILD (Genre) ↑ | Catalog Coverage ↑ | Unique Items Rec'd ↑ | Gini Index ↓ | Top-1% Share ↓ | Top-10% Share ↓ | Avg Unique Genres / List | Norm. Genre Entropy ↑ | Dup. Title Lists ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Baseline | 0.9414 | 0.7632 | 100.00% | 7,506 | 0.1765 | 1.94% | 15.93% | 12.22 | 0.7872 | 0.01% |
| Genre-Only CountVec | 0.0339 | 0.0356 | 44.42% | 3,334 | 0.8271 | 28.47% | 68.44% | 3.13 | 0.7929 | 0.20% |
| **Production (`CountVectorizer`)** | **0.7508** | **0.3775** | **96.76%** | **7,263** | **0.4318** | **5.30%** | **29.28%** | **7.90** | **0.7783** | **0.51%** |
| TF-IDF (`comb`) | 0.8691 | 0.6585 | 97.90% | 7,348 | 0.3708 | 4.17% | 25.20% | 10.63 | 0.7816 | 0.81% |
| Entity-Preserving TF-IDF (ablation) | 0.8868 | 0.5528 | 93.17% | 6,993 | 0.5161 | 13.82% | 38.65% | 9.53 | 0.7820 | 0.55% |

- **Self-recommendations:** `0` across all 7,506 queries (`idx != i` exclusion works correctly).
- **Accuracy vs. Diversity trade-off:** Genre-only cosine collapses to **44.4% coverage** (`ILD_genre = 0.0356`, `Gini = 0.8271`). Production `CountVectorizer` reaches **96.76% coverage (7,263 / 7,506 titles)** with **0.7508 comb-space ILD** and moderate hubness (`Gini = 0.4318`; most recommended title: *atl*, 140 times). `TF-IDF` raises genre diversity sharply (`ILD_genre = 0.6585`, `Gini = 0.3708`) at the cost of franchise ranking accuracy.
- **Duplicate titles in top-10:** `0.51%` of lists (~38 queries) contain two distinct movies sharing the same title (e.g., remakes) because deduplication is not applied to recommendations.

---

### 3. Cold-Start Handling Audit (`backend/app.py:rcmd()`)

| Scenario | Test Set | Observed Behavior | Key Findings |
| :--- | :--- | :--- | :--- |
| **Unseen / New Movies** (Item Cold-Start) | 12 verified absent titles (2025/2026 & synthetic) | **0** exact · **10** substring (8 unrelated hijacks + 2 franchise-predecessor hits) · **2** clean misses (`404`) | `str(t).lower() in m` lets ultra-short titles hijack unseen queries (e.g., `"Zootopia 2"`, `"Quantum Paradox 2026"`, `"Midnight Echoes of Mars"` → `"o"`; `"The Brutalist"` → `"ali"`; `"Bugonia"` → `"go"`; `"Marty Supreme"` → `"up"`; `"Thunderbolts*"` → `"bolt"`; `"Flow"` → `"the flowers of war"`). Two sequels matched their predecessors (`"Mission: Impossible - The Final Reckoning"` → `"mission: impossible"`, `"Fantastic Four: First Steps"` → `"fantastic four"`). Only `"Mickey 17"` and `"Sinners"` returned clean misses. |
| **Partial Title Queries** | 10 well-known partial queries | **9 / 10 accurate** | Resolves `"dark knight"`, `"toy story"`, `"harry potter"`, etc.; fails on `"fast & furious"` → `"rio"` (substring inside `"furious"`). |
| **Typo Queries** | 8 common misspellings | **0 / 8 accurate** (3 bogus substring hits, 5 misses) | No fuzzy/edit-distance matcher; `"incpetion"` → `"o"`, `"godfther"` → `"her"`, `"shawshnk redemption"` → `"red"`. |
| **Duplicate Titles** | Full 7,506-row catalog | **84 duplicated titles** (169 rows) | `df.loc[df['movie_title'] == m].index[0]` always picks the first row, making **85 remake/alternate entries unreachable**. |
| **Sparse Metadata Slice** (`unknown` cast/director) | 182 rows (2.42% of catalog) | Keyword: **0.0000** vs **0.0096** P@10 (`n=7` vs `2,469`) · Franchise: **0.0500** vs **0.1494** P@10 (`n=2` vs `721`) | All 182 rows share the literal token `"unknown"`, creating spurious similarity links among incomplete entries. |
| **New Users** (User Cold-Start) | Zero-history visitor | Stateless discovery feed | No user–item history or collaborative filtering is used. First-time visitors are served live TMDB **Trending**, **Upcoming**, **Trending Celebrities** (with a 10-person hardcoded fallback), **11 genre hubs**, and search-seeded content recommendations. |
| **Inference Latency** | 500 sampled queries | **p50: 7.20 ms · p95: 10.66 ms · p99: 14.98 ms** | On-demand sparse cosine similarity keeps memory tiny without precomputing a full 7,506 × 7,506 dense matrix. |

---

### Data Hygiene Findings & Recommended Next Steps

1. **Fix reverse-substring cold-start bug (`backend/app.py`):** Remove `str(t).lower() in m` (or guard with minimum length / word boundaries) and add fuzzy matching (`rapidfuzz` / `difflib`) with a popularity/genre fallback when a movie is missing.
2. **Tokenize person names as atomic entities & strip `"unknown"`:** Right now `CountVectorizer()` splits multi-word names into first/last name tokens, causing unrelated actors to collide (`"michael"` in **559** movies, `"john"` in **489**, `"david"` in **429**, `"james"` in **366**, `"chris"` in **234**, `"unknown"` in **182**).
3. **Add plot overview / semantic embeddings (hybrid content vector):** Combines cast/director/genre strength (already strong on franchises) with synopsis semantics to lift plot-keyword retrieval well above `0.0095 P@10`.
4. **Normalize encoding & disambiguate duplicates:** Re-save/read titles as UTF-8 (removes trailing `\xc2\xa0` mojibake seen on a few titles like *fargo* and *yu-gi-oh! duel monsters*) and key recommendations by TMDB/movie ID instead of title string to recover the 85 unreachable duplicate rows.
5. **Re-ranking for diversity (MMR):** Apply Maximal Marginal Relevance on top-30 candidates if you want to raise genre diversity (`ILD_genre = 0.3775`) without sacrificing franchise accuracy.
(no newline at end of file)