import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, session, jsonify, send_from_directory
from flask_cors import CORS
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import json
import bs4 as bs
import urllib.request
import pickle
import requests
import logging
import ast
import csv
import os
from bs4 import BeautifulSoup
from markupsafe import escape
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)

# Base directory and path resolvers
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def get_csv_path(filename):
    """Resolve csv path in csv/ or fallback locations."""
    candidates = [
        os.path.join(BASE_DIR, 'csv', filename),
        os.path.join(BASE_DIR, filename),
        filename
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return os.path.join(BASE_DIR, 'csv', filename)

def get_model_path(filename):
    """Resolve model path in backend/models/ or fallback locations."""
    candidates = [
        os.path.join(BASE_DIR, 'backend', 'models', filename),
        os.path.join(BASE_DIR, 'models', filename),
        os.path.join(BASE_DIR, filename),
        filename
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    return os.path.join(BASE_DIR, 'backend', 'models', filename)

# Load the NLP model and TF-IDF vectorizer from disk
clf = pickle.load(open(get_model_path('nlp_model2.pkl'), 'rb'))
vectorizer = pickle.load(open(get_model_path('transform1.pkl'), 'rb'))

TMDB_API_KEY = "fce0af3409e6113c9b3c75aaf49341bb"
TMDB_BASE_URL = "https://api.tmdb.org/3"

data = None
count_matrix = None
http_session = requests.Session()
SUGGESTIONS_CACHE = None

def create_similarity():
    global data, count_matrix, SUGGESTIONS_CACHE
    if data is None or count_matrix is None:
        data = pd.read_csv(get_csv_path('main_data1.csv'), encoding='latin1')
        cv = CountVectorizer()
        count_matrix = cv.fit_transform(data['comb'].fillna(''))
        SUGGESTIONS_CACHE = list(data['movie_title'].dropna().str.capitalize().unique())
    return data, count_matrix

def rcmd(m):
    m = str(m).lower().strip()
    global data, count_matrix
    if data is None or count_matrix is None:
        create_similarity()
    
    unique_titles = data['movie_title'].unique()
    if m not in unique_titles:
        # Try finding a fuzzy or substring match in case of minor title differences
        matches = [t for t in unique_titles if m in str(t).lower() or str(t).lower() in m]
        if matches:
            m = matches[0]
        else:
            return 'Sorry! The movie you requested is not in our database. Please check the spelling or try with some other movies'
    
    i = data.loc[data['movie_title'] == m].index[0]
    # Memory-efficient on-demand cosine similarity for movie vector against sparse matrix (takes ~15ms and <1MB RAM)
    sim_scores = cosine_similarity(count_matrix[i], count_matrix).flatten()
    sorted_indices = sim_scores.argsort()[::-1]
    
    # Exclude the queried movie itself
    top_indices = [idx for idx in sorted_indices if idx != i][:10]
    
    return [data['movie_title'].iloc[idx] for idx in top_indices]

def load_data():
    create_similarity()

load_data()
    
def get_suggestions():
    global SUGGESTIONS_CACHE
    if SUGGESTIONS_CACHE is None:
        create_similarity()
    return SUGGESTIONS_CACHE

app = Flask(__name__)
# Enable CORS cleanly (never pair wildcard '*' with supports_credentials=True)
ALLOWED_ORIGINS = {
    'https://movierecommender-navy.vercel.app',
    'http://localhost:5173',
    'http://127.0.0.1:5173',
    'http://localhost:3000',
    'http://127.0.0.1:3000',
}

def _resolve_cors_origin(origin):
    if not origin:
        return '*'
    clean = origin.strip().rstrip('/')
    if clean in ALLOWED_ORIGINS:
        return clean
    if clean.startswith('https://') and clean.endswith('.vercel.app'):
        return clean
    return '*'

def _apply_cors_headers(response):
    origin = request.headers.get('Origin', '')
    allow_origin = _resolve_cors_origin(origin)
    response.headers['Access-Control-Allow-Origin'] = allow_origin
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, PUT, DELETE, OPTIONS'
    req_headers = request.headers.get('Access-Control-Request-Headers')
    response.headers['Access-Control-Allow-Headers'] = (
        req_headers or 'Content-Type, Authorization, X-Requested-With, Accept'
    )
    response.headers['Access-Control-Max-Age'] = '86400'
    if allow_origin != '*':
        existing_vary = response.headers.get('Vary', '')
        if 'origin' not in existing_vary.lower():
            response.headers['Vary'] = f"{existing_vary}, Origin".strip(', ')
    return response

CORS(
    app,
    resources={r"/*": {"origins": "*"}},
    supports_credentials=False,
)

@app.before_request
def handle_preflight():
    if request.method == 'OPTIONS':
        return _apply_cors_headers(app.make_response(('', 204)))
    return None

@app.after_request
def add_cors_headers(response):
    return _apply_cors_headers(response)

@app.errorhandler(Exception)
def handle_unexpected_error(err):
    from werkzeug.exceptions import HTTPException
    if isinstance(err, HTTPException):
        resp = jsonify({"error": err.description})
        resp.status_code = err.code or 500
        return _apply_cors_headers(resp)
    logging.error(f"Unhandled server error: {err}", exc_info=True)
    resp = jsonify({"error": "Internal server error"})
    resp.status_code = 500
    return _apply_cors_headers(resp)

@app.context_processor
def inject_suggestions():
    return dict(suggestions=get_suggestions())

@app.route('/suggestions')
def suggestions_endpoint():
    return jsonify(get_suggestions())

@app.route('/favicon.ico')
def favicon():
    return send_from_directory(os.path.join(app.root_path, 'static'), 'images/bookmark_tick.svg', mimetype='image/svg+xml')

@app.route("/")
@app.route("/home")
def home():
    return render_template('home.html')

@app.route("/similarity", methods=["POST"])
def similarity_route():
    movie = request.form.get('name', '').strip()
    rc = rcmd(movie)
    if isinstance(rc, str):
        return rc
    else:
        return "---".join(rc)

@app.route("/watchlist")
def watchlist():
    return render_template("watchlist.html")        

@app.route("/action")   
def action():
    df2 = pd.read_csv(get_csv_path("action.csv"))
    movie_titles = df2['movie_title'].tolist()
    return render_template('action.html', movies=movie_titles)

@app.route("/allaction")
def allaction():
    df2 = pd.read_csv(get_csv_path("action.csv"))
    movie_titles = df2['movie_title'].tolist()
    return render_template("allaction.html", movies=movie_titles)

@app.route("/horror")
def horror():
    df3 = pd.read_csv(get_csv_path("horror.csv"))
    movie_titles1 = df3['movie_title'].tolist()
    return render_template('horror.html', movies=movie_titles1)

@app.route("/romance")
def romance():
    df5 = pd.read_csv(get_csv_path("romance.csv"))
    movie_titles3 = df5['movie_title'].tolist()
    return render_template('romance.html', movies=movie_titles3)

@app.route("/mystery")
def mystery():
    df5 = pd.read_csv(get_csv_path("mystery.csv"))
    movie_titles3 = df5['movie_title'].tolist()
    return render_template('mystery.html', movies=movie_titles3)

@app.route("/history")
def history():
    df5 = pd.read_csv(get_csv_path("history.csv"))
    movie_titles3 = df5['movie_title'].tolist()
    return render_template('history.html', movies=movie_titles3)

@app.route("/thriller")
def thriller():
    df5 = pd.read_csv(get_csv_path("thriller.csv"))
    movie_titles3 = df5['movie_title'].tolist()
    return render_template('thriller.html', movies=movie_titles3)

@app.route("/comedy")
def comedy():
    df4 = pd.read_csv(get_csv_path('comedy.csv'))
    movie_titles2 = df4['movie_title'].tolist()
    return render_template('comedy.html', movies=movie_titles2)

@app.route("/fantasy")
def fantasy():
    df5 = pd.read_csv(get_csv_path("fantasy.csv"))
    movie_titles3 = df5['movie_title'].tolist()
    return render_template('fantasy.html', movies=movie_titles3)

@app.route("/adventure")
def adventure():
    df5 = pd.read_csv(get_csv_path("adventure.csv"))
    movie_titles3 = df5['movie_title'].tolist()
    return render_template('adventure.html', movies=movie_titles3)              

@app.route("/documentary")
def documentary():
    df5 = pd.read_csv(get_csv_path("documentary.csv"))
    movie_titles3 = df5['movie_title'].tolist()
    return render_template('documentary.html', movies=movie_titles3)  

@app.route("/sci_fi")
def sci_fi():
    df5 = pd.read_csv(get_csv_path("sci_fi.csv"))
    movie_titles3 = df5['movie_title'].tolist()
    return render_template('sci_fi.html', movies=movie_titles3) 

@app.route("/genres")
def genres():
    return render_template('genres.html')

def fetch_reviews_with_sentiments(movie_id, imdb_id=None):
    """Fetch real reviews with author ratings and evaluate sentiment with NLP model."""
    reviews_list = []
    
    # 1. Fetch from TMDB Reviews API
    if movie_id:
        try:
            url = f"{TMDB_BASE_URL}/movie/{movie_id}/reviews?api_key={TMDB_API_KEY}"
            r = http_session.get(url, timeout=4)
            if r.status_code == 200:
                results = r.json().get('results', [])
                for rev in results:
                    content = rev.get('content', '').strip()
                    if not content:
                        continue
                    author = rev.get('author') or 'Anonymous'
                    author_details = rev.get('author_details', {})
                    raw_rating = author_details.get('rating')
                    
                    try:
                        movie_vector = vectorizer.transform([content])
                        pred = clf.predict(movie_vector)[0]
                        pred_prob = clf.predict_proba(movie_vector)[0]
                        is_good = bool(pred == 1 or pred == 'Good' or pred)
                        sentiment_label = 'Good' if is_good else 'Bad'
                        confidence = f"{round(pred_prob[1 if is_good else 0] * 100, 1)}%"
                    except Exception as ex:
                        sentiment_label = 'Good' if (raw_rating and raw_rating >= 6.0) else 'Bad'
                        confidence = "85.0%"

                    if raw_rating is not None:
                        rating_display = f"{raw_rating}/10"
                    else:
                        rating_display = "8.0/10" if sentiment_label == 'Good' else "5.0/10"

                    reviews_list.append({
                        'author': author,
                        'rating': rating_display,
                        'sentiment': sentiment_label,
                        'confidence': confidence,
                        'content': content
                    })
        except Exception as e:
            logging.warning(f"Error fetching TMDB reviews: {e}")

    # 2. Fallback to IMDb if TMDB returned no reviews and imdb_id is available
    if not reviews_list and imdb_id:
        try:
            url = f'https://www.imdb.com/title/{imdb_id}/reviews?ref_=tt_ov_rt'
            headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
            r = http_session.get(url, headers=headers, timeout=3)
            if r.status_code == 200:
                soup = BeautifulSoup(r.content, 'lxml')
                for div in soup.find_all("div", {"class": "ipc-html-content-inner-div"}):
                    text = div.text.strip()
                    if text:
                        movie_vector = vectorizer.transform([text])
                        pred = clf.predict(movie_vector)[0]
                        pred_prob = clf.predict_proba(movie_vector)[0]
                        is_good = bool(pred == 1 or pred == 'Good' or pred)
                        reviews_list.append({
                            'author': 'IMDb Reviewer',
                            'rating': '8.0/10' if is_good else '5.0/10',
                            'sentiment': 'Good' if is_good else 'Bad',
                            'confidence': f"{round(pred_prob[1 if is_good else 0] * 100, 1)}%",
                            'content': text
                        })
        except Exception as e:
            logging.warning(f"Error scraping IMDb reviews: {e}")

    return reviews_list

def fetch_movie_full_data(movie_title_or_id):
    """Fetch complete movie details, credits, videos, recommendations, and reviews."""
    try:
        movie_id = None
        # Check if ID passed directly
        if str(movie_title_or_id).isdigit():
            movie_id = int(movie_title_or_id)
        else:
            search_url = f"{TMDB_BASE_URL}/search/movie?api_key={TMDB_API_KEY}&query={requests.utils.quote(str(movie_title_or_id))}"
            r_search = http_session.get(search_url, timeout=5)
            if r_search.status_code == 200:
                results = r_search.json().get('results', [])
                if results:
                    movie_id = results[0]['id']
        
        if not movie_id:
            return None

        # Fetch movie details with videos, credits, watch providers
        movie_url = f"{TMDB_BASE_URL}/movie/{movie_id}?api_key={TMDB_API_KEY}&append_to_response=videos,credits,watch/providers"
        r_movie = http_session.get(movie_url, timeout=5)
        if r_movie.status_code != 200:
            return None
        
        movie_data = r_movie.json()

        title = movie_data.get("title") or movie_data.get("original_title", "Unknown Title")
        poster_path = movie_data.get("poster_path")
        backdrop_path = movie_data.get("backdrop_path")
        poster = f"https://image.tmdb.org/t/p/original{poster_path}" if poster_path else "https://via.placeholder.com/500x750"
        backdrop = f"https://image.tmdb.org/t/p/original{backdrop_path}" if backdrop_path else poster

        overview = movie_data.get("overview", "No overview available.")
        genres_list = [genre["name"] for genre in movie_data.get("genres", [])] if "genres" in movie_data else []
        genres = ", ".join(genres_list)
        release_date = movie_data.get("release_date", "Unknown Date")
        runtime_min = int(movie_data.get("runtime") or 0)
        if runtime_min > 0:
            if runtime_min % 60 == 0:
                runtime = f"{runtime_min // 60} hour(s)"
            else:
                runtime = f"{runtime_min // 60} hour(s) {runtime_min % 60} min(s)"
        else:
            runtime = "N/A"

        vote_average = movie_data.get("vote_average", "N/A")
        vote_count = f"{int(movie_data.get('vote_count', 0)):,}"
        status = movie_data.get("status", "Released")
        imdb_id = movie_data.get("imdb_id", "")
        budget = f"{int(movie_data.get('budget', 0)):,}" if movie_data.get('budget') else "N/A"
        revenue = f"{int(movie_data.get('revenue', 0)):,}" if movie_data.get('revenue') else "N/A"
        original_language = movie_data.get("original_language", "EN").upper()

        # Videos: Robust Trailer & Teaser Extraction
        videos = movie_data.get("videos", {}).get("results", [])
        if not videos:
            try:
                r_vids = http_session.get(f"{TMDB_BASE_URL}/movie/{movie_id}/videos?api_key={TMDB_API_KEY}&include_video_language=en,null,{original_language.lower()}", timeout=3)
                if r_vids.status_code == 200:
                    videos = r_vids.json().get('results', [])
            except Exception:
                videos = []

        yt_videos = [v for v in videos if v.get("site", "").lower() == "youtube" and v.get("key")]
        sorted_yt = sorted(yt_videos, key=lambda v: (1 if v.get("official") else 0, v.get("size", 0)), reverse=True)

        trailers = [v for v in sorted_yt if v.get("type", "").lower() == "trailer"]
        teasers = [v for v in sorted_yt if v.get("type", "").lower() == "teaser"]
        clips = [v for v in sorted_yt if v.get("type", "").lower() in ["clip", "featurette", "behind the scenes", "opening credits"]]

        trailer_key = None
        if trailers:
            trailer_key = trailers[0]['key']
        elif teasers:
            trailer_key = teasers[0]['key']
        elif sorted_yt:
            trailer_key = sorted_yt[0]['key']

        teaser_key = None
        if teasers:
            teaser_key = teasers[0]['key']
        elif len(trailers) > 1:
            teaser_key = trailers[1]['key']
        elif clips:
            teaser_key = clips[0]['key']

        trailer = f"https://www.youtube.com/embed/{trailer_key}" if trailer_key else None
        teaser = f"https://www.youtube.com/embed/{teaser_key}" if teaser_key else None

        # Helper to generate streaming service redirect URL
        def get_streaming_url(provider_name, title, fallback_link=""):
            p = (provider_name or "").lower().strip()
            encoded = requests.utils.quote(str(title).strip())
            if "netflix" in p:
                return f"https://www.netflix.com/search?q={encoded}"
            elif "prime" in p or "amazon" in p:
                return f"https://www.primevideo.com/search/ref=atv_nb_sr?phrase={encoded}"
            elif "disney" in p or "hotstar" in p:
                return f"https://www.hotstar.com/in/search?q={encoded}"
            elif "apple" in p or "itunes" in p:
                return f"https://tv.apple.com/search?term={encoded}"
            elif "hulu" in p:
                return f"https://www.hulu.com/search?q={encoded}"
            elif "hbo" in p or "max" in p:
                return f"https://www.max.com/search?q={encoded}"
            elif "jio" in p:
                return f"https://www.jiocinema.com/search/{encoded}"
            elif "zee" in p:
                return f"https://www.zee5.com/search?q={encoded}"
            elif "sonyliv" in p or "sony" in p:
                return f"https://www.sonyliv.com/search?q={encoded}"
            elif "peacock" in p:
                return f"https://www.peacocktv.com/search?q={encoded}"
            elif "paramount" in p:
                return f"https://www.paramountplus.com/search/?q={encoded}"
            elif "youtube" in p or "google" in p:
                return f"https://www.youtube.com/results?search_query={encoded}+movie"
            elif "crunchyroll" in p:
                return f"https://www.crunchyroll.com/search?q={encoded}"
            elif fallback_link:
                return fallback_link
            else:
                return f"https://www.google.com/search?q=watch+{encoded}+on+{requests.utils.quote(provider_name)}"

        # Watch Providers
        watch_results = movie_data.get("watch/providers", {}).get("results", {})
        providers_data = watch_results.get("IN", {}).get("flatrate", [])
        tmdb_watch_link = watch_results.get("IN", {}).get("link", "")
        if not providers_data:
            providers_data = watch_results.get("US", {}).get("flatrate", [])
            if not tmdb_watch_link:
                tmdb_watch_link = watch_results.get("US", {}).get("link", "")

        streaming_availability = [
            {
                "provider_name": p["provider_name"],
                "logo_path": f"https://image.tmdb.org/t/p/w200{p['logo_path']}",
                "watch_url": get_streaming_url(p["provider_name"], title, tmdb_watch_link)
            }
            for p in providers_data if p.get("provider_name") and p.get("logo_path")
        ]

        # Watch Providers strictly for India (flatrate, rent, buy) using TMDB's single country link
        in_watch = watch_results.get("IN", {}) or {}
        in_watch_link = str(in_watch.get("link") or "").strip()

        def serialize_in_providers(raw_list):
            return [
                {
                    "provider_name": p["provider_name"],
                    "logo_path": f"https://image.tmdb.org/t/p/w200{p['logo_path']}",
                    "watch_url": in_watch_link
                }
                for p in (raw_list or [])
                if p.get("provider_name") and p.get("logo_path")
            ]

        watch_providers_in = {
            "link": in_watch_link,
            "flatrate": serialize_in_providers(in_watch.get("flatrate")),
            "rent": serialize_in_providers(in_watch.get("rent")),
            "buy": serialize_in_providers(in_watch.get("buy"))
        }

        # Key Crew (Writer, Music, Cinematography) from movie credits
        credits_crew = movie_data.get("credits", {}).get("crew", []) or []

        def extract_crew_role(crew_list, job_priority):
            seen_ids = set()
            matched = []
            for target_job in job_priority:
                target_lower = target_job.lower()
                for member in crew_list:
                    job = str(member.get("job") or "").strip().lower()
                    if job != target_lower:
                        continue
                    name = str(member.get("name") or "").strip()
                    if not name:
                        continue
                    dedupe_key = member.get("id") or name.lower()
                    if dedupe_key in seen_ids:
                        continue
                    seen_ids.add(dedupe_key)
                    matched.append(member)
            if not matched:
                return None
            lead = matched[0]
            profile_path = str(lead.get("profile_path") or "").strip()
            return {
                "id": lead.get("id"),
                "name": str(lead.get("name") or "").strip(),
                "profile_path": (
                    f"https://image.tmdb.org/t/p/w185{profile_path}"
                    if profile_path
                    else ""
                ),
                "extra_count": max(0, len(matched) - 1),
                "all_names": [str(m.get("name") or "").strip() for m in matched]
            }

        key_crew = {
            "writer": extract_crew_role(credits_crew, ("Screenplay", "Writer", "Story")),
            "music": extract_crew_role(credits_crew, ("Original Music Composer", "Music", "Composer")),
            "cinematography": extract_crew_role(credits_crew, ("Director of Photography", "Cinematography"))
        }

        # Director
        director = next((crew for crew in credits_crew if crew.get("job") == "Director"), {})
        director_name = director.get("name", "Unknown")
        director_id = director.get("id")
        director_image = (
            f"https://image.tmdb.org/t/p/w500{director.get('profile_path')}"
            if director.get('profile_path')
            else ""
        )
        director_bio = "Biography not available."
        director_birthplace = "Unknown"
        director_roles = ["Director"] if director_name and director_name != "Unknown" else []
        director_notable_works = []

        if director_id:
            try:
                r_dir = http_session.get(
                    f"{TMDB_BASE_URL}/person/{director_id}?api_key={TMDB_API_KEY}&append_to_response=movie_credits",
                    timeout=3
                )
                if r_dir.status_code == 200:
                    d_data = r_dir.json()
                    director_bio = d_data.get("biography") or director_bio
                    director_birthplace = d_data.get("place_of_birth") or director_birthplace

                    movie_credits = d_data.get("movie_credits") or {}
                    crew_credits = movie_credits.get("crew") or []
                    cast_credits = movie_credits.get("cast") or []

                    # Derive verified professional roles from actual TMDB credits
                    roles = ["Director"]
                    crew_jobs = {str(c.get("job", "")).strip() for c in crew_credits}
                    if crew_jobs & {"Producer", "Executive Producer"}:
                        roles.append("Producer")
                    if crew_jobs & {"Screenplay", "Writer", "Story"}:
                        roles.append("Screenwriter")
                    has_acting_credit = any(
                        str(c.get("character", "")).strip().lower() not in {"", "self", "himself", "herself"}
                        for c in cast_credits
                    )
                    if has_acting_credit:
                        roles.append("Actor")
                    director_roles = roles[:4]

                    # Top notable directed films (excluding the currently viewed movie)
                    directed_films = [
                        c for c in crew_credits
                        if c.get("job") == "Director" and (c.get("title") or c.get("original_title"))
                    ]
                    directed_films.sort(
                        key=lambda x: (x.get("vote_count") or 0, x.get("popularity") or 0),
                        reverse=True
                    )
                    seen_work_titles = {str(title).strip().lower()} if title else set()
                    for film in directed_films:
                        if film.get("id") and movie_id and str(film.get("id")) == str(movie_id):
                            continue
                        film_title = (film.get("title") or film.get("original_title") or "").strip()
                        if not film_title or film_title.lower() in seen_work_titles:
                            continue
                        seen_work_titles.add(film_title.lower())
                        rel = str(film.get("release_date") or "")
                        director_notable_works.append({
                            "id": film.get("id"),
                            "title": film_title,
                            "release_year": rel.split("-")[0] if rel else ""
                        })
                        if len(director_notable_works) >= 5:
                            break
            except Exception as e:
                logging.warning(f"Error fetching director bio: {e}")

        # Top Cast (top 10)
        cast_raw = movie_data.get("credits", {}).get("cast", [])[:10]
        casts_list = []
        casts_dict = {}
        cast_details = {}
        for c in cast_raw:
            c_name = c.get("name", "Unknown")
            c_id = str(c.get("id", ""))
            c_char = c.get("character", "")
            c_profile = f"https://image.tmdb.org/t/p/original{c['profile_path']}" if c.get("profile_path") else "https://via.placeholder.com/240x360?text=No+Photo"
            casts_list.append({
                "id": c_id,
                "name": c_name,
                "character": c_char,
                "profile": c_profile
            })
            casts_dict[c_name] = [c_id, c_char, c_profile]
            cast_details[c_name] = [c_id, c_profile, "Unknown", "Unknown", "Biography not available."]

        # Recommendations via ML similarity
        rec_titles = rcmd(title)
        movie_cards = {}
        recommended_movies = []
        if isinstance(rec_titles, list):
            for rt in rec_titles:
                try:
                    r_rt = http_session.get(f"{TMDB_BASE_URL}/search/movie?api_key={TMDB_API_KEY}&query={requests.utils.quote(str(rt))}", timeout=3)
                    if r_rt.status_code == 200:
                        rt_res = r_rt.json().get("results", [])
                        if rt_res and rt_res[0].get("poster_path"):
                            poster_url = f"https://image.tmdb.org/t/p/w500{rt_res[0]['poster_path']}"
                            vote_avg = f"{round(float(rt_res[0].get('vote_average', 0)), 1)}" if rt_res[0].get('vote_average') else "N/A"
                            movie_cards[poster_url] = rt
                            recommended_movies.append({
                                "title": rt,
                                "poster": poster_url,
                                "vote_average": vote_avg
                            })
                        else:
                            fallback_poster = "https://via.placeholder.com/240x360?text=No+Poster"
                            movie_cards[fallback_poster] = rt
                            recommended_movies.append({
                                "title": rt,
                                "poster": fallback_poster,
                                "vote_average": "N/A"
                            })
                except Exception:
                    fallback_poster = "https://via.placeholder.com/240x360?text=No+Poster"
                    movie_cards[fallback_poster] = rt
                    recommended_movies.append({
                        "title": rt,
                        "poster": fallback_poster,
                        "vote_average": "N/A"
                    })

        # Reviews with ratings and NLP sentiments
        reviews = fetch_reviews_with_sentiments(movie_id, imdb_id)

        # Parse genres as list and string
        genres_list = [g.strip() for g in genres.split(",") if g.strip()] if isinstance(genres, str) else (genres or [])
        genres_str = ", ".join(genres_list) if isinstance(genres_list, list) else str(genres)

        return {
            'movie_id': movie_id,
            'imdb_id': imdb_id,
            'belongs_to_collection': movie_data.get('belongs_to_collection'),
            'title': title,
            'poster': poster,
            'backdrop': backdrop,
            'overview': overview,
            'vote_average': vote_average,
            'vote_count': vote_count,
            'release_date': release_date,
            'runtime': runtime,
            'status': status,
            'genres': genres_list,
            'genres_str': genres_str,
            'movie_cards': movie_cards,
            'recommended_movies': recommended_movies,
            'reviews': reviews,
            'casts': casts_list,
            'casts_dict': casts_dict,
            'cast_details': cast_details,
            'trailer': trailer,
            'teaser': teaser,
            'streaming_availability': streaming_availability,
            'watch_providers_in': watch_providers_in,
            'key_crew': key_crew,
            'budget': budget,
            'revenue': revenue,
            'original_language': original_language,
            'director_id': director_id,
            'director_name': director_name,
            'director_image': director_image,
            'director_bio': director_bio,
            'director_birthplace': director_birthplace,
            'director_roles': director_roles,
            'director_notable_works': director_notable_works
        }

    except Exception as e:
        logging.error(f"Error fetching full movie data: {e}", exc_info=True)
        return None

@app.route("/recommend", methods=["POST"])
def recommend():
    try:
        # Check if single title/name parameter passed (from modern search)
        query_title = request.form.get('name') or request.form.get('title')
        
        # If legacy detailed form parameters are passed, or title passed
        if query_title and 'cast_names' not in request.form:
            full_data = fetch_movie_full_data(query_title)
            if not full_data:
                return "<div class='fail'><center><h3>Sorry! The movie you requested is not in our database. Please check the spelling or try with other movies!</h3></center></div>"
            return render_template('recommend.html', **full_data)

        # Legacy handler if all fields were posted
        title = request.form.get('title', 'Unknown Title')
        movie_id = request.form.get('movie_id')
        imdb_id = request.form.get('imdb_id', '')
        
        def safe_convert_list(data_str):
            try:
                if isinstance(data_str, list):
                    return data_str
                return json.loads(data_str)
            except Exception:
                try:
                    return ast.literal_eval(data_str)
                except Exception:
                    return []

        def extract_video_id(url):
            if not url or not isinstance(url, str):
                return None
            url = url.strip()
            if not url or url == 'None':
                return None
            if "youtube.com/watch?v=" in url:
                vid = url.split("v=")[-1].split("&")[0].split("?")[0].strip()
                return vid if vid else None
            elif "youtube.com/embed/" in url:
                vid = url.split("embed/")[-1].split("?")[0].split("&")[0].strip()
                return vid if vid else None
            elif "youtu.be/" in url:
                vid = url.split("youtu.be/")[-1].split("?")[0].split("&")[0].strip()
                return vid if vid else None
            elif len(url) == 11 and (url.isalnum() or "-" in url or "_" in url):
                return url
            return None

        trailer_id = extract_video_id(request.form.get('trailer', ''))
        teaser_id = extract_video_id(request.form.get('teaser', ''))
        trailer_embed = f"https://www.youtube.com/embed/{trailer_id}" if trailer_id else None
        teaser_embed = f"https://www.youtube.com/embed/{teaser_id}" if teaser_id else None

        # Server-side fallback if trailers/teasers not provided by frontend AJAX
        if (not trailer_embed or not teaser_embed) and movie_id:
            try:
                r_vids = http_session.get(f"{TMDB_BASE_URL}/movie/{movie_id}/videos?api_key={TMDB_API_KEY}&include_video_language=en,null", timeout=3)
                if r_vids.status_code == 200:
                    v_list = r_vids.json().get('results', [])
                    yt_vids = [v for v in v_list if v.get("site", "").lower() == "youtube" and v.get("key")]
                    sorted_vids = sorted(yt_vids, key=lambda v: (1 if v.get("official") else 0, v.get("size", 0)), reverse=True)
                    trailers = [v for v in sorted_vids if v.get("type", "").lower() == "trailer"]
                    teasers = [v for v in sorted_vids if v.get("type", "").lower() == "teaser"]
                    clips = [v for v in sorted_vids if v.get("type", "").lower() in ["clip", "featurette", "behind the scenes"]]

                    if not trailer_embed:
                        if trailers:
                            trailer_embed = f"https://www.youtube.com/embed/{trailers[0]['key']}"
                        elif teasers:
                            trailer_embed = f"https://www.youtube.com/embed/{teasers[0]['key']}"
                        elif sorted_vids:
                            trailer_embed = f"https://www.youtube.com/embed/{sorted_vids[0]['key']}"

                    if not teaser_embed:
                        if teasers:
                            teaser_embed = f"https://www.youtube.com/embed/{teasers[0]['key']}"
                        elif len(trailers) > 1:
                            teaser_embed = f"https://www.youtube.com/embed/{trailers[1]['key']}"
                        elif clips:
                            teaser_embed = f"https://www.youtube.com/embed/{clips[0]['key']}"
            except Exception as e:
                logging.warning(f"Error resolving videos: {e}")

        watch_providers = safe_convert_list(request.form.get('watch_providers', '[]'))
        watch_provider_logos = safe_convert_list(request.form.get('watch_provider_logos', '[]'))
        streaming_availability = list(zip(watch_providers, watch_provider_logos))

        rec_movies = safe_convert_list(request.form.get('rec_movies', '[]'))
        rec_posters = safe_convert_list(request.form.get('rec_posters', '[]'))
        cast_names = safe_convert_list(request.form.get('cast_names', '[]'))
        cast_chars = safe_convert_list(request.form.get('cast_chars', '[]'))
        cast_profiles = safe_convert_list(request.form.get('cast_profiles', '[]'))
        cast_bdays = safe_convert_list(request.form.get('cast_bdays', '[]'))
        cast_bios = safe_convert_list(request.form.get('cast_bios', '[]'))
        cast_places = safe_convert_list(request.form.get('cast_places', '[]'))
        cast_ids = safe_convert_list(request.form.get('cast_ids', '[]'))

        num_cards = min(len(rec_posters), len(rec_movies))
        movie_cards = {rec_posters[i]: rec_movies[i] for i in range(num_cards)} if num_cards > 0 else {}

        num_casts = min(len(cast_names), len(cast_ids), len(cast_chars), len(cast_profiles))
        casts = {cast_names[i]: [cast_ids[i], cast_chars[i], cast_profiles[i]] for i in range(num_casts)} if num_casts > 0 else {}

        num_details = min(len(cast_names), len(cast_ids), len(cast_profiles), len(cast_bdays), len(cast_places), len(cast_bios))
        cast_details_map = {cast_names[i]: [cast_ids[i], cast_profiles[i], cast_bdays[i], cast_places[i], cast_bios[i]] for i in range(num_details)} if num_details > 0 else {}

        reviews = fetch_reviews_with_sentiments(movie_id, imdb_id)

        return render_template(
            'recommend.html',
            title=title,
            poster=request.form.get('poster', ''),
            backdrop=request.form.get('backdrop', ''),
            overview=request.form.get('overview', 'No Overview Available'),
            vote_average=request.form.get('rating', 'N/A'),
            vote_count=request.form.get('vote_count', '0'),
            release_date=request.form.get('release_date', 'Unknown Date'),
            runtime=request.form.get('runtime', 'Unknown Runtime'),
            status=request.form.get('status', 'Unknown Status'),
            genres=request.form.get('genres', 'Unknown Genre'),
            movie_cards=movie_cards,
            reviews=reviews,
            casts=casts,
            cast_details=cast_details_map,
            trailer=trailer_embed,
            teaser=teaser_embed,
            streaming_availability=streaming_availability,
            budget=request.form.get('budget', 'N/A'),
            revenue=request.form.get('revenue', 'N/A'),
            original_language=request.form.get('original_language', 'N/A'),
            director_name=request.form.get('director_name', 'Unknown'),
            director_image=request.form.get('director_image', ''),
            director_bio=request.form.get('director_bio', 'No biography available'),
            director_birthplace=request.form.get('director_birthplace', 'Unknown')
        )

    except Exception as e:
        logging.error(f"Critical error in recommendation function: {e}", exc_info=True)
        return "<div class='fail'><center><h3>An error occurred while processing recommendations.</h3></center></div>"

def fetch_actor_from_tmdb(actor_identifier):
    """Fetch actor details and movie credits from TMDB using a numeric actor_id or actor name."""
    try:
        if not actor_identifier or str(actor_identifier).strip().lower() in ['none', 'null', '']:
            return None, []

        identifier_str = str(actor_identifier).strip()
        actor_id = None

        # Try numeric ID first
        try:
            actor_id = int(float(identifier_str))
        except (ValueError, TypeError):
            # If not numeric, query TMDB Search Person API to find actor ID by name
            search_url = f"{TMDB_BASE_URL}/search/person?api_key={TMDB_API_KEY}&query={requests.utils.quote(identifier_str)}"
            s_res = http_session.get(search_url, timeout=5)
            if s_res.status_code == 200:
                results = s_res.json().get("results", [])
                if results:
                    actor_id = results[0].get("id")

        if not actor_id:
            logging.error(f"Could not resolve TMDB actor ID for identifier: {actor_identifier}")
            return None, []

        url = f"{TMDB_BASE_URL}/person/{actor_id}?api_key={TMDB_API_KEY}&language=en-US&append_to_response=movie_credits"
        response = http_session.get(url, timeout=5)

        if response.status_code != 200:
            logging.error(f"TMDB API request failed for Actor ID {actor_id}. Status: {response.status_code}")
            return None, []

        data = response.json()

        actor_info = {
            "id": actor_id,
            "name": data.get("name", "Unknown"),
            "profile": (
                f"https://image.tmdb.org/t/p/original{data['profile_path']}"
                if data.get("profile_path")
                else "https://via.placeholder.com/300x450?text=No+Photo"
            ),
            "birthday": data.get("birthday", "Unknown"),
            "birth_place": data.get("place_of_birth", "Unknown"),
            "known_for_department": data.get("known_for_department", "Acting"),
            "biography": data.get("biography") or "Biography not available."
        }

        # Format birthday to friendly format
        if actor_info["birthday"] and actor_info["birthday"] != "Unknown":
            try:
                b_parts = actor_info["birthday"].split("-")
                months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                if len(b_parts) == 3:
                    month_name = months[int(b_parts[1]) - 1]
                    actor_info["birthday"] = f"{month_name} {b_parts[2]}, {b_parts[0]}"
            except Exception:
                pass

        # Extract movies from cast credits sorted by vote_count & popularity
        cast_credits = data.get("movie_credits", {}).get("cast", [])
        sorted_credits = sorted(cast_credits, key=lambda x: (x.get("vote_count", 0), x.get("popularity", 0)), reverse=True)
        
        seen_titles = set()
        actor_movies = []
        for m in sorted_credits:
            title = m.get("title") or m.get("original_title")
            if not title or title.lower() in seen_titles:
                continue
            seen_titles.add(title.lower())
            
            poster_path = m.get("poster_path")
            poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else "https://via.placeholder.com/240x360?text=No+Poster"
            
            rel_date = m.get("release_date", "")
            release_year = rel_date.split("-")[0] if rel_date else ""
            
            rating = m.get("vote_average", 0)
            rating_formatted = f"{round(rating, 1)}" if rating else "N/A"
            character = m.get("character", "").strip() or "Unknown Role"
            
            actor_movies.append({
                "id": m.get("id"),
                "title": title,
                "character": character,
                "poster": poster_url,
                "release_year": release_year,
                "release_date": rel_date or "",
                "rating": rating_formatted,
                "vote_count": int(m.get("vote_count") or 0),
                "genre_ids": m.get("genre_ids") or []
            })

        return actor_info, actor_movies

    except Exception as e:
        logging.error(f"Error fetching from TMDB: {e}")
        return None, []

@app.route("/actor/<actor_id>")
def actor_details(actor_id):
    try:
        actor_id_clean = escape(actor_id)
        if not actor_id_clean or actor_id_clean.lower() == 'none':
            return render_template("error.html", message="Invalid actor ID in URL.")

        actor_data, actor_movies = fetch_actor_from_tmdb(actor_id_clean)
        if not actor_data:
            return render_template("error.html", message=f"Could not fetch details for actor '{actor_id}' from TMDB.")

        return render_template("actor.html", actor=actor_data, actor_movies=actor_movies[:15])

    except Exception as e:
        logging.exception("Error loading actor details.")
        return render_template("error.html", message="An error occurred while fetching actor details.")

def get_movie_id(movie_title):
    """Fetch movie ID from TMDB using the title."""
    search_url = f"{TMDB_BASE_URL}/search/movie?api_key={TMDB_API_KEY}&query={requests.utils.quote(movie_title)}"
    try:
        response = http_session.get(search_url, timeout=5)
        if response.status_code == 200:
            search_results = response.json().get("results", [])
            if search_results:
                return search_results[0]["id"]
    except Exception as e:
        logging.error(f"Exception in get_movie_id: {e}")
    return None

@app.route("/movie/<movie_title>")
def movie_details(movie_title):
    try:
        full_data = fetch_movie_full_data(movie_title)
        if not full_data:
            return render_template("error.html", message="Movie not found in database.")
        
        # Format actors for movie.html
        actors_list = []
        for name, details in full_data['casts'].items():
            actors_list.append({
                "id": details[0],
                "name": name,
                "character": details[1],
                "image": details[2]
            })

        # Format recommendations list of dicts for movie.html
        rec_list = []
        for poster_url, rec_title in full_data['movie_cards'].items():
            rec_list.append({
                "title": rec_title,
                "poster": poster_url
            })

        return render_template(
            "movie.html",
            title=full_data['title'],
            poster=full_data['poster'],
            backdrop=full_data['backdrop'],
            overview=full_data['overview'],
            genres=full_data['genres'].split(", "),
            release_date=full_data['release_date'],
            runtime=full_data['runtime'],
            budget=full_data['budget'],
            revenue=full_data['revenue'],
            original_language=full_data['original_language'],
            vote_average=full_data['vote_average'],
            vote_count=full_data['vote_count'],
            status=full_data['status'],
            director_name=full_data['director_name'],
            director_image=full_data['director_image'],
            director_bio=full_data['director_bio'],
            actors=actors_list,
            trailer=full_data['trailer'],
            teaser=full_data['teaser'],
            streaming_availability=full_data['streaming_availability'],
            movie_reviews=full_data['reviews'],
            recommended_movies=rec_list
        )

    except Exception as e:
        logging.error(f"Error fetching movie details: {e}", exc_info=True)
# ==================== REST API ENDPOINTS FOR REACT FRONTEND ====================

@app.route('/api/health')
def health_endpoint():
    return jsonify({"status": "ok", "message": "Movie Recommender API is live"})

@app.route('/api/suggestions')
def api_suggestions():
    return jsonify(get_suggestions())

@app.route('/api/recommend', methods=['POST', 'GET', 'OPTIONS'])
def api_recommend():
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200

    query_title = request.args.get('title') or request.args.get('name') or request.args.get('movie') or request.args.get('query')
    if not query_title and request.is_json:
        req_data = request.get_json() or {}
        query_title = req_data.get('title') or req_data.get('name') or req_data.get('movie') or req_data.get('query')
    if not query_title and request.form:
        query_title = request.form.get('title') or request.form.get('name') or request.form.get('movie') or request.form.get('query')

    if not query_title:
        return jsonify({"error": "Movie title query parameter is required"}), 400

    full_data = fetch_movie_full_data(query_title)
    if not full_data:
        return jsonify({"error": f"Movie '{query_title}' not found in database"}), 404

    return jsonify(full_data)

IMAGES_CACHE = {}

def fetch_movie_images(movie_id):
    """Fetch backdrops, posters, and logos for a movie from TMDB with 30-min caching."""
    import time
    now = time.time()
    cache_key = int(movie_id)
    cached = IMAGES_CACHE.get(cache_key)
    if cached and (now - cached["timestamp"] < 1800):
        return cached["data"], 200

    try:
        url = (
            f"{TMDB_BASE_URL}/movie/{cache_key}/images"
            f"?api_key={TMDB_API_KEY}&include_image_language=en,null"
        )
        r = http_session.get(url, timeout=6)
        if r.status_code == 404:
            return {"error": f"Images not found for movie ID {cache_key}"}, 404
        if r.status_code != 200:
            logging.error(f"TMDB images request failed for {cache_key}: {r.status_code}")
            return {"error": "Failed to fetch images from TMDB"}, 502

        raw = r.json() or {}

        def format_images(items, thumb_size, img_type, limit):
            valid = [img for img in (items or []) if img.get("file_path")]
            valid.sort(
                key=lambda x: (
                    float(x.get("vote_average") or 0),
                    int(x.get("vote_count") or 0),
                    int(x.get("width") or 0),
                ),
                reverse=True,
            )
            seen = set()
            formatted = []
            for img in valid:
                fp = img["file_path"]
                if fp in seen:
                    continue
                seen.add(fp)
                formatted.append({
                    "file_path": fp,
                    "thumbnail": f"https://image.tmdb.org/t/p/{thumb_size}{fp}",
                    "full": f"https://image.tmdb.org/t/p/original{fp}",
                    "width": int(img.get("width") or 0),
                    "height": int(img.get("height") or 0),
                    "aspect_ratio": round(float(img.get("aspect_ratio") or 0), 3),
                    "vote_average": round(float(img.get("vote_average") or 0), 1),
                    "vote_count": int(img.get("vote_count") or 0),
                    "iso_639_1": img.get("iso_639_1"),
                    "type": img_type,
                })
                if len(formatted) >= limit:
                    break
            return formatted

        backdrops = format_images(raw.get("backdrops"), "w780", "backdrop", 24)
        posters = format_images(raw.get("posters"), "w500", "poster", 24)
        logos = format_images(raw.get("logos"), "w500", "logo", 12)

        payload = {
            "movie_id": cache_key,
            "backdrops": backdrops,
            "posters": posters,
            "logos": logos,
            "total": len(backdrops) + len(posters) + len(logos),
        }
        if len(IMAGES_CACHE) > 250:
            oldest_key = min(IMAGES_CACHE, key=lambda k: IMAGES_CACHE[k]["timestamp"])
            IMAGES_CACHE.pop(oldest_key, None)
        IMAGES_CACHE[cache_key] = {"timestamp": now, "data": payload}
        return payload, 200
    except Exception as e:
        logging.error(f"Error fetching movie images for {cache_key}: {e}")
        return {"error": "Unable to retrieve movie images right now"}, 502

@app.route('/api/movie/<int:movie_id>/images', methods=['GET', 'OPTIONS'])
def api_movie_images(movie_id):
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    payload, status_code = fetch_movie_images(movie_id)
    return jsonify(payload), status_code

ACTOR_IMAGES_CACHE = {}

def fetch_actor_images(actor_id):
    """Fetch profile photos for an actor from TMDB (max 20) with 30-min caching."""
    import time
    now = time.time()
    cache_key = int(actor_id)
    cached = ACTOR_IMAGES_CACHE.get(cache_key)
    if cached and (now - cached["timestamp"] < 1800):
        return cached["data"], 200

    try:
        url = f"{TMDB_BASE_URL}/person/{cache_key}/images?api_key={TMDB_API_KEY}"
        r = http_session.get(url, timeout=6)
        if r.status_code == 404:
            return {"error": f"Images not found for actor ID {cache_key}"}, 404
        if r.status_code != 200:
            logging.error(f"TMDB actor images request failed for {cache_key}: {r.status_code}")
            return {"error": "Failed to fetch actor images from TMDB"}, 502

        raw = r.json() or {}
        valid = [img for img in (raw.get("profiles") or []) if img.get("file_path")]
        valid.sort(
            key=lambda x: (
                float(x.get("vote_average") or 0),
                int(x.get("vote_count") or 0),
                int(x.get("width") or 0),
            ),
            reverse=True,
        )
        seen = set()
        photos = []
        for img in valid:
            fp = img["file_path"]
            if fp in seen:
                continue
            seen.add(fp)
            photos.append({
                "file_path": fp,
                "thumbnail": f"https://image.tmdb.org/t/p/w500{fp}",
                "full": f"https://image.tmdb.org/t/p/original{fp}",
                "width": int(img.get("width") or 0),
                "height": int(img.get("height") or 0),
                "aspect_ratio": round(float(img.get("aspect_ratio") or 0), 3),
                "vote_average": round(float(img.get("vote_average") or 0), 1),
                "vote_count": int(img.get("vote_count") or 0),
                "type": "photo",
            })
            if len(photos) >= 20:
                break

        payload = {
            "person_id": cache_key,
            "photos": photos,
            "total": len(photos),
        }
        if len(ACTOR_IMAGES_CACHE) > 250:
            oldest_key = min(ACTOR_IMAGES_CACHE, key=lambda k: ACTOR_IMAGES_CACHE[k]["timestamp"])
            ACTOR_IMAGES_CACHE.pop(oldest_key, None)
        ACTOR_IMAGES_CACHE[cache_key] = {"timestamp": now, "data": payload}
        return payload, 200
    except Exception as e:
        logging.error(f"Error fetching actor images for {cache_key}: {e}")
        return {"error": "Unable to retrieve actor images right now"}, 502

@app.route('/api/actor/<int:actor_id>/images', methods=['GET', 'OPTIONS'])
def api_actor_images(actor_id):
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    payload, status_code = fetch_actor_images(actor_id)
    return jsonify(payload), status_code

ACTOR_COSTARS_CACHE = {}
MOVIE_CAST_CACHE = {}
DOCUMENTARY_GENRE_ID = 99
MAX_COSTARS_MOVIES = 30
MAX_COSTARS_WORKERS = 6

def _is_excluded_costar_movie(movie, today_iso):
    """True if movie is unreleased, documentary, or a Self/archive credit."""
    rel_date = str(movie.get("release_date") or "").strip()
    if len(rel_date) != 10 or rel_date > today_iso:
        return True
    genre_ids = movie.get("genre_ids") or []
    if DOCUMENTARY_GENRE_ID in genre_ids:
        return True
    char_lower = str(movie.get("character") or "").strip().lower()
    if char_lower:
        import re
        if re.search(
            r"^(?:self|himself|herself|themselves)\b|\(\s*(?:self|himself|herself|themselves|archive footage)\s*\)|^as\s+(?:himself|herself|themselves)\b",
            char_lower,
        ):
            return True
    return False

def _fetch_movie_cast_list(movie_id):
    """Fetch cast list for a single movie from TMDB with 1-hr bounded caching."""
    import time
    now = time.time()
    cached = MOVIE_CAST_CACHE.get(movie_id)
    if cached and (now - cached["timestamp"] < 3600):
        return cached["data"]
    try:
        r = http_session.get(
            f"{TMDB_BASE_URL}/movie/{movie_id}/credits?api_key={TMDB_API_KEY}",
            timeout=4,
        )
        if r.status_code != 200:
            return []
        cast = (r.json() or {}).get("cast") or []
        slim = [
            {
                "id": p.get("id"),
                "name": p.get("name") or "",
                "profile_path": p.get("profile_path"),
                "popularity": float(p.get("popularity") or 0),
            }
            for p in cast
            if p.get("id") and p.get("name")
        ]
        if len(MOVIE_CAST_CACHE) > 500:
            oldest_key = min(MOVIE_CAST_CACHE, key=lambda k: MOVIE_CAST_CACHE[k]["timestamp"])
            MOVIE_CAST_CACHE.pop(oldest_key, None)
        MOVIE_CAST_CACHE[movie_id] = {"timestamp": now, "data": slim}
        return slim
    except Exception:
        return []

def fetch_actor_frequent_costars(actor_id):
    """Aggregate top 10 co-stars (2+ shared movies) from actor's released acting credits."""
    import time
    from datetime import date
    from concurrent.futures import ThreadPoolExecutor

    now = time.time()
    cache_key = int(actor_id)
    cached = ACTOR_COSTARS_CACHE.get(cache_key)
    if cached and (now - cached["timestamp"] < 3600):
        return cached["data"], 200

    try:
        r = http_session.get(
            f"{TMDB_BASE_URL}/person/{cache_key}/movie_credits?api_key={TMDB_API_KEY}&language=en-US",
            timeout=6,
        )
        if r.status_code == 404:
            return {"error": f"Credits not found for actor ID {cache_key}"}, 404
        if r.status_code != 200:
            return {"error": "Failed to fetch actor credits from TMDB"}, 502

        raw_cast = (r.json() or {}).get("cast") or []
        today_iso = date.today().isoformat()

        seen_movie_ids = set()
        seen_movie_titles = set()
        eligible = []
        for m in raw_cast:
            m_id = m.get("id")
            m_title = str(m.get("title") or m.get("original_title") or "").strip()
            if not m_id or not m_title:
                continue
            if _is_excluded_costar_movie(m, today_iso):
                continue
            if m_id in seen_movie_ids or m_title.lower() in seen_movie_titles:
                continue
            seen_movie_ids.add(m_id)
            seen_movie_titles.add(m_title.lower())
            eligible.append(m)

        eligible.sort(
            key=lambda x: (int(x.get("vote_count") or 0), float(x.get("popularity") or 0)),
            reverse=True,
        )

        is_capped = len(eligible) > MAX_COSTARS_MOVIES
        selected = eligible[:MAX_COSTARS_MOVIES]
        movie_ids = [int(m["id"]) for m in selected]

        costar_counts = {}
        costar_info = {}

        if movie_ids:
            with ThreadPoolExecutor(max_workers=MAX_COSTARS_WORKERS) as executor:
                for cast_list in executor.map(_fetch_movie_cast_list, movie_ids):
                    seen_people_in_movie = set()
                    for person in cast_list:
                        pid = int(person["id"])
                        if pid == cache_key or pid in seen_people_in_movie:
                            continue
                        seen_people_in_movie.add(pid)
                        costar_counts[pid] = costar_counts.get(pid, 0) + 1
                        if pid not in costar_info:
                            profile_path = person.get("profile_path")
                            costar_info[pid] = {
                                "id": pid,
                                "name": person["name"],
                                "profile": (
                                    f"https://image.tmdb.org/t/p/w300{profile_path}"
                                    if profile_path
                                    else ""
                                ),
                                "popularity": float(person.get("popularity") or 0),
                            }

        qualifying = [
            {
                "id": info["id"],
                "name": info["name"],
                "profile": info["profile"],
                "count": costar_counts[pid],
                "_pop": info["popularity"],
            }
            for pid, info in costar_info.items()
            if costar_counts.get(pid, 0) >= 2
        ]
        qualifying.sort(key=lambda x: (-x["count"], -x["_pop"], x["name"].lower()))
        top_costars = [
            {"id": c["id"], "name": c["name"], "profile": c["profile"], "count": c["count"]}
            for c in qualifying[:10]
        ]

        payload = {
            "actor_id": cache_key,
            "costars": top_costars,
            "analyzed_movies": len(movie_ids),
            "total_eligible_movies": len(eligible),
            "is_capped": is_capped,
        }
        if len(ACTOR_COSTARS_CACHE) > 200:
            oldest_key = min(ACTOR_COSTARS_CACHE, key=lambda k: ACTOR_COSTARS_CACHE[k]["timestamp"])
            ACTOR_COSTARS_CACHE.pop(oldest_key, None)
        ACTOR_COSTARS_CACHE[cache_key] = {"timestamp": now, "data": payload}
        return payload, 200
    except Exception as e:
        logging.error(f"Error computing frequent costars for {cache_key}: {e}")
        return {"error": "Unable to retrieve frequent co-stars right now"}, 502

@app.route('/api/actor/<int:actor_id>/frequent-costars', methods=['GET', 'OPTIONS'])
def api_actor_frequent_costars(actor_id):
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    payload, status_code = fetch_actor_frequent_costars(actor_id)
    return jsonify(payload), status_code

ACTOR_SEARCH_CACHE = {}
ACTOR_BRIEF_CACHE = {}
ACTOR_ELIGIBLE_MOVIES_CACHE = {}
ACTOR_CONNECTION_CACHE = {}

def _format_connection_movie(movie):
    poster_path = movie.get("poster_path")
    rel_date = str(movie.get("release_date") or "").strip()
    vote_avg = movie.get("vote_average")
    rating_str = f"{round(float(vote_avg), 1)}" if vote_avg else ""
    return {
        "id": int(movie["id"]),
        "title": str(movie.get("title") or movie.get("original_title") or "").strip(),
        "poster": f"https://image.tmdb.org/t/p/w342{poster_path}" if poster_path else "",
        "release_year": rel_date.split("-")[0] if len(rel_date) >= 4 else "",
        "rating": rating_str,
        "_score": (int(movie.get("vote_count") or 0), float(movie.get("popularity") or 0)),
    }

def _strip_movie_score(movie):
    return {k: v for k, v in movie.items() if k != "_score"}

def _fetch_actor_brief(actor_id):
    """Fetch slim { id, name, profile } for an actor with 1-hr bounded caching."""
    import time
    now = time.time()
    cache_key = int(actor_id)
    cached = ACTOR_BRIEF_CACHE.get(cache_key)
    if cached and (now - cached["timestamp"] < 3600):
        return cached["data"]
    try:
        r = http_session.get(
            f"{TMDB_BASE_URL}/person/{cache_key}?api_key={TMDB_API_KEY}&language=en-US",
            timeout=5,
        )
        if r.status_code != 200:
            return None
        d = r.json() or {}
        profile_path = d.get("profile_path")
        brief = {
            "id": cache_key,
            "name": str(d.get("name") or "Unknown").strip(),
            "profile": f"https://image.tmdb.org/t/p/w300{profile_path}" if profile_path else "",
        }
        if len(ACTOR_BRIEF_CACHE) > 300:
            oldest_key = min(ACTOR_BRIEF_CACHE, key=lambda k: ACTOR_BRIEF_CACHE[k]["timestamp"])
            ACTOR_BRIEF_CACHE.pop(oldest_key, None)
        ACTOR_BRIEF_CACHE[cache_key] = {"timestamp": now, "data": brief}
        return brief
    except Exception:
        return None

def _fetch_actor_eligible_movies(actor_id):
    """Return actor's top 30 released, non-documentary, non-Self movies (1-hr cache)."""
    import time
    from datetime import date
    now = time.time()
    cache_key = int(actor_id)
    cached = ACTOR_ELIGIBLE_MOVIES_CACHE.get(cache_key)
    if cached and (now - cached["timestamp"] < 3600):
        return cached["data"]

    r = http_session.get(
        f"{TMDB_BASE_URL}/person/{cache_key}/movie_credits?api_key={TMDB_API_KEY}&language=en-US",
        timeout=6,
    )
    if r.status_code != 200:
        return None

    raw_cast = (r.json() or {}).get("cast") or []
    today_iso = date.today().isoformat()
    seen_ids = set()
    seen_titles = set()
    eligible = []
    for m in raw_cast:
        m_id = m.get("id")
        m_title = str(m.get("title") or m.get("original_title") or "").strip()
        if not m_id or not m_title:
            continue
        if _is_excluded_costar_movie(m, today_iso):
            continue
        if m_id in seen_ids or m_title.lower() in seen_titles:
            continue
        seen_ids.add(m_id)
        seen_titles.add(m_title.lower())
        eligible.append(m)

    eligible.sort(
        key=lambda x: (int(x.get("vote_count") or 0), float(x.get("popularity") or 0)),
        reverse=True,
    )
    selected = [_format_connection_movie(m) for m in eligible[:MAX_COSTARS_MOVIES]]
    if len(ACTOR_ELIGIBLE_MOVIES_CACHE) > 250:
        oldest_key = min(ACTOR_ELIGIBLE_MOVIES_CACHE, key=lambda k: ACTOR_ELIGIBLE_MOVIES_CACHE[k]["timestamp"])
        ACTOR_ELIGIBLE_MOVIES_CACHE.pop(oldest_key, None)
    ACTOR_ELIGIBLE_MOVIES_CACHE[cache_key] = {"timestamp": now, "data": selected}
    return selected

def search_actors_tmdb(query, exclude_id=None):
    """Search TMDB people for actor connection suggestions (max 8, cached 10 min)."""
    import time
    clean_q = str(query or "").strip()
    if len(clean_q) < 2:
        return {"results": []}, 200

    now = time.time()
    cache_key = (clean_q.lower(), str(exclude_id or ""))
    cached = ACTOR_SEARCH_CACHE.get(cache_key)
    if cached and (now - cached["timestamp"] < 600):
        return cached["data"], 200

    try:
        r = http_session.get(
            f"{TMDB_BASE_URL}/search/person?api_key={TMDB_API_KEY}&query={requests.utils.quote(clean_q)}&include_adult=false",
            timeout=5,
        )
        if r.status_code != 200:
            return {"error": "Failed to search actors on TMDB"}, 502

        exclude_int = int(exclude_id) if exclude_id and str(exclude_id).isdigit() else None
        raw_results = (r.json() or {}).get("results") or []
        results = []
        for p in raw_results:
            pid = p.get("id")
            name = str(p.get("name") or "").strip()
            if not pid or not name:
                continue
            if exclude_int is not None and int(pid) == exclude_int:
                continue
            profile_path = p.get("profile_path")
            known_for_titles = [
                str(kf.get("title") or kf.get("name") or "").strip()
                for kf in (p.get("known_for") or [])[:2]
                if kf.get("title") or kf.get("name")
            ]
            results.append({
                "id": int(pid),
                "name": name,
                "profile": f"https://image.tmdb.org/t/p/w185{profile_path}" if profile_path else "",
                "department": str(p.get("known_for_department") or ""),
                "known_for": ", ".join(known_for_titles),
                "_sort": (
                    1 if str(p.get("known_for_department") or "").lower() == "acting" else 0,
                    float(p.get("popularity") or 0),
                ),
            })

        results.sort(key=lambda x: x["_sort"], reverse=True)
        payload = {
            "results": [
                {k: v for k, v in item.items() if k != "_sort"}
                for item in results[:8]
            ]
        }
        if len(ACTOR_SEARCH_CACHE) > 250:
            oldest_key = min(ACTOR_SEARCH_CACHE, key=lambda k: ACTOR_SEARCH_CACHE[k]["timestamp"])
            ACTOR_SEARCH_CACHE.pop(oldest_key, None)
        ACTOR_SEARCH_CACHE[cache_key] = {"timestamp": now, "data": payload}
        return payload, 200
    except Exception as e:
        logging.error(f"Error searching actors for '{clean_q}': {e}")
        return {"error": "Unable to search actors right now"}, 502

def find_actor_connection(actor_id, target_id):
    """Find a direct or 1-hop indirect movie connection between two actors."""
    import time
    from concurrent.futures import ThreadPoolExecutor

    a_id = int(actor_id)
    b_id = int(target_id)
    if a_id == b_id:
        return {"error": "Please pick a different actor"}, 400

    now = time.time()
    pair_key = (min(a_id, b_id), max(a_id, b_id))
    cached = ACTOR_CONNECTION_CACHE.get(pair_key)
    if cached and (now - cached["timestamp"] < 3600):
        data = cached["data"]
        if data["actor_a"]["id"] == a_id:
            return data, 200
        flipped = dict(data)
        flipped["actor_a"] = data["actor_b"]
        flipped["actor_b"] = data["actor_a"]
        if data.get("type") == "indirect":
            flipped["movie_1"] = data["movie_2"]
            flipped["movie_2"] = data["movie_1"]
        return flipped, 200

    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            f_brief_a = executor.submit(_fetch_actor_brief, a_id)
            f_brief_b = executor.submit(_fetch_actor_brief, b_id)
            f_movies_a = executor.submit(_fetch_actor_eligible_movies, a_id)
            f_movies_b = executor.submit(_fetch_actor_eligible_movies, b_id)
            brief_a = f_brief_a.result()
            brief_b = f_brief_b.result()
            movies_a = f_movies_a.result()
            movies_b = f_movies_b.result()

        if not brief_a or not brief_b:
            return {"error": "Actor details could not be loaded"}, 404
        if movies_a is None or movies_b is None:
            return {"error": "Failed to fetch actor credits from TMDB"}, 502

        movies_a_map = {m["id"]: m for m in movies_a}
        movies_b_map = {m["id"]: m for m in movies_b}

        shared_ids = set(movies_a_map.keys()) & set(movies_b_map.keys())
        if shared_ids:
            shared = sorted(
                (movies_a_map[mid] for mid in shared_ids),
                key=lambda m: m["_score"],
                reverse=True,
            )
            payload = {
                "type": "direct",
                "actor_a": brief_a,
                "actor_b": brief_b,
                "shared_count": len(shared),
                "shared_movies": [_strip_movie_score(m) for m in shared],
            }
        else:
            all_ids = list({m["id"] for m in movies_a} | {m["id"] for m in movies_b})
            cast_by_movie = {}
            if all_ids:
                with ThreadPoolExecutor(max_workers=MAX_COSTARS_WORKERS) as executor:
                    for mid, cast_list in zip(all_ids, executor.map(_fetch_movie_cast_list, all_ids)):
                        cast_by_movie[mid] = cast_list[:10]

            def build_neighbors(actor_movies, self_id):
                neighbors = {}
                for movie in actor_movies:
                    mid = movie["id"]
                    for person in cast_by_movie.get(mid, []):
                        pid = int(person["id"])
                        if pid == self_id:
                            continue
                        prev = neighbors.get(pid)
                        if prev is None or movie["_score"] > prev["movie"]["_score"]:
                            neighbors[pid] = {"person": person, "movie": movie}
                return neighbors

            neighbors_a = build_neighbors(movies_a, a_id)
            neighbors_b = build_neighbors(movies_b, b_id)

            if b_id in neighbors_a or a_id in neighbors_b:
                direct_movies = []
                if b_id in neighbors_a:
                    direct_movies.append(neighbors_a[b_id]["movie"])
                if a_id in neighbors_b and all(m["id"] != neighbors_b[a_id]["movie"]["id"] for m in direct_movies):
                    direct_movies.append(neighbors_b[a_id]["movie"])
                payload = {
                    "type": "direct",
                    "actor_a": brief_a,
                    "actor_b": brief_b,
                    "shared_count": len(direct_movies),
                    "shared_movies": [_strip_movie_score(m) for m in direct_movies],
                }
            else:
                common_ids = set(neighbors_a.keys()) & set(neighbors_b.keys())
                if common_ids:
                    best_pid = max(
                        common_ids,
                        key=lambda pid: (
                            1 if neighbors_a[pid]["person"].get("profile_path") else 0,
                            float(neighbors_a[pid]["person"].get("popularity") or 0),
                            neighbors_a[pid]["movie"]["_score"],
                            neighbors_b[pid]["movie"]["_score"],
                        ),
                    )
                    mid_person = neighbors_a[best_pid]["person"]
                    profile_path = mid_person.get("profile_path")
                    payload = {
                        "type": "indirect",
                        "actor_a": brief_a,
                        "actor_b": brief_b,
                        "middle_actor": {
                            "id": int(best_pid),
                            "name": str(mid_person.get("name") or "Unknown").strip(),
                            "profile": f"https://image.tmdb.org/t/p/w300{profile_path}" if profile_path else "",
                        },
                        "movie_1": _strip_movie_score(neighbors_a[best_pid]["movie"]),
                        "movie_2": _strip_movie_score(neighbors_b[best_pid]["movie"]),
                    }
                else:
                    payload = {
                        "type": "none",
                        "actor_a": brief_a,
                        "actor_b": brief_b,
                    }

        if len(ACTOR_CONNECTION_CACHE) > 200:
            oldest_key = min(ACTOR_CONNECTION_CACHE, key=lambda k: ACTOR_CONNECTION_CACHE[k]["timestamp"])
            ACTOR_CONNECTION_CACHE.pop(oldest_key, None)
        ACTOR_CONNECTION_CACHE[pair_key] = {"timestamp": now, "data": payload}
        return payload, 200
    except Exception as e:
        logging.error(f"Error computing actor connection for {a_id} <-> {b_id}: {e}")
        return {"error": "Unable to search for a connection right now"}, 502

@app.route('/api/actors/search', methods=['GET', 'OPTIONS'])
def api_actor_search():
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    query = request.args.get('q', '')
    exclude_id = request.args.get('exclude')
    payload, status_code = search_actors_tmdb(query, exclude_id=exclude_id)
    return jsonify(payload), status_code

@app.route('/api/actor/<int:actor_id>/connection/<int:target_id>', methods=['GET', 'OPTIONS'])
def api_actor_connection(actor_id, target_id):
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    payload, status_code = find_actor_connection(actor_id, target_id)
    return jsonify(payload), status_code

FRANCHISE_CACHE = {}
COLLECTION_CACHE = {}
CHRONOLOGY_CACHE = {}
WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"
UNIVERSE_KEYWORD_PATTERNS = (
    "cinematic universe",
    "extended universe",
    "shared universe",
    "film universe",
)

def _bounded_cache_set(cache, key, data, max_size=200):
    import time
    if len(cache) >= max_size:
        oldest_key = min(cache, key=lambda k: cache[k]["timestamp"])
        cache.pop(oldest_key, None)
    cache[key] = {"timestamp": time.time(), "data": data}

def _parse_numeric_ordinal(val):
    if val is None:
        return None
    s = str(val).strip()
    try:
        return float(s)
    except (ValueError, TypeError):
        return None

def resolve_wikidata_chronology(movies):
    """
    Dynamically query Wikidata (P4947 = TMDB movie ID) for in-universe series
    ordinals (P179/P1545) or narrative sequence edges (P155/P156).

    Never fabricates chronological positions: returns verified order only when
    Wikidata actually provides usable ordering metadata, otherwise returns a
    transparent release-date fallback signal.
    """
    import heapq
    import time

    tmdb_ids = sorted({int(m["id"]) for m in movies if m.get("id")})
    if len(tmdb_ids) < 2:
        return None, "release_date_fallback", False

    cache_key = tuple(tmdb_ids)
    cached = CHRONOLOGY_CACHE.get(cache_key)
    if cached and (time.time() - cached["timestamp"] < 21600):
        return cached["data"]

    id_set = set(tmdb_ids)
    values_clause = " ".join(f'"{tid}"' for tid in tmdb_ids)
    sparql = f"""
    SELECT ?tmdbId ?series ?ordinal ?prevTmdb ?nextTmdb WHERE {{
      VALUES ?tmdbId {{ {values_clause} }}
      ?film wdt:P4947 ?tmdbId .
      OPTIONAL {{
        ?film p:P179 ?stmt .
        ?stmt ps:P179 ?series .
        OPTIONAL {{ ?stmt pq:P1545 ?ordinal . }}
      }}
      OPTIONAL {{
        ?film wdt:P155 ?prevFilm .
        ?prevFilm wdt:P4947 ?prevTmdb .
      }}
      OPTIONAL {{
        ?film wdt:P156 ?nextFilm .
        ?nextFilm wdt:P4947 ?nextTmdb .
      }}
    }}
    """

    try:
        resp = http_session.get(
            WIKIDATA_SPARQL_URL,
            params={"query": sparql, "format": "json"},
            headers={
                "User-Agent": "MovieRecommenderApp/1.0 (https://github.com/ParasRana123/Movie_Recommender)",
                "Accept": "application/sparql-results+json",
            },
            timeout=4,
        )
        if resp.status_code != 200:
            logging.warning(f"Wikidata chronology lookup returned {resp.status_code}")
            result = (None, "release_date_fallback", False)
            _bounded_cache_set(CHRONOLOGY_CACHE, cache_key, result, max_size=100)
            return result

        bindings = (resp.json() or {}).get("results", {}).get("bindings", [])
    except Exception as e:
        logging.warning(f"Wikidata chronology lookup unavailable: {e}")
        result = (None, "release_date_fallback", False)
        _bounded_cache_set(CHRONOLOGY_CACHE, cache_key, result, max_size=100)
        return result

    series_ordinals = {}
    edges = set()

    for b in bindings:
        raw_tid = b.get("tmdbId", {}).get("value")
        try:
            tid = int(raw_tid)
        except (TypeError, ValueError):
            continue
        if tid not in id_set:
            continue

        series_uri = b.get("series", {}).get("value")
        raw_ord = b.get("ordinal", {}).get("value")
        num_ord = _parse_numeric_ordinal(raw_ord)
        if series_uri and num_ord is not None:
            series_map = series_ordinals.setdefault(series_uri, {})
            if tid not in series_map or num_ord < series_map[tid]:
                series_map[tid] = num_ord

        raw_prev = b.get("prevTmdb", {}).get("value")
        if raw_prev:
            try:
                prev_id = int(raw_prev)
                if prev_id in id_set and prev_id != tid:
                    edges.add((prev_id, tid))
            except (TypeError, ValueError):
                pass

        raw_next = b.get("nextTmdb", {}).get("value")
        if raw_next:
            try:
                next_id = int(raw_next)
                if next_id in id_set and next_id != tid:
                    edges.add((tid, next_id))
            except (TypeError, ValueError):
                pass

    by_id = {int(m["id"]): m for m in movies}
    rel_key = lambda mid: (by_id[mid].get("release_date") or "9999-99-99", mid)

    best_series = None
    best_coverage = 0
    for uri, ord_map in series_ordinals.items():
        if len(ord_map) > best_coverage:
            best_coverage = len(ord_map)
            best_series = ord_map

    min_required = max(2, (len(tmdb_ids) + 1) // 2)
    if best_series and best_coverage >= min_required:
        ordered_ids = sorted(
            tmdb_ids,
            key=lambda mid: (
                0 if mid in best_series else 1,
                best_series.get(mid, float("inf")),
                rel_key(mid),
            ),
        )
        result = (ordered_ids, "wikidata_ordinal", True)
        _bounded_cache_set(CHRONOLOGY_CACHE, cache_key, result, max_size=100)
        return result

    if edges:
        adj = {mid: set() for mid in tmdb_ids}
        indegree = {mid: 0 for mid in tmdb_ids}
        for u, v in edges:
            if v not in adj[u]:
                adj[u].add(v)
                indegree[v] += 1

        heap = [(*rel_key(mid), mid) for mid in tmdb_ids if indegree[mid] == 0]
        heapq.heapify(heap)
        ordered_ids = []
        visited = set()

        while heap:
            _, _, mid = heapq.heappop(heap)
            if mid in visited:
                continue
            visited.add(mid)
            ordered_ids.append(mid)
            for nxt in adj[mid]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    heapq.heappush(heap, (*rel_key(nxt), nxt))

        if len(ordered_ids) < len(tmdb_ids):
            remaining = [mid for mid in tmdb_ids if mid not in visited]
            remaining.sort(key=rel_key)
            ordered_ids.extend(remaining)

        result = (ordered_ids, "wikidata_graph", True)
        _bounded_cache_set(CHRONOLOGY_CACHE, cache_key, result, max_size=100)
        return result

    result = (None, "release_date_fallback", False)
    _bounded_cache_set(CHRONOLOGY_CACHE, cache_key, result, max_size=100)
    return result

def _format_franchise_movie(raw_movie):
    poster_path = raw_movie.get("poster_path")
    vote_avg = raw_movie.get("vote_average")
    release_date = raw_movie.get("release_date") or ""
    release_year = release_date.split("-")[0] if release_date else ""
    return {
        "id": int(raw_movie["id"]),
        "title": raw_movie.get("title") or raw_movie.get("original_title") or "Untitled",
        "release_date": release_date,
        "release_year": release_year,
        "poster": f"https://image.tmdb.org/t/p/w342{poster_path}" if poster_path else None,
        "vote_average": round(float(vote_avg), 1) if vote_avg else None,
        "overview": raw_movie.get("overview") or "",
    }

def _format_universe_name(raw_name):
    """Title-case TMDB keyword names while preserving short parenthetical acronyms."""
    text = str(raw_name or "").strip()
    if not text:
        return "Cinematic Universe"
    titled = text.title()
    import re
    def _upper_short_acronym(match):
        inner = match.group(1)
        return f"({inner.upper()})" if len(inner) <= 4 else match.group(0)
    return re.sub(r"\(([A-Za-z]+)\)", _upper_short_acronym, titled)

def _fetch_universe_movies_by_keyword(kw_id, kw_name):
    import time
    cache_key = ("universe", int(kw_id))
    cached = COLLECTION_CACHE.get(cache_key)
    if cached and (time.time() - cached["timestamp"] < 3600):
        return cached["data"]

    collected = []
    seen = set()
    for page in (1, 2, 3):
        r = http_session.get(
            f"{TMDB_BASE_URL}/discover/movie",
            params={
                "api_key": TMDB_API_KEY,
                "with_keywords": int(kw_id),
                "sort_by": "primary_release_date.asc",
                "vote_count.gte": 250,
                "with_runtime.gte": 60,
                "without_genres": "99",
                "include_adult": "false",
                "page": page,
            },
            timeout=5,
        )
        if r.status_code != 200:
            break
        payload = r.json() or {}
        for item in payload.get("results", []):
            mid = item.get("id")
            if not mid or mid in seen or not item.get("release_date"):
                continue
            seen.add(int(mid))
            collected.append(_format_franchise_movie(item))
        if page >= int(payload.get("total_pages") or 1):
            break

    display_name = _format_universe_name(kw_name)
    data = {
        "id": int(kw_id),
        "name": display_name,
        "overview": f"Feature films tagged under the {display_name} shared universe on TMDB.",
        "scope": "universe",
        "movies": collected[:60],
    }
    _bounded_cache_set(COLLECTION_CACHE, cache_key, data, max_size=100)
    return data

def _fetch_collection_movies(collection_id):
    import time
    cache_key = ("collection", int(collection_id))
    cached = COLLECTION_CACHE.get(cache_key)
    if cached and (time.time() - cached["timestamp"] < 3600):
        return cached["data"]

    r = http_session.get(
        f"{TMDB_BASE_URL}/collection/{int(collection_id)}?api_key={TMDB_API_KEY}",
        timeout=5,
    )
    if r.status_code != 200:
        return None
    col = r.json() or {}
    seen = set()
    movies = []
    for part in col.get("parts", []) or []:
        mid = part.get("id")
        if not mid or int(mid) in seen:
            continue
        seen.add(int(mid))
        movies.append(_format_franchise_movie(part))

    data = {
        "id": int(col.get("id") or collection_id),
        "name": col.get("name") or "Movie Collection",
        "overview": col.get("overview") or "",
        "scope": "collection",
        "movies": movies,
    }
    _bounded_cache_set(COLLECTION_CACHE, cache_key, data, max_size=100)
    return data

def fetch_movie_franchise(movie_id, collection_id=None):
    """
    Dynamically detect a movie's franchise or shared cinematic universe via TMDB
    and resolve both release order and verified chronological order.
    """
    import time
    now = time.time()
    mid = int(movie_id)
    cached = FRANCHISE_CACHE.get(mid)
    if cached and (now - cached["timestamp"] < 1800):
        return cached["data"], 200

    try:
        r_movie = http_session.get(
            f"{TMDB_BASE_URL}/movie/{mid}",
            params={"api_key": TMDB_API_KEY, "append_to_response": "keywords"},
            timeout=5,
        )
        if r_movie.status_code == 404:
            return {"error": f"Movie ID {mid} not found"}, 404
        if r_movie.status_code != 200:
            return {"error": "Failed to fetch franchise details from TMDB"}, 502

        m_data = r_movie.json() or {}
        if not collection_id:
            btc = m_data.get("belongs_to_collection")
            if isinstance(btc, dict) and btc.get("id"):
                collection_id = int(btc["id"])

        keywords = (m_data.get("keywords") or {}).get("keywords", []) or []
        universe_kw = next(
            (
                kw for kw in keywords
                if any(pat in str(kw.get("name", "")).lower() for pat in UNIVERSE_KEYWORD_PATTERNS)
            ),
            None,
        )

        source_group = None
        if universe_kw and universe_kw.get("id"):
            uni_group = _fetch_universe_movies_by_keyword(universe_kw["id"], universe_kw["name"])
            if uni_group and len(uni_group.get("movies", [])) >= 2:
                source_group = uni_group

        if source_group is None and collection_id:
            col_group = _fetch_collection_movies(collection_id)
            if col_group and len(col_group.get("movies", [])) >= 2:
                source_group = col_group

        if not source_group:
            payload = {"has_franchise": False, "movie_id": mid, "franchise": None}
            _bounded_cache_set(FRANCHISE_CACHE, mid, payload, max_size=250)
            return payload, 200

        movies = [dict(m) for m in source_group["movies"]]
        if not any(m["id"] == mid for m in movies):
            movies.append(_format_franchise_movie(m_data))

        if len(movies) < 2:
            payload = {"has_franchise": False, "movie_id": mid, "franchise": None}
            _bounded_cache_set(FRANCHISE_CACHE, mid, payload, max_size=250)
            return payload, 200

        release_sorted = sorted(
            movies,
            key=lambda m: (m.get("release_date") or "9999-99-99", m["id"]),
        )
        release_pos = {m["id"]: idx + 1 for idx, m in enumerate(release_sorted)}

        chrono_ids, chrono_source, chrono_verified = resolve_wikidata_chronology(movies)
        by_id = {m["id"]: m for m in movies}
        if chrono_ids:
            chrono_sorted = [by_id[i] for i in chrono_ids if i in by_id]
        else:
            chrono_sorted = list(release_sorted)
        chrono_pos = {m["id"]: idx + 1 for idx, m in enumerate(chrono_sorted)}

        has_distinct = [m["id"] for m in chrono_sorted] != [m["id"] for m in release_sorted]
        if chrono_source == "wikidata_ordinal":
            chronology_note = "Ordered using verified series sequence data from Wikidata."
        elif chrono_source == "wikidata_graph":
            chronology_note = "Ordered using verified prequel/sequel links from Wikidata."
        else:
            chronology_note = (
                "No separate in-universe chronology metadata was available from TMDB/Wikidata "
                "for this franchise; displaying theatrical release order."
            )

        enriched_movies = []
        for m in chrono_sorted:
            enriched_movies.append({
                **m,
                "chronological_position": chrono_pos[m["id"]],
                "release_position": release_pos[m["id"]],
                "is_current": m["id"] == mid,
            })

        payload = {
            "has_franchise": True,
            "movie_id": mid,
            "franchise": {
                "id": source_group["id"],
                "name": source_group["name"],
                "overview": source_group["overview"],
                "scope": source_group["scope"],
                "total_movies": len(enriched_movies),
                "current_movie_id": mid,
                "current_chronological_position": chrono_pos.get(mid),
                "current_release_position": release_pos.get(mid),
                "chronology_source": chrono_source,
                "chronology_verified": chrono_verified,
                "has_distinct_chronology": has_distinct,
                "chronology_note": chronology_note,
                "movies": enriched_movies,
            },
        }
        _bounded_cache_set(FRANCHISE_CACHE, mid, payload, max_size=250)
        return payload, 200
    except Exception as e:
        logging.error(f"Error fetching franchise for movie {mid}: {e}")
        return {"error": "Unable to retrieve franchise timeline right now"}, 502

@app.route('/api/movie/<int:movie_id>/franchise', methods=['GET', 'OPTIONS'])
def api_movie_franchise(movie_id):
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    raw_col_id = request.args.get('collection_id')
    col_id = int(raw_col_id) if raw_col_id and raw_col_id.isdigit() else None
    payload, status_code = fetch_movie_franchise(movie_id, collection_id=col_id)
    return jsonify(payload), status_code

SOUNDTRACK_CACHE = {}
ITUNES_SEARCH_URL = "https://itunes.apple.com/search"
ITUNES_LOOKUP_URL = "https://itunes.apple.com/lookup"
INVALID_ALBUM_TERMS = (
    "fan made",
    "fan-made",
    "karaoke",
    "tribute",
    "lullaby",
    "8-bit",
    "music box",
    "piano cover",
    "guitar cover",
    "instrumental cover",
    "unofficial",
    "parody",
)

def _norm_soundtrack_text(text):
    import re
    s = str(text or "").lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())

def _extract_year(val):
    import re
    m = re.match(r"^(\d{4})", str(val or "").strip())
    return int(m.group(1)) if m else None

def _score_soundtrack_album(album, query_title, query_year):
    """Score an iTunes album candidate strictly by title, year, and soundtrack cues."""
    name_raw = str(album.get("collectionName") or "").strip()
    artist_raw = str(album.get("artistName") or "").strip()
    track_count = int(album.get("trackCount") or 0)
    if not name_raw or track_count < 2:
        return -1

    name_lower = name_raw.lower()
    artist_lower = artist_raw.lower()
    if any(bad in name_lower or bad in artist_lower for bad in INVALID_ALBUM_TERMS):
        return -1

    norm_q = _norm_soundtrack_text(query_title)
    norm_a = _norm_soundtrack_text(name_raw)
    if not norm_q or not norm_a:
        return -1

    q_tokens = set(norm_q.split())
    a_tokens = set(norm_a.split())
    overlap = len(q_tokens & a_tokens) / max(1, len(q_tokens))

    score = 0.0
    if norm_q in norm_a:
        score += 42.0
    elif overlap >= 0.75:
        score += 28.0 * overlap
    else:
        return -1

    if "original motion picture soundtrack" in name_lower or "original motion picture score" in name_lower:
        score += 32.0
    elif "original soundtrack" in name_lower or "from the motion picture" in name_lower or "motion picture" in name_lower:
        score += 22.0
    elif "soundtrack" in name_lower or "score" in name_lower or " ost" in f" {name_lower}":
        score += 14.0
    else:
        score -= 18.0

    album_year = _extract_year(album.get("releaseDate"))
    if query_year and album_year:
        diff = abs(album_year - query_year)
        if diff == 0:
            score += 35.0
        elif diff == 1:
            score += 22.0
        elif diff == 2:
            score += 6.0
        else:
            score -= 40.0

    score += min(track_count, 30) * 0.35
    return score

def _lookup_wikidata_spotify_album(movie_id):
    """Return a verified Spotify album URL from Wikidata (P4947 -> P406 -> P2205) if available."""
    sparql = f"""
    SELECT ?spotifyAlbum WHERE {{
      ?film wdt:P4947 "{int(movie_id)}" .
      ?film wdt:P406 ?album .
      ?album wdt:P2205 ?spotifyAlbum .
    }} LIMIT 1
    """
    try:
        r = http_session.get(
            WIKIDATA_SPARQL_URL,
            params={"query": sparql, "format": "json"},
            headers={
                "User-Agent": "MovieRecommenderApp/1.0 (https://github.com/ParasRana123/Movie_Recommender)",
                "Accept": "application/sparql-results+json",
            },
            timeout=3,
        )
        if r.status_code == 200:
            bindings = (r.json() or {}).get("results", {}).get("bindings", [])
            if bindings:
                sp_id = str(bindings[0].get("spotifyAlbum", {}).get("value") or "").strip()
                if sp_id and sp_id.isalnum():
                    return f"https://open.spotify.com/album/{sp_id}"
    except Exception as e:
        logging.warning(f"Wikidata Spotify lookup skipped for {movie_id}: {e}")
    return None

def _format_duration(ms):
    try:
        total_sec = int(ms) // 1000
        if total_sec <= 0:
            return None
        mins, secs = divmod(total_sec, 60)
        return f"{mins}:{secs:02d}"
    except (TypeError, ValueError):
        return None

def fetch_movie_soundtrack(movie_id, title=None, release_year=None):
    """
    Fetch real movie soundtrack metadata, artwork, tracklist, and 30s previews
    from the keyless iTunes Search/Lookup API (strictly matched by title + year),
    plus verified Spotify album links from Wikidata when available.
    """
    import time
    now = time.time()
    mid = int(movie_id)
    cached = SOUNDTRACK_CACHE.get(mid)
    if cached and (now - cached["timestamp"] < 3600):
        return cached["data"], 200

    try:
        query_title = (title or "").strip()
        query_year = _extract_year(release_year)

        if not query_title:
            r_movie = http_session.get(
                f"{TMDB_BASE_URL}/movie/{mid}?api_key={TMDB_API_KEY}",
                timeout=5,
            )
            if r_movie.status_code == 404:
                return {"error": f"Movie ID {mid} not found"}, 404
            if r_movie.status_code != 200:
                return {"error": "Failed to resolve movie details for soundtrack lookup"}, 502
            m_data = r_movie.json() or {}
            query_title = (m_data.get("title") or m_data.get("original_title") or "").strip()
            query_year = _extract_year(m_data.get("release_date"))

        if not query_title:
            payload = {"has_soundtrack": False, "movie_id": mid, "soundtrack": None}
            _bounded_cache_set(SOUNDTRACK_CACHE, mid, payload, max_size=250)
            return payload, 200

        candidates = []
        seen_cids = set()
        search_terms = [f"{query_title} soundtrack"]
        if query_year:
            search_terms.append(f"{query_title} original motion picture soundtrack")

        for term in search_terms:
            try:
                r = http_session.get(
                    ITUNES_SEARCH_URL,
                    params={
                        "term": term,
                        "media": "music",
                        "entity": "album",
                        "limit": 10,
                    },
                    timeout=5,
                )
                if r.status_code == 200:
                    for item in (r.json() or {}).get("results", []):
                        cid = item.get("collectionId")
                        if cid and cid not in seen_cids:
                            seen_cids.add(cid)
                            candidates.append(item)
            except Exception as e:
                logging.warning(f"iTunes soundtrack search error for '{term}': {e}")

        best_album = None
        best_score = -1.0
        for alb in candidates:
            sc = _score_soundtrack_album(alb, query_title, query_year)
            if sc > best_score:
                best_score = sc
                best_album = alb

        if not best_album or best_score < 50:
            payload = {"has_soundtrack": False, "movie_id": mid, "soundtrack": None}
            _bounded_cache_set(SOUNDTRACK_CACHE, mid, payload, max_size=250)
            return payload, 200

        collection_id = best_album.get("collectionId")
        album_title = best_album.get("collectionName") or f"{query_title} Soundtrack"
        album_artist = best_album.get("artistName") or "Various Artists"
        album_year = _extract_year(best_album.get("releaseDate"))
        art_raw = best_album.get("artworkUrl100") or ""
        artwork = art_raw.replace("100x100bb", "600x600bb") if art_raw else None
        apple_music_url = best_album.get("collectionViewUrl") or None
        track_count = int(best_album.get("trackCount") or 0)

        tracks = []
        if collection_id:
            try:
                r_lk = http_session.get(
                    ITUNES_LOOKUP_URL,
                    params={"id": collection_id, "entity": "song"},
                    timeout=5,
                )
                if r_lk.status_code == 200:
                    for row in (r_lk.json() or {}).get("results", []):
                        if row.get("wrapperType") != "track":
                            continue
                        t_name = str(row.get("trackName") or "").strip()
                        if not t_name:
                            continue
                        duration_ms = row.get("trackTimeMillis")
                        tracks.append({
                            "track_number": int(row.get("trackNumber") or (len(tracks) + 1)),
                            "title": t_name,
                            "artist": str(row.get("artistName") or album_artist).strip(),
                            "duration_ms": int(duration_ms) if duration_ms else None,
                            "duration": _format_duration(duration_ms),
                            "preview_url": row.get("previewUrl") or None,
                            "track_url": row.get("trackViewUrl") or None,
                        })
            except Exception as e:
                logging.warning(f"iTunes track lookup failed for collection {collection_id}: {e}")

        if tracks:
            tracks.sort(key=lambda t: t["track_number"])
            if track_count < len(tracks):
                track_count = len(tracks)

        spotify_direct_url = _lookup_wikidata_spotify_album(mid)
        spotify_search_url = f"https://open.spotify.com/search/{requests.utils.quote(album_title)}"

        payload = {
            "has_soundtrack": True,
            "movie_id": mid,
            "soundtrack": {
                "title": album_title,
                "artist": album_artist,
                "release_year": album_year,
                "artwork": artwork,
                "track_count": track_count,
                "source": "itunes",
                "apple_music_url": apple_music_url,
                "spotify_url": spotify_direct_url or spotify_search_url,
                "spotify_is_direct": bool(spotify_direct_url),
                "tracks": tracks,
            },
        }
        _bounded_cache_set(SOUNDTRACK_CACHE, mid, payload, max_size=250)
        return payload, 200
    except Exception as e:
        logging.error(f"Error fetching soundtrack for movie {mid}: {e}")
        return {"error": "Unable to retrieve soundtrack information right now"}, 502

@app.route('/api/movie/<int:movie_id>/soundtrack', methods=['GET', 'OPTIONS'])
def api_movie_soundtrack(movie_id):
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    title = request.args.get('title')
    year = request.args.get('year')
    payload, status_code = fetch_movie_soundtrack(movie_id, title=title, release_year=year)
    return jsonify(payload), status_code

STORY_CACHE = {}
WIKIDATA_USER_AGENT = "MovieRecommenderApp/1.0 (https://github.com/ParasRana123/Movie_Recommender)"

TRUE_EVENT_KEYWORDS = (
    "based on true story",
    "based on a true story",
    "based on true events",
    "based on real life",
    "based on real events",
    "based on real person",
    "based on real people",
    "based on memoir",
    "true story",
)

BOOK_KEYWORDS = (
    "based on novel or book",
    "based on novel",
    "based on a novel",
    "based on book",
    "based on a book",
    "based on young adult novel",
    "based on non-fiction book",
    "based on short story",
    "based on autobiography",
    "based on biography",
)

OTHER_ADAPTATION_KEYWORDS = (
    ("based on comic book", "Comic Book"),
    ("based on comic", "Comic"),
    ("based on graphic novel", "Graphic Novel"),
    ("based on manga", "Manga"),
    ("based on play or musical", "Play or Musical"),
    ("based on stage musical", "Musical"),
    ("based on play", "Play"),
    ("based on video game", "Video Game"),
    ("based on tv series", "TV Series"),
    ("based on poem", "Poem"),
)

def _classify_story_badge(source_type_label, keyword_names):
    """Derive a truthful badge strictly from verified Wikidata P31 labels and TMDB keywords."""
    kw_set = {str(k).strip().lower() for k in (keyword_names or []) if k}
    st_lower = str(source_type_label or "").strip().lower()

    if any(k in kw_set for k in TRUE_EVENT_KEYWORDS):
        return "Based on True Events", "true_events"

    if any(term in st_lower for term in ("comic", "graphic novel", "manga")):
        return "Based on a Graphic Novel" if "graphic novel" in st_lower else "Based on a Comic", "comic"
    if any(term in st_lower for term in ("video game",)):
        return "Based on a Video Game", "game"
    if any(term in st_lower for term in ("play", "musical", "theatre", "theater")):
        return "Based on a Musical" if "musical" in st_lower else "Based on a Play", "play"
    if any(term in st_lower for term in ("short story",)):
        return "Based on a Short Story", "book"
    if any(term in st_lower for term in ("poem",)):
        return "Based on a Poem", "book"
    if any(term in st_lower for term in ("non-fiction", "memoir", "biography", "autobiography", "historical event")):
        return "Based on True Events", "true_events"
    if any(term in st_lower for term in ("novel", "book", "literary work", "written work", "fiction")):
        return "Based on a Book", "book"

    if any(k in kw_set for k in BOOK_KEYWORDS):
        return "Based on a Short Story" if "based on short story" in kw_set else "Based on a Book", "book"

    for kw, label in OTHER_ADAPTATION_KEYWORDS:
        if kw in kw_set:
            article = "an" if label[0].lower() in "aeiou" else "a"
            return f"Based on {article} {label}", "other"

    if st_lower and not st_lower.startswith("q"):
        pretty = st_lower.title()
        article = "an" if pretty[0].lower() in "aeiou" else "a"
        return f"Based on {article} {pretty}", "other"

    return None, None

def _fetch_tmdb_movie_keywords(movie_id):
    try:
        url = f"{TMDB_BASE_URL}/movie/{int(movie_id)}/keywords?api_key={TMDB_API_KEY}"
        r = http_session.get(url, timeout=4)
        if r.status_code != 200:
            return []
        raw_kw = (r.json() or {}).get("keywords") or []
        return [str(k.get("name", "")).strip() for k in raw_kw if k.get("name")]
    except Exception as e:
        logging.warning(f"TMDB keywords lookup skipped for {movie_id}: {e}")
        return []

def _fetch_wikidata_based_on(movie_id, imdb_id=None):
    """Query Wikidata P144 ('based on') strictly by TMDB ID (P4947) or IMDb ID (P345)."""
    import re
    clean_imdb = str(imdb_id or "").strip()
    valid_imdb = bool(re.match(r"^tt\d+$", clean_imdb))

    match_clause = f'{{ ?film wdt:P4947 "{int(movie_id)}". }}'
    if valid_imdb:
        match_clause += f' UNION {{ ?film wdt:P345 "{clean_imdb}". }}'

    sparql = f"""
    SELECT ?source ?sourceLabel ?sourceDesc ?authorLabel ?sourceTypeLabel ?article WHERE {{
      {match_clause}
      ?film wdt:P144 ?source.
      OPTIONAL {{ ?source wdt:P50 ?author. }}
      OPTIONAL {{ ?source wdt:P170 ?author. }}
      OPTIONAL {{ ?source wdt:P31 ?sourceType. }}
      OPTIONAL {{
        ?article schema:about ?source;
                 schema:isPartOf <https://en.wikipedia.org/>.
      }}
      OPTIONAL {{
        ?source schema:description ?sourceDesc.
        FILTER(LANG(?sourceDesc) = "en")
      }}
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }}
    LIMIT 15
    """

    try:
        r = http_session.get(
            WIKIDATA_SPARQL_URL,
            params={"query": sparql, "format": "json"},
            headers={
                "User-Agent": WIKIDATA_USER_AGENT,
                "Accept": "application/sparql-results+json",
            },
            timeout=5,
        )
        if r.status_code != 200:
            logging.warning(f"Wikidata P144 lookup returned {r.status_code} for {movie_id}")
            return None
        bindings = (r.json() or {}).get("results", {}).get("bindings", [])
        if not bindings:
            return None

        source_uri = bindings[0].get("source", {}).get("value")
        if not source_uri:
            return None

        source_label = ""
        source_desc = ""
        authors = []
        type_labels = []
        article_url = ""

        for row in bindings:
            if row.get("source", {}).get("value") != source_uri:
                continue
            lbl = row.get("sourceLabel", {}).get("value", "").strip()
            if lbl and not lbl.startswith("Q") and not source_label:
                source_label = lbl
            desc = row.get("sourceDesc", {}).get("value", "").strip()
            if desc and not source_desc:
                source_desc = desc
            author = row.get("authorLabel", {}).get("value", "").strip()
            if author and not author.startswith("Q") and author not in authors:
                authors.append(author)
            t_lbl = row.get("sourceTypeLabel", {}).get("value", "").strip()
            if t_lbl and not t_lbl.startswith("Q") and t_lbl not in type_labels:
                type_labels.append(t_lbl)
            art = row.get("article", {}).get("value", "").strip()
            if art and art.startswith("https://en.wikipedia.org/wiki/") and not article_url:
                article_url = art

        if not source_label:
            return None

        preferred_order = (
            "non-fiction book",
            "historical novel",
            "fantasy novel",
            "science fiction novel",
            "novel",
            "autobiography",
            "memoir",
            "biography",
            "short story",
            "graphic novel",
            "comic book",
            "manga",
            "stage musical",
            "musical",
            "play",
            "video game",
            "poem",
            "book",
        )
        chosen_type = ""
        for pref in preferred_order:
            match = next((t for t in type_labels if pref in t.lower()), None)
            if match:
                chosen_type = match
                break
        if not chosen_type and type_labels:
            chosen_type = type_labels[0]

        return {
            "source_title": source_label,
            "source_desc": source_desc,
            "author": ", ".join(authors[:2]) if authors else None,
            "source_type": chosen_type or None,
            "wikipedia_url": article_url or None,
        }
    except Exception as e:
        logging.warning(f"Wikidata P144 lookup skipped for {movie_id}: {e}")
        return None

def _fetch_wikipedia_summary(wikipedia_url):
    """Fetch concise factual extract from Wikipedia REST API for a verified article URL."""
    if not wikipedia_url or "en.wikipedia.org/wiki/" not in wikipedia_url:
        return None, None
    try:
        page_slug = wikipedia_url.split("/wiki/", 1)[1].split("#", 1)[0]
        if not page_slug:
            return None, None
        api_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{page_slug}"
        r = http_session.get(
            api_url,
            headers={"User-Agent": WIKIDATA_USER_AGENT},
            timeout=4,
        )
        if r.status_code != 200:
            return None, wikipedia_url
        data = r.json() or {}
        extract = str(data.get("extract") or "").strip()
        canonical = (
            data.get("content_urls", {}).get("desktop", {}).get("page")
            or wikipedia_url
        )
        return (extract or None), canonical
    except Exception as e:
        logging.warning(f"Wikipedia summary skipped for {wikipedia_url}: {e}")
        return None, wikipedia_url

def fetch_movie_behind_the_story(movie_id, imdb_id=None):
    """Fetch verified adaptation/true-story origin via TMDB keywords + Wikidata P144 + Wikipedia."""
    import time
    now = time.time()
    cache_key = int(movie_id)
    cached = STORY_CACHE.get(cache_key)
    if cached and (now - cached["timestamp"] < 1800):
        return cached["data"], 200

    try:
        keywords = _fetch_tmdb_movie_keywords(cache_key)
        wikidata = _fetch_wikidata_based_on(cache_key, imdb_id=imdb_id)

        matched_keywords = [
            k for k in keywords
            if k.lower() in TRUE_EVENT_KEYWORDS
            or k.lower() in BOOK_KEYWORDS
            or any(k.lower() == pair[0] for pair in OTHER_ADAPTATION_KEYWORDS)
        ]

        badge, kind = _classify_story_badge(
            wikidata.get("source_type") if wikidata else None,
            matched_keywords,
        )

        if not wikidata and not badge:
            payload = {"has_story": False, "movie_id": cache_key, "story": None}
            _bounded_cache_set(STORY_CACHE, cache_key, payload, max_size=250)
            return payload, 200

        if wikidata:
            wiki_extract, wiki_url = _fetch_wikipedia_summary(wikidata.get("wikipedia_url"))
            description = wiki_extract or wikidata.get("source_desc") or None
            story = {
                "badge": badge or "Based on a Source Work",
                "kind": kind or "other",
                "source_title": wikidata["source_title"],
                "author": wikidata.get("author"),
                "source_type": wikidata.get("source_type"),
                "description": description,
                "wikipedia_url": wiki_url if wikidata.get("wikipedia_url") else None,
                "from_wikipedia": bool(wiki_extract),
                "origin": "wikidata_wikipedia" if wiki_extract else "wikidata",
            }
        else:
            neutral_map = {
                "Based on True Events": "TMDB lists this film as inspired by real-life events.",
                "Based on a Book": "TMDB lists this film as adapted from a book or novel.",
                "Based on a Short Story": "TMDB lists this film as adapted from a short story.",
            }
            description = neutral_map.get(
                badge,
                f"TMDB lists this film as {badge.lower()}.",
            )
            story = {
                "badge": badge,
                "kind": kind or "other",
                "source_title": None,
                "author": None,
                "source_type": None,
                "description": description,
                "wikipedia_url": None,
                "from_wikipedia": False,
                "origin": "tmdb_keywords",
            }

        payload = {"has_story": True, "movie_id": cache_key, "story": story}
        _bounded_cache_set(STORY_CACHE, cache_key, payload, max_size=250)
        return payload, 200
    except Exception as e:
        logging.error(f"Error fetching Behind the Story for {cache_key}: {e}")
        return {"error": "Unable to retrieve origin story details right now"}, 502

@app.route('/api/movie/<int:movie_id>/behind-the-story', methods=['GET', 'OPTIONS'])
def api_movie_behind_the_story(movie_id):
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    imdb_id = request.args.get('imdb_id')
    payload, status_code = fetch_movie_behind_the_story(movie_id, imdb_id=imdb_id)
    return jsonify(payload), status_code

HOVER_PREVIEW_CACHE = {}

def _pick_preview_video(videos_list):
    """Pick a YouTube Clip (prefer official) first, else Teaser. Never use a full Trailer."""
    yt_videos = [
        v for v in (videos_list or [])
        if str(v.get("site") or "").lower() == "youtube" and v.get("key")
    ]
    if not yt_videos:
        return None

    def sort_key(v):
        return (1 if v.get("official") else 0, int(v.get("size") or 0))

    clips = sorted(
        [v for v in yt_videos if str(v.get("type") or "").lower() == "clip"],
        key=sort_key,
        reverse=True,
    )
    if clips:
        chosen = clips[0]
        return {
            "key": chosen["key"],
            "type": "Clip",
            "official": bool(chosen.get("official")),
            "name": chosen.get("name") or "",
        }

    teasers = sorted(
        [v for v in yt_videos if str(v.get("type") or "").lower() == "teaser"],
        key=sort_key,
        reverse=True,
    )
    if teasers:
        chosen = teasers[0]
        return {
            "key": chosen["key"],
            "type": "Teaser",
            "official": bool(chosen.get("official")),
            "name": chosen.get("name") or "",
        }

    return None

def fetch_movie_hover_preview(movie_id=None, title=None):
    """Fetch lightweight metadata + Clip/Teaser video for Netflix-style hover previews."""
    import time
    now = time.time()

    clean_id = None
    if movie_id and str(movie_id).isdigit():
        clean_id = int(movie_id)
    clean_title = str(title or "").strip()

    if not clean_id and not clean_title:
        return {"error": "movie_id or title is required"}, 400

    cache_key = f"id:{clean_id}" if clean_id else f"t:{clean_title.lower()}"
    cached = HOVER_PREVIEW_CACHE.get(cache_key)
    if cached and (now - cached["timestamp"] < 3600):
        return cached["data"], 200

    try:
        target_id = clean_id
        if not target_id:
            r_search = http_session.get(
                f"{TMDB_BASE_URL}/search/movie?api_key={TMDB_API_KEY}&query={requests.utils.quote(clean_title)}",
                timeout=4,
            )
            if r_search.status_code != 200:
                return {"error": "Failed to resolve movie for preview"}, 502
            results = (r_search.json() or {}).get("results") or []
            if not results or not results[0].get("id"):
                return {"error": f"Preview not found for '{clean_title}'"}, 404
            target_id = int(results[0]["id"])

        r_detail = http_session.get(
            f"{TMDB_BASE_URL}/movie/{target_id}?api_key={TMDB_API_KEY}&append_to_response=videos&include_video_language=en,null",
            timeout=5,
        )
        if r_detail.status_code == 404:
            return {"error": f"Movie ID {target_id} not found"}, 404
        if r_detail.status_code != 200:
            return {"error": "Failed to fetch hover preview from TMDB"}, 502

        m = r_detail.json() or {}
        backdrop_path = m.get("backdrop_path")
        poster_path = m.get("poster_path")
        vote_avg = m.get("vote_average")
        rating = round(float(vote_avg), 1) if vote_avg else None
        genres = [g.get("name") for g in (m.get("genres") or []) if g.get("name")][:3]
        video = _pick_preview_video((m.get("videos") or {}).get("results"))

        payload = {
            "movie_id": target_id,
            "title": m.get("title") or clean_title,
            "poster": f"https://image.tmdb.org/t/p/w500{poster_path}" if poster_path else None,
            "backdrop": f"https://image.tmdb.org/t/p/w780{backdrop_path}" if backdrop_path else None,
            "vote_average": rating,
            "release_date": m.get("release_date") or "",
            "runtime": f"{m['runtime']} min" if m.get("runtime") else "",
            "genres": genres,
            "overview": m.get("overview") or "",
            "video": video,
        }
        _bounded_cache_set(HOVER_PREVIEW_CACHE, cache_key, payload, max_size=300)
        _bounded_cache_set(HOVER_PREVIEW_CACHE, f"id:{target_id}", payload, max_size=300)
        return payload, 200
    except Exception as e:
        logging.error(f"Error fetching hover preview ({cache_key}): {e}")
        return {"error": "Unable to retrieve hover preview right now"}, 502

@app.route('/api/movie/hover-preview', methods=['GET', 'OPTIONS'])
def api_movie_hover_preview():
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    movie_id = request.args.get('id')
    title = request.args.get('title')
    payload, status_code = fetch_movie_hover_preview(movie_id=movie_id, title=title)
    return jsonify(payload), status_code

@app.route('/api/movie/<path:movie_title>', methods=['GET', 'OPTIONS'])
def api_movie_details(movie_title):
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    full_data = fetch_movie_full_data(movie_title)
    if not full_data:
        return jsonify({"error": f"Movie '{movie_title}' not found in database"}), 404
    return jsonify(full_data)

@app.route('/api/actor/<actor_id>', methods=['GET', 'OPTIONS'])
def api_actor_details(actor_id):
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    try:
        actor_id_clean = escape(actor_id)
        actor_info, actor_movies = fetch_actor_from_tmdb(actor_id_clean)
        if not actor_info:
            return jsonify({"error": f"Actor '{actor_id}' not found"}), 404
        return jsonify({
            "actor": actor_info,
            "movies": actor_movies[:15]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route('/api/genres', methods=['GET', 'OPTIONS'])
def api_genres_list():
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    genres = [
        {"id": "action", "name": "Action", "image": "/images/action1.jpg", "banner": "/images/action.jpg", "description": "Fast-paced, thrilling sequences of physical feats, combat, and excitement."},
        {"id": "horror", "name": "Horror", "image": "/images/horror.jpg", "banner": "/images/horror1.jpg", "description": "Stories that aim to elicit fear, suspense, and a sense of dread with macabre and supernatural themes."},
        {"id": "romance", "name": "Romance", "image": "/images/Romance.jpg", "banner": "/images/romance1.jpg", "description": "Heartwarming and emotional stories celebrating the journey of love, connection, and relationships."},
        {"id": "mystery", "name": "Mystery", "image": "/images/mystery.jpg", "banner": "/images/mystery1.jpg", "description": "Suspenseful investigations, intricate plots, and thrilling enigmas waiting to be solved."},
        {"id": "history", "name": "History", "image": "/images/history.jpg", "banner": "/images/history1.jpg", "description": "Recounting historical events, civilization milestones, and iconic figures that shaped our world."},
        {"id": "thriller", "name": "Thriller", "image": "/images/Thriller.jpg", "banner": "/images/thriller1.jpg", "description": "Edge-of-your-seat excitement, suspenseful plots, and psychological tension."},
        {"id": "comedy", "name": "Comedy", "image": "/images/Comedy.jpg", "banner": "/images/comedy1.jpg", "description": "Lighthearted entertainment, wit, and humor crafted to bring laughter and joy."},
        {"id": "fantasy", "name": "Fantasy", "image": "/images/fantasy.jpg", "banner": "/images/fantasy1.jpg", "description": "Imaginative realms, magic, mythical creatures, and wondrous supernatural adventures."},
        {"id": "adventure", "name": "Adventure", "image": "/images/Adventure.jpg", "banner": "/images/adventure1.jpg", "description": "Epic quests, daring expeditions, and heroic feats in exotic environments."},
        {"id": "documentary", "name": "Documentary", "image": "/images/Documentary.jpg", "banner": "/images/documentary1.jpg", "description": "Factual stories, real-world issues, nature wonders, and thought-provoking insights."},
        {"id": "sci_fi", "name": "Sci-Fi", "image": "/images/Sci-Fi.jpg", "banner": "/images/sci-fi1.jpg", "description": "Futuristic concepts, space exploration, cutting-edge technology, and mind-bending speculative realities."}
    ]
    return jsonify(genres)

@app.route('/api/genres/<genre_name>', methods=['GET', 'OPTIONS'])
def api_genre_movies(genre_name):
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    clean_genre = genre_name.lower().replace("-", "_")
    csv_file = get_csv_path(f"{clean_genre}.csv")
    if not os.path.exists(csv_file):
        return jsonify({"error": f"Genre '{genre_name}' not found"}), 404

    try:
        df = pd.read_csv(csv_file)
        titles = df['movie_title'].dropna().tolist()[:25]
        
        # Enrich top 15 with TMDB posters & ratings
        enriched = []
        for t in titles[:15]:
            try:
                r_s = http_session.get(f"{TMDB_BASE_URL}/search/movie?api_key={TMDB_API_KEY}&query={requests.utils.quote(str(t))}", timeout=2.5)
                if r_s.status_code == 200:
                    res = r_s.json().get('results', [])
                    if res and res[0].get('poster_path'):
                        enriched.append({
                            "title": t,
                            "poster": f"https://image.tmdb.org/t/p/w500{res[0]['poster_path']}",
                            "vote_average": f"{round(float(res[0].get('vote_average', 0)), 1)}" if res[0].get('vote_average') else "N/A"
                        })
                    else:
                        enriched.append({
                            "title": t,
                            "poster": "https://via.placeholder.com/240x360?text=No+Poster",
                            "vote_average": "N/A"
                        })
                else:
                    enriched.append({"title": t, "poster": "https://via.placeholder.com/240x360?text=No+Poster", "vote_average": "N/A"})
            except Exception:
                enriched.append({"title": t, "poster": "https://via.placeholder.com/240x360?text=No+Poster", "vote_average": "N/A"})

        return jsonify({
            "genre": genre_name,
            "movies": enriched
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

TRENDING_CACHE = {"timestamp": 0, "data": []}
UPCOMING_CACHE = {"timestamp": 0, "data": []}
PEOPLE_CACHE = {"timestamp": 0, "data": []}

@app.route('/api/trending', methods=['GET', 'OPTIONS'])
def api_trending_movies():
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    global TRENDING_CACHE
    import time
    now = time.time()
    if TRENDING_CACHE["data"] and (now - TRENDING_CACHE["timestamp"] < 1800):
        return jsonify(TRENDING_CACHE["data"])
    try:
        r = http_session.get(f"{TMDB_BASE_URL}/trending/movie/week?api_key={TMDB_API_KEY}", timeout=4)
        if r.status_code == 200:
            results = r.json().get('results', [])
            formatted = [
                {
                    "id": m.get("id"),
                    "title": m.get("title"),
                    "poster": f"https://image.tmdb.org/t/p/w500{m.get('poster_path')}" if m.get('poster_path') else None,
                    "backdrop": f"https://image.tmdb.org/t/p/w780{m.get('backdrop_path')}" if m.get('backdrop_path') else None,
                    "rating": round(float(m.get("vote_average", 0)), 1),
                    "release_date": m.get("release_date"),
                    "overview": m.get("overview")
                }
                for m in results if m.get("title") and m.get("poster_path")
            ]
            if formatted:
                TRENDING_CACHE = {"timestamp": now, "data": formatted}
                return jsonify(formatted)
    except Exception as e:
        logging.error(f"Error fetching trending movies: {e}")
    return jsonify(TRENDING_CACHE["data"])

@app.route('/api/upcoming', methods=['GET', 'OPTIONS'])
def api_upcoming_movies():
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    global UPCOMING_CACHE
    import time
    now = time.time()
    if UPCOMING_CACHE["data"] and (now - UPCOMING_CACHE["timestamp"] < 1800):
        return jsonify(UPCOMING_CACHE["data"])
    try:
        r = http_session.get(f"{TMDB_BASE_URL}/movie/upcoming?api_key={TMDB_API_KEY}&language=en-US&page=1", timeout=4)
        if r.status_code == 200:
            results = r.json().get('results', [])
            formatted = [
                {
                    "id": m.get("id"),
                    "title": m.get("title"),
                    "poster": f"https://image.tmdb.org/t/p/w500{m.get('poster_path')}" if m.get('poster_path') else None,
                    "backdrop": f"https://image.tmdb.org/t/p/w780{m.get('backdrop_path')}" if m.get('backdrop_path') else None,
                    "rating": round(float(m.get("vote_average", 0)), 1),
                    "release_date": m.get("release_date"),
                    "overview": m.get("overview")
                }
                for m in results if m.get("title") and m.get("poster_path")
            ]
            if formatted:
                UPCOMING_CACHE = {"timestamp": now, "data": formatted}
                return jsonify(formatted)
    except Exception as e:
        logging.error(f"Error fetching upcoming movies: {e}")
    return jsonify(UPCOMING_CACHE["data"])

@app.route('/api/trending-people', methods=['GET', 'OPTIONS'])
def api_trending_people():
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    global PEOPLE_CACHE
    import time
    now = time.time()
    if PEOPLE_CACHE["data"] and (now - PEOPLE_CACHE["timestamp"] < 1800):
        return jsonify(PEOPLE_CACHE["data"])
    try:
        r = http_session.get(f"{TMDB_BASE_URL}/trending/person/week?api_key={TMDB_API_KEY}&language=en-US", timeout=4)
        if r.status_code == 200:
            results = r.json().get('results', [])
            formatted = [
                {
                    "id": p.get("id"),
                    "name": p.get("name"),
                    "profile": f"https://image.tmdb.org/t/p/w500{p.get('profile_path')}" if p.get('profile_path') else "https://via.placeholder.com/250x250?text=No+Photo",
                    "known_for_department": p.get("known_for_department", "Acting"),
                    "known_for": [m.get("title") or m.get("name") for m in p.get("known_for", []) if m.get("title") or m.get("name")]
                }
                for p in results if p.get("name") and p.get("profile_path")
            ]
            if formatted:
                PEOPLE_CACHE = {"timestamp": now, "data": formatted}
                return jsonify(formatted)
    except Exception as e:
        logging.error(f"Error fetching trending people: {e}")
    return jsonify(PEOPLE_CACHE["data"])

@app.route('/api/top-movies', methods=['GET', 'OPTIONS'])
def api_top_movies():
    if request.method == 'OPTIONS':
        return jsonify({"status": "ok"}), 200
    curated = [
        "Avatar", "The Dark Knight", "Inception", "Interstellar", 
        "Avengers: Endgame", "Titanic", "Gladiator", "Pulp Fiction", 
        "The Matrix", "Spider-Man: Into the Spider-Verse"
    ]
    movies_data = []
    for t in curated:
        try:
            r = http_session.get(f"{TMDB_BASE_URL}/search/movie?api_key={TMDB_API_KEY}&query={requests.utils.quote(t)}", timeout=2.5)
            if r.status_code == 200:
                res = r.json().get('results', [])
                if res and res[0].get('poster_path'):
                    movies_data.append({
                        "title": t,
                        "poster": f"https://image.tmdb.org/t/p/w500{res[0]['poster_path']}",
                        "vote_average": f"{round(float(res[0].get('vote_average', 0)), 1)}"
                    })
        except Exception:
            pass
    return jsonify(movies_data)

if __name__ == '__main__':
    app.run(port=5000, debug=True)