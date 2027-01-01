const API_BASE = import.meta.env.VITE_API_URL 
  ? `${import.meta.env.VITE_API_URL.replace(/\/$/, '')}/api` 
  : '/api';

const RETRYABLE_STATUS_CODES = new Set([502, 503, 504]);

/**
 * Retries once after a short delay on transient network / Render cold-start errors.
 * Never retries 4xx responses or aborted requests.
 */
async function fetchWithRetry(url, options = {}, { retries = 1, delayMs = 1200 } = {}) {
  let attempt = 0;
  while (true) {
    try {
      const res = await fetch(url, options);
      if (RETRYABLE_STATUS_CODES.has(res.status) && attempt < retries) {
        attempt += 1;
        await new Promise((resolve) => setTimeout(resolve, delayMs));
        continue;
      }
      return res;
    } catch (err) {
      if (err?.name === 'AbortError' || attempt >= retries) {
        throw err;
      }
      attempt += 1;
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }
}

// In-memory cache & in-flight deduplication for movie images
const MOVIE_IMAGES_CACHE = new Map();
const MOVIE_IMAGES_INFLIGHT = new Map();
const MOVIE_IMAGES_TTL_MS = 30 * 60 * 1000;

/**
 * Fetch movie backdrops, posters, and logos from backend TMDB proxy.
 * Uses TTL caching and in-flight deduplication to prevent duplicate calls.
 */
export async function fetchMovieImages(movieId, { forceRefresh = false } = {}) {
  const key = movieId ? String(movieId).trim() : '';
  if (!key || !/^\d+$/.test(key)) {
    throw new Error('A valid numeric movie ID is required to fetch images');
  }

  if (!forceRefresh) {
    const cached = MOVIE_IMAGES_CACHE.get(key);
    if (cached && Date.now() - cached.timestamp < MOVIE_IMAGES_TTL_MS) {
      return cached.data;
    }
    const inflight = MOVIE_IMAGES_INFLIGHT.get(key);
    if (inflight) {
      return inflight;
    }
  }

  const request = (async () => {
    try {
      const res = await fetch(`${API_BASE}/movie/${encodeURIComponent(key)}/images`);
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.error || 'Failed to fetch movie images');
      }
      const data = await res.json();
      const normalized = {
        movie_id: data.movie_id ?? Number(key),
        backdrops: Array.isArray(data.backdrops) ? data.backdrops : [],
        posters: Array.isArray(data.posters) ? data.posters : [],
        logos: Array.isArray(data.logos) ? data.logos : [],
      };
      MOVIE_IMAGES_CACHE.set(key, { timestamp: Date.now(), data: normalized });
      return normalized;
    } finally {
      MOVIE_IMAGES_INFLIGHT.delete(key);
    }
  })();

  MOVIE_IMAGES_INFLIGHT.set(key, request);
  return request;
}

// In-memory cache & in-flight deduplication for movie franchise timelines
const MOVIE_FRANCHISE_CACHE = new Map();
const MOVIE_FRANCHISE_INFLIGHT = new Map();
const MOVIE_FRANCHISE_TTL_MS = 30 * 60 * 1000;

/**
 * Fetch a movie's franchise/collection or shared cinematic universe timeline.
 * Returns { has_franchise: boolean, movie_id: number, franchise: object | null }.
 */
export async function fetchMovieFranchise(movieId, { collectionId = null, forceRefresh = false } = {}) {
  const key = movieId ? String(movieId).trim() : '';
  if (!key || !/^\d+$/.test(key)) {
    throw new Error('A valid numeric movie ID is required to fetch franchise data');
  }

  if (!forceRefresh) {
    const cached = MOVIE_FRANCHISE_CACHE.get(key);
    if (cached && Date.now() - cached.timestamp < MOVIE_FRANCHISE_TTL_MS) {
      return cached.data;
    }
    const inflight = MOVIE_FRANCHISE_INFLIGHT.get(key);
    if (inflight) {
      return inflight;
    }
  }

  const query = collectionId && /^\d+$/.test(String(collectionId))
    ? `?collection_id=${encodeURIComponent(String(collectionId))}`
    : '';

  const request = (async () => {
    try {
      const res = await fetch(`${API_BASE}/movie/${encodeURIComponent(key)}/franchise${query}`);
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.error || 'Failed to fetch franchise timeline');
      }
      const data = await res.json();
      const normalized = {
        has_franchise: Boolean(data.has_franchise && data.franchise),
        movie_id: data.movie_id ?? Number(key),
        franchise: data.franchise || null,
      };
      MOVIE_FRANCHISE_CACHE.set(key, { timestamp: Date.now(), data: normalized });
      return normalized;
    } finally {
      MOVIE_FRANCHISE_INFLIGHT.delete(key);
    }
  })();

  MOVIE_FRANCHISE_INFLIGHT.set(key, request);
  return request;
}

// In-memory cache & in-flight deduplication for movie soundtracks
const MOVIE_SOUNDTRACK_CACHE = new Map();
const MOVIE_SOUNDTRACK_INFLIGHT = new Map();
const MOVIE_SOUNDTRACK_TTL_MS = 60 * 60 * 1000;

/**
 * Fetch movie soundtrack metadata, Spotify link, Apple Music link, and tracklist.
 * Passes title and releaseYear to avoid mismatched remakes.
 */
export async function fetchMovieSoundtrack(
  movieId,
  { title = '', releaseYear = '', forceRefresh = false } = {}
) {
  const key = movieId ? String(movieId).trim() : '';
  if (!key || !/^\d+$/.test(key)) {
    throw new Error('A valid numeric movie ID is required to fetch soundtrack data');
  }

  if (!forceRefresh) {
    const cached = MOVIE_SOUNDTRACK_CACHE.get(key);
    if (cached && Date.now() - cached.timestamp < MOVIE_SOUNDTRACK_TTL_MS) {
      return cached.data;
    }
    const inflight = MOVIE_SOUNDTRACK_INFLIGHT.get(key);
    if (inflight) {
      return inflight;
    }
  }

  const params = new URLSearchParams();
  if (title) params.set('title', title);
  if (releaseYear) params.set('year', String(releaseYear).slice(0, 4));
  const queryString = params.toString() ? `?${params.toString()}` : '';

  const request = (async () => {
    try {
      const res = await fetch(`${API_BASE}/movie/${encodeURIComponent(key)}/soundtrack${queryString}`);
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.error || 'Failed to fetch soundtrack data');
      }
      const data = await res.json();
      const normalized = {
        has_soundtrack: Boolean(data.has_soundtrack && data.soundtrack),
        movie_id: data.movie_id ?? Number(key),
        soundtrack: data.soundtrack || null,
      };
      MOVIE_SOUNDTRACK_CACHE.set(key, { timestamp: Date.now(), data: normalized });
      return normalized;
    } finally {
      MOVIE_SOUNDTRACK_INFLIGHT.delete(key);
    }
  })();

  MOVIE_SOUNDTRACK_INFLIGHT.set(key, request);
  return request;
}

// In-memory cache & in-flight deduplication for Behind the Story metadata
const MOVIE_STORY_CACHE = new Map();
const MOVIE_STORY_INFLIGHT = new Map();
const MOVIE_STORY_TTL_MS = 30 * 60 * 1000;

/**
 * Fetch verified adaptation / true-story metadata for a movie (TMDB keywords + Wikidata P144).
 */
export async function fetchMovieBehindTheStory(
  movieId,
  { imdbId = '', forceRefresh = false } = {}
) {
  const key = movieId ? String(movieId).trim() : '';
  if (!key || !/^\d+$/.test(key)) {
    throw new Error('A valid numeric movie ID is required to fetch origin story');
  }

  if (!forceRefresh) {
    const cached = MOVIE_STORY_CACHE.get(key);
    if (cached && Date.now() - cached.timestamp < MOVIE_STORY_TTL_MS) {
      return cached.data;
    }
    const inflight = MOVIE_STORY_INFLIGHT.get(key);
    if (inflight) {
      return inflight;
    }
  }

  const query = imdbId && /^tt\d+$/.test(String(imdbId).trim())
    ? `?imdb_id=${encodeURIComponent(String(imdbId).trim())}`
    : '';

  const request = (async () => {
    try {
      const res = await fetch(`${API_BASE}/movie/${encodeURIComponent(key)}/behind-the-story${query}`);
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.error || 'Failed to fetch origin story');
      }
      const data = await res.json();
      const normalized = {
        has_story: Boolean(data.has_story && data.story),
        movie_id: data.movie_id ?? Number(key),
        story: data.story || null,
      };
      MOVIE_STORY_CACHE.set(key, { timestamp: Date.now(), data: normalized });
      return normalized;
    } finally {
      MOVIE_STORY_INFLIGHT.delete(key);
    }
  })();

  MOVIE_STORY_INFLIGHT.set(key, request);
  return request;
}

// In-memory cache & in-flight deduplication for Netflix-style hover previews
const HOVER_PREVIEW_CACHE = new Map();
const HOVER_PREVIEW_INFLIGHT = new Map();
const HOVER_PREVIEW_TTL_MS = 60 * 60 * 1000;

/**
 * Fetch lightweight metadata + Clip/Teaser video for a movie hover preview.
 * Accepts either numeric movieId or movie title (fetched lazily only on hover).
 */
export async function fetchMovieHoverPreview({ movieId = null, title = '' } = {}) {
  const cleanId = movieId && /^\d+$/.test(String(movieId).trim()) ? String(movieId).trim() : '';
  const cleanTitle = String(title || '').trim();
  if (!cleanId && !cleanTitle) {
    throw new Error('movieId or title is required for hover preview');
  }

  const cacheKey = cleanId ? `id:${cleanId}` : `t:${cleanTitle.toLowerCase()}`;
  const cached = HOVER_PREVIEW_CACHE.get(cacheKey);
  if (cached && Date.now() - cached.timestamp < HOVER_PREVIEW_TTL_MS) {
    return cached.data;
  }
  const inflight = HOVER_PREVIEW_INFLIGHT.get(cacheKey);
  if (inflight) {
    return inflight;
  }

  const params = new URLSearchParams();
  if (cleanId) params.set('id', cleanId);
  if (cleanTitle) params.set('title', cleanTitle);

  const request = (async () => {
    try {
      const res = await fetch(`${API_BASE}/movie/hover-preview?${params.toString()}`);
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.error || 'Failed to fetch hover preview');
      }
      const data = await res.json();
      HOVER_PREVIEW_CACHE.set(cacheKey, { timestamp: Date.now(), data });
      if (data?.movie_id) {
        HOVER_PREVIEW_CACHE.set(`id:${data.movie_id}`, { timestamp: Date.now(), data });
      }
      return data;
    } finally {
      HOVER_PREVIEW_INFLIGHT.delete(cacheKey);
    }
  })();

  HOVER_PREVIEW_INFLIGHT.set(cacheKey, request);
  return request;
}

/**
 * Fetch suggestions list for autocomplete
 */
export async function fetchSuggestions() {
  try {
    const res = await fetchWithRetry(`${API_BASE}/suggestions`);
    if (!res.ok) throw new Error('Failed to fetch suggestions');
    return await res.json();
  } catch (err) {
    console.error('Error in fetchSuggestions:', err);
    return [];
  }
}

/**
 * Fetch full movie recommendations & metadata
 */
export async function fetchRecommendations(title) {
  try {
    const res = await fetchWithRetry(`${API_BASE}/recommend`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ title, name: title })
    });
    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || 'Movie not found in database');
    }
    return await res.json();
  } catch (err) {
    console.error('Error in fetchRecommendations:', err);
    throw err;
  }
}

/**
 * Fetch movie details by title
 */
export async function fetchMovieDetails(title) {
  try {
    const res = await fetchWithRetry(`${API_BASE}/movie/${encodeURIComponent(title)}`);
    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || 'Movie details not found');
    }
    return await res.json();
  } catch (err) {
    console.error('Error in fetchMovieDetails:', err);
    throw err;
  }
}

const ACTOR_IMAGES_CACHE = new Map();
const ACTOR_IMAGES_INFLIGHT = new Map();
const ACTOR_COSTARS_CACHE = new Map();
const ACTOR_COSTARS_INFLIGHT = new Map();
const ACTOR_SEARCH_CACHE = new Map();
const ACTOR_CONNECTION_CACHE = new Map();
const ACTOR_EXTRA_TTL_MS = 30 * 60 * 1000;
const ACTOR_COSTARS_TTL_MS = 60 * 60 * 1000;
const ACTOR_SEARCH_TTL_MS = 10 * 60 * 1000;

/**
 * Search TMDB people for actor connection suggestions (excludes current actor).
 * Supports AbortSignal so rapid typing cancels stale requests.
 */
export async function searchActors(query, { excludeId = null, signal } = {}) {
  const cleanQuery = String(query || '').trim();
  if (cleanQuery.length < 2) return [];

  const excludeKey = excludeId ? String(excludeId).trim() : '';
  const cacheKey = `${cleanQuery.toLowerCase()}::${excludeKey}`;
  const cached = ACTOR_SEARCH_CACHE.get(cacheKey);
  if (cached && Date.now() - cached.timestamp < ACTOR_SEARCH_TTL_MS) {
    return cached.data;
  }

  const params = new URLSearchParams({ q: cleanQuery });
  if (excludeKey) params.set('exclude', excludeKey);

  const res = await fetch(`${API_BASE}/actors/search?${params.toString()}`, { signal });
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.error || 'Failed to search actors');
  }
  const data = await res.json();
  const results = Array.isArray(data.results) ? data.results : [];
  ACTOR_SEARCH_CACHE.set(cacheKey, { timestamp: Date.now(), data: results });
  return results;
}

/**
 * Find direct or 1-hop indirect movie connection between two actors.
 * Uses symmetric TTL caching and supports AbortSignal cancellation.
 */
export async function fetchActorConnection(actorId, targetId, { signal, forceRefresh = false } = {}) {
  const aKey = actorId ? String(actorId).trim() : '';
  const bKey = targetId ? String(targetId).trim() : '';
  if (!/^\d+$/.test(aKey) || !/^\d+$/.test(bKey)) {
    throw new Error('Valid numeric actor IDs are required');
  }

  const aNum = Number(aKey);
  const bNum = Number(bKey);
  const pairKey = aNum < bNum ? `${aNum}:${bNum}` : `${bNum}:${aNum}`;

  if (!forceRefresh) {
    const cached = ACTOR_CONNECTION_CACHE.get(pairKey);
    if (cached && Date.now() - cached.timestamp < ACTOR_EXTRA_TTL_MS) {
      const data = cached.data;
      if (Number(data?.actor_a?.id) === aNum) return data;
      // Flip symmetrically when cached in opposite order
      const flipped = {
        ...data,
        actor_a: data.actor_b,
        actor_b: data.actor_a
      };
      if (data.type === 'indirect') {
        flipped.movie_1 = data.movie_2;
        flipped.movie_2 = data.movie_1;
      }
      return flipped;
    }
  }

  const res = await fetch(
    `${API_BASE}/actor/${encodeURIComponent(aKey)}/connection/${encodeURIComponent(bKey)}`,
    { signal }
  );
  if (!res.ok) {
    const errorData = await res.json().catch(() => ({}));
    throw new Error(errorData.error || 'Could not check actor connection');
  }
  const data = await res.json();
  ACTOR_CONNECTION_CACHE.set(pairKey, { timestamp: Date.now(), data });
  return data;
}

/**
 * Fetch profile photos (max 20) for an actor from backend TMDB proxy.
 */
export async function fetchActorImages(actorId, { forceRefresh = false } = {}) {
  const key = actorId ? String(actorId).trim() : '';
  if (!key || !/^\d+$/.test(key)) {
    throw new Error('A valid numeric actor ID is required to fetch photos');
  }

  if (!forceRefresh) {
    const cached = ACTOR_IMAGES_CACHE.get(key);
    if (cached && Date.now() - cached.timestamp < ACTOR_EXTRA_TTL_MS) {
      return cached.data;
    }
    const inflight = ACTOR_IMAGES_INFLIGHT.get(key);
    if (inflight) {
      return inflight;
    }
  }

  const request = (async () => {
    try {
      const res = await fetch(`${API_BASE}/actor/${encodeURIComponent(key)}/images`);
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.error || 'Failed to fetch actor images');
      }
      const data = await res.json();
      const normalized = {
        person_id: data.person_id ?? Number(key),
        photos: Array.isArray(data.photos) ? data.photos : [],
      };
      ACTOR_IMAGES_CACHE.set(key, { timestamp: Date.now(), data: normalized });
      return normalized;
    } finally {
      ACTOR_IMAGES_INFLIGHT.delete(key);
    }
  })();

  ACTOR_IMAGES_INFLIGHT.set(key, request);
  return request;
}

/**
 * Fetch top 10 frequent co-stars (2+ shared movies) for an actor from backend TMDB proxy.
 */
export async function fetchActorFrequentCostars(actorId, { forceRefresh = false } = {}) {
  const key = actorId ? String(actorId).trim() : '';
  if (!key || !/^\d+$/.test(key)) {
    throw new Error('A valid numeric actor ID is required to fetch co-stars');
  }

  if (!forceRefresh) {
    const cached = ACTOR_COSTARS_CACHE.get(key);
    if (cached && Date.now() - cached.timestamp < ACTOR_COSTARS_TTL_MS) {
      return cached.data;
    }
    const inflight = ACTOR_COSTARS_INFLIGHT.get(key);
    if (inflight) {
      return inflight;
    }
  }

  const request = (async () => {
    try {
      const res = await fetch(`${API_BASE}/actor/${encodeURIComponent(key)}/frequent-costars`);
      if (!res.ok) {
        const errorData = await res.json().catch(() => ({}));
        throw new Error(errorData.error || 'Failed to fetch frequent co-stars');
      }
      const data = await res.json();
      const normalized = {
        actor_id: data.actor_id ?? Number(key),
        costars: Array.isArray(data.costars) ? data.costars : [],
        analyzed_movies: Number(data.analyzed_movies || 0),
        total_eligible_movies: Number(data.total_eligible_movies || 0),
        is_capped: Boolean(data.is_capped),
      };
      ACTOR_COSTARS_CACHE.set(key, { timestamp: Date.now(), data: normalized });
      return normalized;
    } finally {
      ACTOR_COSTARS_INFLIGHT.delete(key);
    }
  })();

  ACTOR_COSTARS_INFLIGHT.set(key, request);
  return request;
}

/**
 * Fetch actor details & filmography
 */
export async function fetchActorDetails(actorId) {
  try {
    const res = await fetch(`${API_BASE}/actor/${encodeURIComponent(actorId)}`);
    if (!res.ok) {
      const errorData = await res.json().catch(() => ({}));
      throw new Error(errorData.error || 'Actor details not found');
    }
    return await res.json();
  } catch (err) {
    console.error('Error in fetchActorDetails:', err);
    throw err;
  }
}

/**
 * Fetch genres list
 */
export async function fetchGenres() {
  try {
    const res = await fetch(`${API_BASE}/genres`);
    if (!res.ok) throw new Error('Failed to fetch genres');
    return await res.json();
  } catch (err) {
    console.error('Error in fetchGenres:', err);
    return [];
  }
}

/**
 * Fetch movies for a specific genre
 */
export async function fetchGenreMovies(genreName) {
  try {
    const res = await fetch(`${API_BASE}/genres/${encodeURIComponent(genreName)}`);
    if (!res.ok) throw new Error(`Failed to fetch movies for genre ${genreName}`);
    return await res.json();
  } catch (err) {
    console.error('Error in fetchGenreMovies:', err);
    throw err;
  }
}

/**
 * Fetch trending movies
 */
export async function fetchTrendingMovies() {
  try {
    const res = await fetchWithRetry(`${API_BASE}/trending`);
    if (!res.ok) throw new Error('Failed to fetch trending movies');
    return await res.json();
  } catch (err) {
    console.error('Error in fetchTrendingMovies:', err);
    return [];
  }
}

/**
 * Fetch upcoming movies
 */
export async function fetchUpcomingMovies() {
  try {
    const res = await fetchWithRetry(`${API_BASE}/upcoming`);
    if (!res.ok) throw new Error('Failed to fetch upcoming movies');
    return await res.json();
  } catch (err) {
    console.error('Error in fetchUpcomingMovies:', err);
    return [];
  }
}

/**
 * Fetch curated top movies
 */
export async function fetchTopMovies() {
  try {
    const res = await fetch(`${API_BASE}/top-movies`);
    if (!res.ok) throw new Error('Failed to fetch top movies');
    return await res.json();
  } catch (err) {
    console.error('Error in fetchTopMovies:', err);
    return [];
  }
}

/**
 * Fetch trending actors & actresses
 */
export async function fetchTrendingPeople() {
  try {
    const res = await fetchWithRetry(`${API_BASE}/trending-people`);
    if (!res.ok) throw new Error('Failed to fetch trending people');
    return await res.json();
  } catch (err) {
    console.error('Error in fetchTrendingPeople:', err);
    return [];
  }
}
