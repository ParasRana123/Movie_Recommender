import React, { useEffect, useMemo, useState } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import { ChevronDown, ChevronUp, Film, Star } from 'lucide-react';
import Navbar from '../components/Navbar';
import Loader from '../components/Loader';
import ActorHero from '../components/ActorHero';
import ActorAboutSection from '../components/ActorAboutSection';
import ActorPhotoGallery from '../components/ActorPhotoGallery';
import ActorCareerTimeline from '../components/ActorCareerTimeline';
import ActorFrequentCostars from '../components/ActorFrequentCostars';
import ActorConnection from '../components/ActorConnection';
import { fetchActorDetails, fetchMovieImages } from '../api/movieApi';
import { useTheme } from '../context/ThemeContext';
import {
  computeActorStats,
  getTopRatedMovies,
  isUsableImageUrl,
  parseNumericRating,
  parseReleaseYear
} from '../utils/actorHelpers';

const INITIAL_VISIBLE_MOVIES = 10;

const SORT_TABS = [
  { id: 'popular', label: 'Popular' },
  { id: 'newest', label: 'Newest' },
  { id: 'top_rated', label: 'Top Rated' }
];

const pickBestBackdrop = (imagesData) => {
  const backdrops = Array.isArray(imagesData?.backdrops) ? imagesData.backdrops : [];
  if (backdrops.length === 0) return '';

  // Prefer high-resolution widescreen backdrops (no text preferred when available)
  const candidates = [...backdrops].sort((a, b) => {
    const aTextless = !a?.iso_639_1 ? 1 : 0;
    const bTextless = !b?.iso_639_1 ? 1 : 0;
    if (bTextless !== aTextless) return bTextless - aTextless;
    return (b?.width || 0) - (a?.width || 0);
  });

  const chosen = candidates[0];
  if (chosen?.original_url) return chosen.original_url;
  if (chosen?.w1280_url) return chosen.w1280_url;
  if (chosen?.file_path) return `https://image.tmdb.org/t/p/original${chosen.file_path}`;
  return '';
};

export default function ActorPage() {
  const { actorId } = useParams();
  const navigate = useNavigate();
  const { isDark } = useTheme();

  const [fetchedState, setFetchedState] = useState({
    id: '',
    actor: null,
    movies: [],
    error: false
  });
  const [heroBackdropUrl, setHeroBackdropUrl] = useState('');
  const [activeSort, setActiveSort] = useState('popular');
  const [showAllMovies, setShowAllMovies] = useState(false);
  const [brokenPosters, setBrokenPosters] = useState(() => new Set());

  useEffect(() => {
    if (!actorId) return undefined;
    let isMounted = true;
    window.scrollTo({ top: 0, behavior: 'auto' });

    fetchActorDetails(actorId)
      .then((data) => {
        if (!isMounted) return;
        setFetchedState({
          id: actorId,
          actor: data.actor || null,
          movies: Array.isArray(data.movies) ? data.movies : [],
          error: !data.actor
        });
        setActiveSort('popular');
        setShowAllMovies(false);
        setBrokenPosters(new Set());
        setHeroBackdropUrl('');
        window.scrollTo({ top: 0, behavior: 'auto' });
      })
      .catch((err) => {
        if (!isMounted) return;
        console.error(err);
        setFetchedState({ id: actorId, actor: null, movies: [], error: true });
      });

    return () => {
      isMounted = false;
    };
  }, [actorId]);

  const isCurrent = fetchedState.id === actorId;
  const loading = Boolean(actorId && !isCurrent);
  const error = !actorId || (isCurrent && fetchedState.error);
  const actorData = isCurrent ? fetchedState.actor : null;
  const movies = useMemo(
    () => (isCurrent ? fetchedState.movies : []),
    [isCurrent, fetchedState.movies]
  );

  const stats = useMemo(() => computeActorStats(movies), [movies]);
  const careerHighlights = useMemo(() => getTopRatedMovies(movies, 6), [movies]);
  const resolvedActorId = actorData?.id || null;
  const topRatedMovieId = careerHighlights[0]?.id || movies[0]?.id || null;

  // Fetch a widescreen backdrop from the actor's top-rated movie using existing cached endpoint
  useEffect(() => {
    if (!topRatedMovieId || !/^\d+$/.test(String(topRatedMovieId))) {
      return undefined;
    }
    let cancelled = false;

    fetchMovieImages(topRatedMovieId)
      .then((imagesData) => {
        if (cancelled) return;
        const url = pickBestBackdrop(imagesData);
        if (url) setHeroBackdropUrl(url);
      })
      .catch(() => {
        // Fallback to ambient actor portrait handled cleanly inside ActorHero
      });

    return () => {
      cancelled = true;
    };
  }, [topRatedMovieId]);

  const sortedMovies = useMemo(() => {
    if (movies.length === 0) return [];
    if (activeSort === 'popular') {
      // Backend already sorts credits by (vote_count, popularity) descending
      return movies;
    }

    const copy = [...movies];
    if (activeSort === 'newest') {
      copy.sort((a, b) => {
        const yearA = parseReleaseYear(a?.release_year);
        const yearB = parseReleaseYear(b?.release_year);
        if (yearA === null && yearB === null) return 0;
        if (yearA === null) return 1;
        if (yearB === null) return -1;
        return yearB - yearA;
      });
      return copy;
    }

    // top_rated
    copy.sort((a, b) => {
      const ratingA = parseNumericRating(a?.rating);
      const ratingB = parseNumericRating(b?.rating);
      if (ratingA === null && ratingB === null) return 0;
      if (ratingA === null) return 1;
      if (ratingB === null) return -1;
      return ratingB - ratingA;
    });
    return copy;
  }, [movies, activeSort]);

  const visibleMovies = showAllMovies
    ? sortedMovies
    : sortedMovies.slice(0, INITIAL_VISIBLE_MOVIES);
  const hasMoreMovies = sortedMovies.length > INITIAL_VISIBLE_MOVIES;

  const handleSortChange = (tabId) => {
    setActiveSort(tabId);
    setShowAllMovies(false);
  };

  const handlePosterError = (key) => {
    setBrokenPosters((prev) => {
      if (prev.has(key)) return prev;
      const next = new Set(prev);
      next.add(key);
      return next;
    });
  };

  const headingColor = isDark ? '#ffffff' : '#333333';

  return (
    <div id="content" className="actor-page">
      <Navbar onSearchMovie={(title) => navigate(`/movie/${encodeURIComponent(title)}`)} />

      {loading && <Loader />}

      {error && !loading && (
        <div className="fail actor-error-state">
          <h3 style={{ color: headingColor }}>Sorry! Actor details could not be loaded.</h3>
        </div>
      )}

      {actorData && !loading && (
        <main id="actor-main-content" className="actor-main-content">
          {/* 1. Hero Banner */}
          <ActorHero
            actorData={actorData}
            stats={stats}
            backdropUrl={heroBackdropUrl}
          />

          {/* 2. About the Actor (Biography + Quick Facts + Career Highlights) */}
          <ActorAboutSection
            actorData={actorData}
            stats={stats}
            careerHighlights={careerHighlights}
            headingColor={headingColor}
          />

          {/* 3. Photo Gallery (between About the Actor and Career Timeline) */}
          {resolvedActorId && (
            <ActorPhotoGallery
              key={`actor-gallery-${resolvedActorId}`}
              actorId={resolvedActorId}
              actorName={actorData.name}
            />
          )}

          {/* 4. Career Timeline (between Photo Gallery and Frequent Co-stars) */}
          <ActorCareerTimeline
            key={`actor-timeline-${resolvedActorId || actorId}`}
            movies={movies}
            actorName={actorData.name}
          />

          {/* 5. Frequent Co-stars (between Career Timeline and Actor Connection) */}
          {resolvedActorId && (
            <ActorFrequentCostars
              key={`actor-costars-${resolvedActorId}`}
              actorId={resolvedActorId}
              actorName={actorData.name}
            />
          )}

          {/* 6. Actor Connection (just above Known For) */}
          {resolvedActorId && (
            <ActorConnection
              key={`actor-connection-${resolvedActorId}`}
              actorId={resolvedActorId}
              actorName={actorData.name}
              actorProfile={actorData.profile || ''}
            />
          )}

          {/* 7. Known For Filmography */}
          {sortedMovies.length > 0 && (
            <section
              className="section-container actor-known-for-section"
              aria-labelledby="actor-known-for-heading"
            >
              <div className="actor-known-for-header">
                <div className="reviews-heading-row">
                  <h3
                    id="actor-known-for-heading"
                    className="director-section-heading"
                    style={{ color: headingColor }}
                  >
                    <span className="director-heading-accent" aria-hidden="true">|</span>
                    Known For
                  </h3>
                  <span className="reviews-count-pill">
                    {sortedMovies.length} {sortedMovies.length === 1 ? 'movie' : 'movies'}
                  </span>
                </div>

                {/* Sort Pills reusing Gallery filter toggle */}
                <div
                  className="gallery-tabs actor-sort-tabs"
                  role="tablist"
                  aria-label="Sort known for movies"
                >
                  {SORT_TABS.map((tab) => {
                    const isActive = activeSort === tab.id;
                    return (
                      <button
                        key={tab.id}
                        type="button"
                        role="tab"
                        aria-selected={isActive}
                        className={`gallery-tab-btn ${isActive ? 'is-active' : ''}`}
                        onClick={() => handleSortChange(tab.id)}
                      >
                        <span>{tab.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="actor-movies-grid">
                {visibleMovies.map((m, idx) => {
                  const posterKey = m.id || `${m.title}-${idx}`;
                  const showPoster = isUsableImageUrl(m.poster) && !brokenPosters.has(posterKey);
                  const numericRating = parseNumericRating(m.rating);
                  const characterText =
                    m.character && m.character !== 'Unknown Role' ? m.character : '';

                  return (
                    <button
                      key={posterKey}
                      type="button"
                      className="franchise-card actor-movie-card"
                      onClick={() => navigate(`/movie/${encodeURIComponent(m.title)}`)}
                      title={`Open ${m.title}`}
                    >
                      <div className="franchise-poster-wrap">
                        {showPoster ? (
                          <img
                            src={m.poster}
                            alt={`${m.title} poster`}
                            loading="lazy"
                            decoding="async"
                            className="franchise-poster-img"
                            onError={() => handlePosterError(posterKey)}
                          />
                        ) : (
                          <div className="franchise-poster-fallback">
                            <Film size={28} aria-hidden="true" />
                            <span>{m.title}</span>
                          </div>
                        )}

                        <span className="fig franchise-hover-fig" aria-hidden="true">
                          <span className="card-btn btn btn-danger franchise-hover-btn">
                            Explore Movie
                          </span>
                        </span>

                        {numericRating !== null && (
                          <span className="franchise-rating-badge">
                            <Star size={11} fill="#ffd700" color="#ffd700" aria-hidden="true" />
                            <span>{numericRating.toFixed(1)}</span>
                          </span>
                        )}
                      </div>

                      <div className="franchise-card-body actor-movie-card-body">
                        <h5 className="franchise-card-title">{m.title}</h5>
                        {characterText && (
                          <p className="actor-movie-character">{characterText}</p>
                        )}
                        {m.release_year && (
                          <div className="franchise-card-meta">
                            <span>{m.release_year}</span>
                          </div>
                        )}
                      </div>
                    </button>
                  );
                })}
              </div>

              {hasMoreMovies && (
                <div className="soundtrack-toggle-wrap actor-toggle-wrap">
                  <button
                    type="button"
                    className="soundtrack-view-all-btn"
                    onClick={() => setShowAllMovies((prev) => !prev)}
                    aria-expanded={showAllMovies}
                  >
                    {showAllMovies ? (
                      <>
                        <ChevronUp size={15} aria-hidden="true" />
                        <span>Show less</span>
                      </>
                    ) : (
                      <>
                        <ChevronDown size={15} aria-hidden="true" />
                        <span>View all ({sortedMovies.length})</span>
                      </>
                    )}
                  </button>
                </div>
              )}
            </section>
          )}
        </main>
      )}
    </div>
  );
}
