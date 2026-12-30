import React, { useEffect, useMemo, useRef, useState, useCallback } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  ChevronLeft,
  ChevronRight,
  Clock,
  Calendar,
  Film,
  Star,
  Info,
  AlertCircle,
  RefreshCw,
} from 'lucide-react';
import { fetchMovieFranchise } from '../api/movieApi';
import { useTheme } from '../context/ThemeContext';

const ORDER_MODES = [
  { id: 'chronological', label: 'Chronological Order', Icon: Clock },
  { id: 'release', label: 'Release Order', Icon: Calendar },
];

export default function FranchiseTimeline({
  movieId,
  collectionId = null,
  movieTitle = '',
}) {
  const { isDark } = useTheme();
  const navigate = useNavigate();
  const trackRef = useRef(null);
  const currentCardRef = useRef(null);

  const [franchiseData, setFranchiseData] = useState(null);
  const [orderMode, setOrderMode] = useState('chronological');
  // Only show skeleton upfront when TMDB already told us the movie is in a collection
  const [loading, setLoading] = useState(Boolean(movieId && collectionId));
  const [error, setError] = useState('');
  const [brokenPosters, setBrokenPosters] = useState(() => new Set());
  const [canScrollLeft, setCanScrollLeft] = useState(false);
  const [canScrollRight, setCanScrollRight] = useState(false);

  const loadFranchise = useCallback(
    async (forceRefresh = false) => {
      if (!movieId) return;
      setLoading(true);
      setError('');
      try {
        const res = await fetchMovieFranchise(movieId, { collectionId, forceRefresh });
        setFranchiseData(res.has_franchise ? res.franchise : null);
        setBrokenPosters(new Set());
      } catch (err) {
        console.error('Error loading franchise timeline:', err);
        setError(err.message || 'Unable to load franchise timeline.');
        setFranchiseData(null);
      } finally {
        setLoading(false);
      }
    },
    [movieId, collectionId]
  );

  // Parent keys this component by movieId so state resets cleanly across navigations
  useEffect(() => {
    if (!movieId) return undefined;
    let cancelled = false;

    fetchMovieFranchise(movieId, { collectionId })
      .then((res) => {
        if (!cancelled) {
          setFranchiseData(res.has_franchise ? res.franchise : null);
          setBrokenPosters(new Set());
        }
      })
      .catch((err) => {
        if (!cancelled) {
          console.error('Error loading franchise timeline:', err);
          setError(err.message || 'Unable to load franchise timeline.');
          setFranchiseData(null);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [movieId, collectionId]);

  const orderedMovies = useMemo(() => {
    const list = franchiseData?.movies || [];
    if (!list.length) return [];
    const copy = [...list];
    if (orderMode === 'release') {
      copy.sort((a, b) => (a.release_position || 0) - (b.release_position || 0));
    } else {
      copy.sort((a, b) => (a.chronological_position || 0) - (b.chronological_position || 0));
    }
    return copy;
  }, [franchiseData, orderMode]);

  const updateScrollButtons = useCallback(() => {
    const el = trackRef.current;
    if (!el) {
      setCanScrollLeft(false);
      setCanScrollRight(false);
      return;
    }
    const maxScroll = el.scrollWidth - el.clientWidth;
    setCanScrollLeft(el.scrollLeft > 4);
    setCanScrollRight(maxScroll > 4 && el.scrollLeft < maxScroll - 4);
  }, []);

  // Automatically center the currently viewed movie when loaded or when toggling order
  useEffect(() => {
    if (!orderedMovies.length) return undefined;
    const raf = requestAnimationFrame(() => {
      const track = trackRef.current;
      const activeCard = currentCardRef.current;
      if (track && activeCard) {
        const targetLeft =
          activeCard.offsetLeft - track.clientWidth / 2 + activeCard.clientWidth / 2;
        track.scrollTo({
          left: Math.max(0, targetLeft),
          behavior: 'smooth',
        });
      }
      updateScrollButtons();
    });
    const timer = setTimeout(updateScrollButtons, 350);
    window.addEventListener('resize', updateScrollButtons);
    return () => {
      cancelAnimationFrame(raf);
      clearTimeout(timer);
      window.removeEventListener('resize', updateScrollButtons);
    };
  }, [orderedMovies, orderMode, updateScrollButtons]);

  const handleScroll = (direction) => {
    const el = trackRef.current;
    if (!el) return;
    const step = Math.max(el.clientWidth * 0.78, 260);
    el.scrollBy({
      left: direction === 'left' ? -step : step,
      behavior: 'smooth',
    });
  };

  const handleMovieSelect = (movie) => {
    if (!movie || movie.is_current) return;
    navigate(`/movie/${encodeURIComponent(movie.title)}`);
  };

  const handlePosterError = (id) => {
    setBrokenPosters((prev) => {
      if (prev.has(id)) return prev;
      const next = new Set(prev);
      next.add(id);
      return next;
    });
  };

  // Gracefully hide the section when a movie does not belong to any franchise,
  // or if a background lookup failed for a movie with no known collectionId
  // (avoids rendering an empty "| Franchise Timeline" heading).
  if (!loading && !franchiseData && (!error || !collectionId)) {
    return null;
  }

  const headingColor = isDark ? '#ffffff' : '#333333';
  const subtitleColor = isDark ? '#aaaaaa' : '#777777';

  const currentPosition =
    orderMode === 'release'
      ? franchiseData?.current_release_position
      : franchiseData?.current_chronological_position;

  const shortOverview =
    franchiseData?.overview && franchiseData.overview.length > 210
      ? `${franchiseData.overview.slice(0, 210).trimEnd()}…`
      : franchiseData?.overview;

  return (
    <section
      className="section-container franchise-section"
      aria-label={`${franchiseData?.name || movieTitle} franchise timeline`}
    >
      {/* Header Row */}
      <div className="franchise-header">
        <div className="franchise-header-info">
          <div className="franchise-title-row">
            <h3 className="franchise-heading" style={{ color: headingColor }}>
              <span className="franchise-heading-accent">|</span>
              {franchiseData?.name || 'Franchise Timeline'}
            </h3>
            {franchiseData && (
              <span className="franchise-scope-badge">
                {franchiseData.scope === 'universe' ? 'Cinematic Universe' : 'Collection'}
              </span>
            )}
          </div>

          {franchiseData && (
            <>
              <div className="franchise-meta-row" style={{ color: subtitleColor }}>
                <span>
                  <strong>{franchiseData.total_movies}</strong> Movies
                </span>
                {currentPosition ? (
                  <>
                    <span className="franchise-dot-sep">•</span>
                    <span className="franchise-current-pos">
                      Movie <strong>{currentPosition}</strong> of{' '}
                      <strong>{franchiseData.total_movies}</strong>
                    </span>
                  </>
                ) : null}
                <span className="franchise-dot-sep">•</span>
                <span className="franchise-order-label">
                  {orderMode === 'release' ? 'Release Order' : 'Chronological Order'}
                </span>
              </div>

              {shortOverview && (
                <p className="franchise-overview" style={{ color: subtitleColor }}>
                  {shortOverview}
                </p>
              )}

              {orderMode === 'chronological' && franchiseData.chronology_note && (
                <div
                  className={`franchise-chronology-note ${
                    franchiseData.chronology_verified ? 'is-verified' : 'is-fallback'
                  }`}
                >
                  <Info size={14} aria-hidden="true" />
                  <span>{franchiseData.chronology_note}</span>
                </div>
              )}
            </>
          )}
        </div>

        {/* Chronological vs Release Order Toggle */}
        {franchiseData && (
          <div
            className="franchise-toggle"
            role="tablist"
            aria-label="Timeline ordering"
          >
            {ORDER_MODES.map(({ id, label, Icon }) => {
              const isActive = orderMode === id;
              return (
                <button
                  key={id}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  className={`franchise-toggle-btn ${isActive ? 'is-active' : ''}`}
                  onClick={() => setOrderMode(id)}
                >
                  <Icon size={14} aria-hidden="true" />
                  <span>{label}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Loading Skeleton */}
      {loading && (
        <div
          className="franchise-track franchise-skeleton-track"
          aria-busy="true"
          aria-label="Loading franchise timeline"
        >
          {[0, 1, 2, 3, 4, 5].map((n) => (
            <div key={n} className="franchise-skeleton-item">
              <div className="franchise-skeleton-node" />
              <div className="franchise-skeleton-card" />
            </div>
          ))}
        </div>
      )}

      {/* Error State (only shown if a known collection request fails) */}
      {!loading && error && collectionId && (
        <div className="gallery-state-card gallery-error-card" role="alert">
          <AlertCircle size={26} className="gallery-state-icon" />
          <p className="gallery-state-title">Couldn&apos;t load franchise timeline</p>
          <p className="gallery-state-desc">{error}</p>
          <button
            type="button"
            className="gallery-retry-btn"
            onClick={() => loadFranchise(true)}
          >
            <RefreshCw size={14} />
            <span>Retry</span>
          </button>
        </div>
      )}

      {/* Horizontal Connected Timeline */}
      {!loading && !error && orderedMovies.length > 0 && (
        <div className="franchise-carousel-wrapper">
          <button
            type="button"
            className={`gallery-arrow-btn gallery-arrow-left franchise-arrow ${
              canScrollLeft ? 'is-visible' : ''
            }`}
            onClick={() => handleScroll('left')}
            aria-label="Scroll timeline left"
            disabled={!canScrollLeft}
          >
            <ChevronLeft size={24} />
          </button>

          <div
            ref={trackRef}
            className="franchise-track"
            onScroll={updateScrollButtons}
          >
            {orderedMovies.map((movie) => {
              const isCurrent = Boolean(movie.is_current);
              const position =
                orderMode === 'release'
                  ? movie.release_position
                  : movie.chronological_position;
              const showPoster = Boolean(movie.poster) && !brokenPosters.has(movie.id);

              return (
                <div
                  key={movie.id}
                  ref={isCurrent ? currentCardRef : null}
                  className={`franchise-item ${isCurrent ? 'is-current' : ''}`}
                >
                  {/* Timeline Rail & Node */}
                  <div className="franchise-rail-row" aria-hidden="true">
                    <span className="franchise-rail-line" />
                    <span className={`franchise-node ${isCurrent ? 'is-current' : ''}`}>
                      {position}
                    </span>
                  </div>

                  {/* Movie Card */}
                  <button
                    type="button"
                    className={`franchise-card ${isCurrent ? 'is-current' : ''}`}
                    onClick={() => handleMovieSelect(movie)}
                    aria-current={isCurrent ? 'page' : undefined}
                    aria-label={
                      isCurrent
                        ? `${movie.title} (${movie.release_year || 'TBA'}), currently viewing, position ${position}`
                        : `Open ${movie.title} (${movie.release_year || 'TBA'}), position ${position}`
                    }
                    title={isCurrent ? `${movie.title} (Currently Viewing)` : `Explore ${movie.title}`}
                  >
                    <div className="franchise-poster-wrap">
                      {showPoster ? (
                        <img
                          src={movie.poster}
                          alt={`${movie.title} poster`}
                          loading="lazy"
                          decoding="async"
                          className="franchise-poster-img"
                          onError={() => handlePosterError(movie.id)}
                        />
                      ) : (
                        <div className="franchise-poster-fallback">
                          <Film size={28} />
                          <span>{movie.title}</span>
                        </div>
                      )}

                      {isCurrent && (
                        <span className="franchise-viewing-badge">Currently Viewing</span>
                      )}

                      {!isCurrent && (
                        <span className="fig franchise-hover-fig" aria-hidden="true">
                          <span className="card-btn btn btn-danger franchise-hover-btn">
                            Explore Movie
                          </span>
                        </span>
                      )}

                      {movie.vote_average ? (
                        <span className="franchise-rating-badge">
                          <Star size={11} fill="#ffd700" color="#ffd700" />
                          <span>{movie.vote_average.toFixed(1)}</span>
                        </span>
                      ) : null}
                    </div>

                    <div className="franchise-card-body">
                      <h5 className="franchise-card-title">{movie.title}</h5>
                      <div className="franchise-card-meta">
                        <span>{movie.release_year || 'TBA'}</span>
                        <span className="franchise-card-pos">
                          {orderMode === 'release'
                            ? `Release #${position}`
                            : `Timeline #${position}`}
                        </span>
                      </div>
                    </div>
                  </button>
                </div>
              );
            })}
          </div>

          <button
            type="button"
            className={`gallery-arrow-btn gallery-arrow-right franchise-arrow ${
              canScrollRight ? 'is-visible' : ''
            }`}
            onClick={() => handleScroll('right')}
            aria-label="Scroll timeline right"
            disabled={!canScrollRight}
          >
            <ChevronRight size={24} />
          </button>
        </div>
      )}
    </section>
  );
}
