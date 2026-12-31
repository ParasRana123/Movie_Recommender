import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { ChevronLeft, ChevronRight, Film, Star } from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import {
  buildCareerTimelineMovies,
  filterTopRatedTimelineMovies,
  isUsableImageUrl
} from '../utils/actorHelpers';

const FILTER_TABS = [
  { id: 'all', label: 'All' },
  { id: 'top_rated', label: 'Top Rated' }
];

const MIN_MOVIES_TO_DISPLAY = 3;

export default function ActorCareerTimeline({ movies = [], actorName = '' }) {
  const { isDark } = useTheme();
  const navigate = useNavigate();
  const trackRef = useRef(null);
  const latestCardRef = useRef(null);
  const hasAutoScrolledRef = useRef(false);

  const [activeFilter, setActiveFilter] = useState('all');
  const [brokenPosters, setBrokenPosters] = useState(() => new Set());
  const [canScrollLeft, setCanScrollLeft] = useState(false);
  const [canScrollRight, setCanScrollRight] = useState(false);

  const allTimelineMovies = useMemo(() => buildCareerTimelineMovies(movies), [movies]);
  const topRatedMovies = useMemo(
    () => filterTopRatedTimelineMovies(allTimelineMovies),
    [allTimelineMovies]
  );

  const displayedMovies = activeFilter === 'top_rated' ? topRatedMovies : allTimelineMovies;

  // Find the latest released movie index inside the currently displayed list
  const latestReleasedIndex = useMemo(() => {
    let idx = -1;
    for (let i = 0; i < displayedMovies.length; i += 1) {
      if (displayedMovies[i].timelineStatus === 'released') {
        idx = i;
      }
    }
    return idx;
  }, [displayedMovies]);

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

  // Scroll the timeline track ONLY (never the whole page) to the latest released movie on load/filter change
  useEffect(() => {
    if (!displayedMovies.length) return undefined;
    const raf = requestAnimationFrame(() => {
      const track = trackRef.current;
      const targetCard = latestCardRef.current;
      if (track && targetCard) {
        const targetLeft =
          targetCard.offsetLeft - track.clientWidth / 2 + targetCard.clientWidth / 2;
        track.scrollTo({
          left: Math.max(0, targetLeft),
          behavior: hasAutoScrolledRef.current ? 'smooth' : 'auto'
        });
        hasAutoScrolledRef.current = true;
      } else if (track) {
        track.scrollTo({ left: 0, behavior: 'auto' });
      }
      updateScrollButtons();
    });
    const timer = setTimeout(updateScrollButtons, 280);
    window.addEventListener('resize', updateScrollButtons);
    return () => {
      cancelAnimationFrame(raf);
      clearTimeout(timer);
      window.removeEventListener('resize', updateScrollButtons);
    };
  }, [displayedMovies, activeFilter, updateScrollButtons]);

  const handleScroll = (direction) => {
    const el = trackRef.current;
    if (!el) return;
    const step = Math.max(el.clientWidth * 0.78, 260);
    el.scrollBy({
      left: direction === 'left' ? -step : step,
      behavior: 'smooth'
    });
  };

  const handlePosterError = (key) => {
    setBrokenPosters((prev) => {
      if (prev.has(key)) return prev;
      const next = new Set(prev);
      next.add(key);
      return next;
    });
  };

  // Hide the whole section if fewer than 3 qualifying movie acting credits exist
  if (allTimelineMovies.length < MIN_MOVIES_TO_DISPLAY) {
    return null;
  }

  const headingColor = isDark ? '#ffffff' : '#333333';
  const subtitleColor = isDark ? '#aaaaaa' : '#777777';

  return (
    <section
      className="section-container franchise-section career-timeline-section"
      aria-label={`${actorName} career timeline`}
    >
      {/* Header Row */}
      <div className="franchise-header">
        <div className="franchise-header-info">
          <div className="franchise-title-row">
            <h3 className="franchise-heading" style={{ color: headingColor }}>
              <span className="franchise-heading-accent" aria-hidden="true">|</span>
              Career Timeline
            </h3>
            <span className="reviews-count-pill">
              {allTimelineMovies.length} {allTimelineMovies.length === 1 ? 'movie' : 'movies'}
            </span>
          </div>
          <p className="career-timeline-subtitle" style={{ color: subtitleColor }}>
            From first film to latest
          </p>
        </div>

        {/* All / Top Rated Filter Pills (reusing Gallery filter toggle) */}
        {topRatedMovies.length > 0 && (
          <div
            className="gallery-tabs career-filter-tabs"
            role="tablist"
            aria-label="Filter career timeline"
          >
            {FILTER_TABS.map((tab) => {
              const isActive = activeFilter === tab.id;
              const count = tab.id === 'top_rated' ? topRatedMovies.length : allTimelineMovies.length;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  className={`gallery-tab-btn ${isActive ? 'is-active' : ''}`}
                  onClick={() => setActiveFilter(tab.id)}
                >
                  <span>{tab.label}</span>
                  <span className="gallery-tab-count">{count}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Horizontal Scrollable Timeline (reusing MCU timeline rail, nodes, arrows & cards) */}
      <div className="franchise-carousel-wrapper">
        <button
          type="button"
          className={`gallery-arrow-btn gallery-arrow-left franchise-arrow ${
            canScrollLeft ? 'is-visible' : ''
          }`}
          onClick={() => handleScroll('left')}
          aria-label="Scroll career timeline left"
          disabled={!canScrollLeft}
        >
          <ChevronLeft size={24} />
        </button>

        <div
          ref={trackRef}
          className="franchise-track"
          onScroll={updateScrollButtons}
        >
          {displayedMovies.map((movie, idx) => {
            const posterKey = movie.id || `${movie.title}-${idx}`;
            const showPoster = isUsableImageUrl(movie.poster) && !brokenPosters.has(posterKey);
            const isUpcoming = movie.timelineStatus === 'upcoming';
            const isTba = movie.timelineStatus === 'tba';
            const isLatestReleased = idx === latestReleasedIndex;
            const prevYearLabel = idx > 0 ? displayedMovies[idx - 1].timelineYearLabel : null;
            const showYearMarker = movie.timelineYearLabel !== prevYearLabel;
            const characterText =
              movie.character && movie.character !== 'Unknown Role' ? movie.character : '';
            const showRating = !isUpcoming && movie.numericRating !== null;

            return (
              <div
                key={posterKey}
                ref={isLatestReleased ? latestCardRef : null}
                className={`franchise-item ${isLatestReleased ? 'is-current' : ''}`}
              >
                {/* Timeline Rail & Year Marker (year shown once per year group) */}
                <div className="franchise-rail-row" aria-hidden="true">
                  <span className="franchise-rail-line" />
                  {showYearMarker ? (
                    <span
                      className={`franchise-node career-year-node ${
                        isLatestReleased ? 'is-latest' : ''
                      } ${isUpcoming ? 'is-upcoming' : ''} ${isTba ? 'is-tba' : ''}`}
                    >
                      {movie.timelineYearLabel}
                    </span>
                  ) : (
                    <span
                      className={`career-node-dot ${isLatestReleased ? 'is-latest' : ''}`}
                    />
                  )}
                </div>

                {/* Movie Card */}
                <button
                  type="button"
                  className={`franchise-card career-timeline-card ${
                    isLatestReleased ? 'is-latest-released' : ''
                  }`}
                  onClick={() => navigate(`/movie/${encodeURIComponent(movie.title)}`)}
                  aria-label={`Open ${movie.title} (${movie.timelineYearLabel})`}
                  title={`Explore ${movie.title}`}
                >
                  <div className="franchise-poster-wrap">
                    {showPoster ? (
                      <img
                        src={movie.poster}
                        alt={`${movie.title} poster`}
                        loading="lazy"
                        decoding="async"
                        className="franchise-poster-img"
                        onError={() => handlePosterError(posterKey)}
                      />
                    ) : (
                      <div className="franchise-poster-fallback">
                        <Film size={28} aria-hidden="true" />
                        <span>{movie.title}</span>
                      </div>
                    )}

                    {isUpcoming && (
                      <span className="career-coming-soon-badge">Coming Soon</span>
                    )}

                    {isTba && !isUpcoming && (
                      <span className="career-tba-badge">TBA</span>
                    )}

                    {showRating && (
                      <span className="franchise-rating-badge">
                        <Star size={11} fill="#ffd700" color="#ffd700" aria-hidden="true" />
                        <span>{movie.numericRating.toFixed(1)}</span>
                      </span>
                    )}
                  </div>

                  <div className="franchise-card-body actor-movie-card-body">
                    <h5 className="franchise-card-title">{movie.title}</h5>
                    {characterText && (
                      <p className="actor-movie-character">{characterText}</p>
                    )}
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
          aria-label="Scroll career timeline right"
          disabled={!canScrollRight}
        >
          <ChevronRight size={24} />
        </button>
      </div>
    </section>
  );
}
