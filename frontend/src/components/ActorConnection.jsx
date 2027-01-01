import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertCircle,
  ArrowDown,
  ArrowRight,
  Link2,
  Loader2,
  RotateCcw,
  Search,
  Star,
  X
} from 'lucide-react';
import { fetchActorConnection, searchActors } from '../api/movieApi';
import { useTheme } from '../context/ThemeContext';
import { getInitials, isUsableImageUrl, parseNumericRating } from '../utils/actorHelpers';

const SEARCH_DEBOUNCE_MS = 280;

function PersonAvatar({ name, profile, sizeClass = '', onClick, title }) {
  const [failedUrl, setFailedUrl] = useState('');
  const showPhoto = isUsableImageUrl(profile) && failedUrl !== profile;

  const content = (
    <div className={`ac-avatar ${sizeClass}`}>
      {showPhoto ? (
        <img
          src={profile}
          alt={name}
          className="ac-avatar-img"
          decoding="async"
          onError={() => setFailedUrl(profile)}
        />
      ) : (
        <span className="ac-avatar-initials" aria-hidden="true">
          {getInitials(name)}
        </span>
      )}
    </div>
  );

  if (onClick) {
    return (
      <button
        type="button"
        className="ac-person-btn"
        onClick={onClick}
        title={title || `Open ${name}`}
      >
        {content}
        <span className="ac-person-name">{name}</span>
      </button>
    );
  }

  return (
    <div className="ac-person-static">
      {content}
      <span className="ac-person-name">{name}</span>
    </div>
  );
}

function ConnectionMovieCard({ movie, onOpenMovie, compact = false }) {
  const [posterFailed, setPosterFailed] = useState(false);
  const showPoster = isUsableImageUrl(movie?.poster) && !posterFailed;
  const rating = parseNumericRating(movie?.rating);

  return (
    <button
      type="button"
      className={`franchise-card ac-movie-card ${compact ? 'is-chain' : ''}`}
      onClick={() => onOpenMovie(movie.title)}
      title={`Open ${movie.title}`}
    >
      <div className="franchise-poster-wrap">
        {showPoster ? (
          <img
            src={movie.poster}
            alt={`${movie.title} poster`}
            className="franchise-poster-img"
            loading="lazy"
            decoding="async"
            onError={() => setPosterFailed(true)}
          />
        ) : (
          <div className="franchise-poster-fallback">
            <span>No Poster</span>
          </div>
        )}
        {rating !== null && (
          <span className="franchise-rating-badge">
            <Star size={11} fill="#ffd700" color="#ffd700" aria-hidden="true" />
            <span>{rating.toFixed(1)}</span>
          </span>
        )}
      </div>
      <div className="franchise-card-body">
        <h5 className="franchise-card-title">{movie.title}</h5>
        {movie.release_year && (
          <div className="franchise-card-meta">
            <span>{movie.release_year}</span>
          </div>
        )}
      </div>
    </button>
  );
}

export default function ActorConnection({ actorId, actorName = '', actorProfile = '' }) {
  const { isDark } = useTheme();
  const navigate = useNavigate();

  const [query, setQuery] = useState('');
  const [suggestions, setSuggestions] = useState([]);
  const [isSearchingSuggestions, setIsSearchingSuggestions] = useState(false);
  const [showDropdown, setShowDropdown] = useState(false);
  const [highlightedIdx, setHighlightedIdx] = useState(-1);

  const [selectedTarget, setSelectedTarget] = useState(null);
  const [status, setStatus] = useState('idle'); // idle | loading | done | error
  const [progressStep, setProgressStep] = useState(0);
  const [result, setResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState('');

  const inputRef = useRef(null);
  const searchWrapRef = useRef(null);
  const suggestionAbortRef = useRef(null);
  const connectionAbortRef = useRef(null);

  // Close suggestions dropdown on outside click
  useEffect(() => {
    const handleOutside = (e) => {
      if (!searchWrapRef.current?.contains(e.target)) {
        setShowDropdown(false);
      }
    };
    document.addEventListener('mousedown', handleOutside);
    return () => document.removeEventListener('mousedown', handleOutside);
  }, []);

  // Cleanup any in-flight requests on unmount
  useEffect(() => {
    return () => {
      suggestionAbortRef.current?.abort();
      connectionAbortRef.current?.abort();
    };
  }, []);

  // Debounced actor suggestions search (excludes current actor)
  useEffect(() => {
    const trimmed = query.trim();
    if (selectedTarget && trimmed === selectedTarget.name) {
      return undefined;
    }
    if (trimmed.length < 2) {
      suggestionAbortRef.current?.abort();
      const raf = requestAnimationFrame(() => {
        setSuggestions([]);
        setShowDropdown(false);
        setIsSearchingSuggestions(false);
      });
      return () => cancelAnimationFrame(raf);
    }

    const timer = setTimeout(() => {
      suggestionAbortRef.current?.abort();
      const controller = new AbortController();
      suggestionAbortRef.current = controller;
      setIsSearchingSuggestions(true);

      searchActors(trimmed, { excludeId: actorId, signal: controller.signal })
        .then((list) => {
          if (controller.signal.aborted) return;
          const filtered = list.filter((p) => String(p.id) !== String(actorId));
          setSuggestions(filtered);
          setHighlightedIdx(-1);
          setShowDropdown(true);
        })
        .catch((err) => {
          if (err?.name === 'AbortError') return;
          setSuggestions([]);
        })
        .finally(() => {
          if (!controller.signal.aborted) {
            setIsSearchingSuggestions(false);
          }
        });
    }, SEARCH_DEBOUNCE_MS);

    return () => clearTimeout(timer);
  }, [query, actorId, selectedTarget]);

  // Cycle progress text while connection lookup runs
  useEffect(() => {
    if (status !== 'loading') return undefined;
    const interval = setInterval(() => {
      setProgressStep((prev) => (prev + 1) % 3);
    }, 1500);
    return () => clearInterval(interval);
  }, [status]);

  const runConnectionSearch = useCallback(
    (target, { forceRefresh = false } = {}) => {
      if (!actorId || !target?.id) return;
      connectionAbortRef.current?.abort();
      const controller = new AbortController();
      connectionAbortRef.current = controller;

      setSelectedTarget(target);
      setQuery(target.name);
      setShowDropdown(false);
      setSuggestions([]);
      setResult(null);
      setErrorMessage('');
      setProgressStep(0);
      setStatus('loading');

      fetchActorConnection(actorId, target.id, {
        signal: controller.signal,
        forceRefresh
      })
        .then((data) => {
          if (controller.signal.aborted) return;
          setResult(data);
          setStatus('done');
        })
        .catch((err) => {
          if (err?.name === 'AbortError') return;
          setErrorMessage(err?.message || 'Unable to check connection right now.');
          setStatus('error');
        });
    },
    [actorId]
  );

  const handleTryAnother = () => {
    connectionAbortRef.current?.abort();
    setSelectedTarget(null);
    setQuery('');
    setSuggestions([]);
    setShowDropdown(false);
    setResult(null);
    setErrorMessage('');
    setStatus('idle');
    requestAnimationFrame(() => inputRef.current?.focus());
  };

  const handleOpenActor = (personId) => {
    if (String(personId) === String(actorId)) return;
    navigate(`/actor/${personId}`);
    window.scrollTo({ top: 0, behavior: 'auto' });
  };

  const handleOpenMovie = (movieTitle) => {
    navigate(`/movie/${encodeURIComponent(movieTitle)}`);
  };

  const handleKeyDown = (e) => {
    if (!showDropdown || suggestions.length === 0) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setHighlightedIdx((prev) => (prev + 1) % suggestions.length);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setHighlightedIdx((prev) => (prev <= 0 ? suggestions.length - 1 : prev - 1));
    } else if (e.key === 'Enter' && highlightedIdx >= 0) {
      e.preventDefault();
      runConnectionSearch(suggestions[highlightedIdx]);
    } else if (e.key === 'Escape') {
      setShowDropdown(false);
    }
  };

  const progressMessages = [
    `Checking shared movies with ${selectedTarget?.name || 'actor'}…`,
    'Scanning top 10 billed co-stars…',
    'Tracing shortest link between filmographies…'
  ];

  const headingColor = isDark ? '#ffffff' : '#333333';
  const subtitleColor = isDark ? '#aaaaaa' : '#777777';

  return (
    <section
      className="section-container ac-section"
      aria-labelledby="actor-connection-heading"
    >
      <div className="section-header-left ac-header">
        <h3
          id="actor-connection-heading"
          className="director-section-heading"
          style={{ color: headingColor }}
        >
          <span className="director-heading-accent" aria-hidden="true">|</span>
          Actor Connection
        </h3>
        <p className="costars-subtitle" style={{ color: subtitleColor }}>
          See how {actorName} is linked to anyone
        </p>
      </div>

      <div className="director-card ac-card">
        {/* Search Bar reusing Navbar pill aesthetic */}
        <div className="ac-search-row">
          <div ref={searchWrapRef} className="ac-search-wrap">
            <div className="ac-search-pill">
              <Search size={17} className="ac-search-icon" aria-hidden="true" />
              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  if (selectedTarget) setSelectedTarget(null);
                }}
                onFocus={() => {
                  if (suggestions.length > 0 && !selectedTarget) {
                    setShowDropdown(true);
                  }
                }}
                onKeyDown={handleKeyDown}
                placeholder="Search another actor…"
                className="ac-search-input"
                aria-label={`Find how ${actorName} is connected to another actor`}
                aria-expanded={showDropdown}
                aria-autocomplete="list"
              />
              {isSearchingSuggestions && (
                <Loader2 size={15} className="ac-spin ac-search-spinner" aria-hidden="true" />
              )}
              {query && (
                <button
                  type="button"
                  className="ac-clear-btn"
                  onClick={handleTryAnother}
                  aria-label="Clear search"
                >
                  <X size={15} aria-hidden="true" />
                </button>
              )}
            </div>

            {showDropdown && (
              <ul className="ac-dropdown" role="listbox" aria-label="Actor suggestions">
                {suggestions.length > 0 ? (
                  suggestions.map((person, idx) => (
                    <li key={person.id} role="option" aria-selected={idx === highlightedIdx}>
                      <button
                        type="button"
                        className={`ac-suggestion-item ${idx === highlightedIdx ? 'is-active' : ''}`}
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => runConnectionSearch(person)}
                      >
                        <div className="ac-suggestion-avatar">
                          {isUsableImageUrl(person.profile) ? (
                            <img
                              src={person.profile}
                              alt=""
                              className="ac-avatar-img"
                              loading="lazy"
                              decoding="async"
                            />
                          ) : (
                            <span className="ac-avatar-initials" aria-hidden="true">
                              {getInitials(person.name)}
                            </span>
                          )}
                        </div>
                        <div className="ac-suggestion-meta">
                          <span className="ac-suggestion-name">{person.name}</span>
                          {person.known_for && (
                            <span className="ac-suggestion-sub">{person.known_for}</span>
                          )}
                        </div>
                      </button>
                    </li>
                  ))
                ) : (
                  <li className="ac-dropdown-empty">No matching actors found</li>
                )}
              </ul>
            )}
          </div>

          {status !== 'idle' && (
            <button
              type="button"
              className="ac-try-another-btn"
              onClick={handleTryAnother}
            >
              <RotateCcw size={14} aria-hidden="true" />
              <span>Try another</span>
            </button>
          )}
        </div>

        {/* Loading State with Progress Text */}
        {status === 'loading' && (
          <div className="ac-state-box" role="status" aria-live="polite">
            <Loader2 size={22} className="ac-spin ac-state-spinner" aria-hidden="true" />
            <p className="ac-state-title">{progressMessages[progressStep]}</p>
            <p className="ac-state-sub">
              Checking up to 30 popular released movies per actor (top 10 billed cast)
            </p>
          </div>
        )}

        {/* Error State with Retry */}
        {status === 'error' && (
          <div className="ac-state-box is-error" role="alert">
            <AlertCircle size={22} className="ac-error-icon" aria-hidden="true" />
            <p className="ac-state-title">{errorMessage}</p>
            <button
              type="button"
              className="ac-retry-btn"
              onClick={() => runConnectionSearch(selectedTarget, { forceRefresh: true })}
            >
              <RotateCcw size={14} aria-hidden="true" />
              <span>Retry</span>
            </button>
          </div>
        )}

        {/* Not Found State — never claims there is no connection */}
        {status === 'done' && result?.type === 'none' && (
          <div className="ac-state-box">
            <p className="ac-state-title">Couldn&apos;t find a quick link</p>
            <p className="ac-state-sub">
              We checked {actorName} and {result.actor_b?.name}&apos;s 30 most popular released
              movies and top 10 billed cast. A link may still exist through other roles.
            </p>
            <button
              type="button"
              className="ac-try-another-btn"
              onClick={handleTryAnother}
            >
              <RotateCcw size={14} aria-hidden="true" />
              <span>Try another</span>
            </button>
          </div>
        )}

        {/* Direct Connection Result */}
        {status === 'done' && result?.type === 'direct' && (
          <div className="ac-result-wrap">
            <div className="ac-direct-header">
              <PersonAvatar
                name={result.actor_a?.name || actorName}
                profile={result.actor_a?.profile || actorProfile}
              />

              <div className="ac-direct-bridge">
                <span className="ac-bridge-pill">
                  <Link2 size={13} aria-hidden="true" />
                  <span>
                    {result.shared_count} {result.shared_count === 1 ? 'movie' : 'movies'} together
                  </span>
                </span>
              </div>

              <PersonAvatar
                name={result.actor_b?.name}
                profile={result.actor_b?.profile}
                onClick={() => handleOpenActor(result.actor_b?.id)}
              />
            </div>

            {Array.isArray(result.shared_movies) && result.shared_movies.length > 0 && (
              <div className="ac-shared-movies-grid">
                {result.shared_movies.map((movie) => (
                  <ConnectionMovieCard
                    key={movie.id}
                    movie={movie}
                    onOpenMovie={handleOpenMovie}
                  />
                ))}
              </div>
            )}
          </div>
        )}

        {/* Indirect Connection Chain: Actor -> Movie -> Co-star -> Movie -> Actor */}
        {status === 'done' && result?.type === 'indirect' && (
          <div className="ac-result-wrap">
            <div className="ac-chain-summary">
              <span className="ac-bridge-pill">
                <Link2 size={13} aria-hidden="true" />
                <span>Connected through {result.middle_actor?.name}</span>
              </span>
            </div>

            <div className="ac-chain-track">
              <PersonAvatar
                name={result.actor_a?.name || actorName}
                profile={result.actor_a?.profile || actorProfile}
                sizeClass="is-chain"
              />

              <span className="ac-chain-arrow" aria-hidden="true">
                <ArrowRight size={18} className="ac-arrow-desktop" />
                <ArrowDown size={18} className="ac-arrow-mobile" />
              </span>

              <ConnectionMovieCard
                movie={result.movie_1}
                onOpenMovie={handleOpenMovie}
                compact
              />

              <span className="ac-chain-arrow" aria-hidden="true">
                <ArrowRight size={18} className="ac-arrow-desktop" />
                <ArrowDown size={18} className="ac-arrow-mobile" />
              </span>

              <PersonAvatar
                name={result.middle_actor?.name}
                profile={result.middle_actor?.profile}
                sizeClass="is-chain is-middle"
                onClick={() => handleOpenActor(result.middle_actor?.id)}
              />

              <span className="ac-chain-arrow" aria-hidden="true">
                <ArrowRight size={18} className="ac-arrow-desktop" />
                <ArrowDown size={18} className="ac-arrow-mobile" />
              </span>

              <ConnectionMovieCard
                movie={result.movie_2}
                onOpenMovie={handleOpenMovie}
                compact
              />

              <span className="ac-chain-arrow" aria-hidden="true">
                <ArrowRight size={18} className="ac-arrow-desktop" />
                <ArrowDown size={18} className="ac-arrow-mobile" />
              </span>

              <PersonAvatar
                name={result.actor_b?.name}
                profile={result.actor_b?.profile}
                sizeClass="is-chain"
                onClick={() => handleOpenActor(result.actor_b?.id)}
              />
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
