import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Calendar, Clock, Star, Bookmark, Check, Video, Clapperboard } from 'lucide-react';
import { useWatchlist } from '../context/WatchlistContext';
import { useTheme } from '../context/ThemeContext';
import MovieImageGallery from './MovieImageGallery';
import FranchiseTimeline from './FranchiseTimeline';
import MovieSoundtrack from './MovieSoundtrack';
import DirectorSection from './DirectorSection';
import ReviewsSection from './ReviewsSection';
import BehindTheStory from './BehindTheStory';
import HoverPreviewCard from './HoverPreviewCard';

export default function RecommendationView({ movieData, onSelectRecommendedMovie }) {
  const [selectedCastModal, setSelectedCastModal] = useState(null);
  const [loadedBackdropUrl, setLoadedBackdropUrl] = useState('');
  const [failedBackdropUrl, setFailedBackdropUrl] = useState('');

  const navigate = useNavigate();
  const { isInWatchlist, addToWatchlist, removeFromWatchlist } = useWatchlist();
  const { isDark } = useTheme();

  if (!movieData) return null;

  const {
    movie_id,
    imdb_id,
    belongs_to_collection,
    title,
    poster,
    backdrop,
    overview,
    vote_average,
    vote_count,
    release_date,
    runtime,
    status,
    budget,
    revenue,
    original_language,
    genres = [],
    genres_str = '',
    trailer,
    teaser,
    streaming_availability = [],
    director_name,
    director_image,
    director_bio,
    director_roles = [],
    director_notable_works = [],
    casts = [],
    reviews = [],
    recommended_movies = []
  } = movieData;

  // Robust normalization: handle both List and Dict structures
  let castsList = [];
  if (Array.isArray(casts) && casts.length > 0) {
    castsList = casts;
  } else if (casts && typeof casts === 'object') {
    castsList = Object.entries(casts).map(([name, details]) => ({
      id: Array.isArray(details) ? details[0] : (details?.id || ''),
      name: name,
      character: Array.isArray(details) ? details[1] : (details?.character || ''),
      profile: Array.isArray(details) ? details[2] : (details?.profile || 'https://via.placeholder.com/250x250?text=No+Photo')
    }));
  }

  let recMoviesList = [];
  if (Array.isArray(recommended_movies) && recommended_movies.length > 0) {
    recMoviesList = recommended_movies;
  } else if (movieData.movie_cards && typeof movieData.movie_cards === 'object') {
    recMoviesList = Object.entries(movieData.movie_cards).map(([posterUrl, movieTitle]) => ({
      title: movieTitle,
      poster: posterUrl
    }));
  }

  const inWatchlist = isInWatchlist(title);

  const handleWatchlistToggle = () => {
    if (inWatchlist) {
      removeFromWatchlist(title);
    } else {
      addToWatchlist({
        title,
        poster,
        rating: vote_average,
        release_date,
        runtime,
        status,
        overview,
        genres: genres_str || (Array.isArray(genres) ? genres.join(', ') : genres),
        director: director_name,
        director_image: director_image || '',
        casts: castsList.map(c => ({
          id: c && c.id ? String(c.id) : '',
          name: typeof c === 'string' ? c : (c.name || ''),
          profile: c && c.profile ? c.profile : '',
          character: c && c.character ? c.character : ''
        })).filter(c => Boolean(c.name))
      });
    }
  };

  const formatTitleCase = (rawTitle) => {
    if (!rawTitle || typeof rawTitle !== 'string') return '';
    const minorWords = new Set(['a', 'an', 'and', 'as', 'at', 'but', 'by', 'for', 'in', 'nor', 'of', 'on', 'or', 'so', 'the', 'to', 'up', 'via', 'vs', 'vs.']);
    const romanOrAcronyms = new Set(['ii', 'iii', 'iv', 'vi', 'vii', 'viii', 'ix', 'xi', 'xii', 'mcu', 'dcu', 'dc', 'tv', '3d', 'fbi', 'cia', 'usa', 'uk', 'ai', 'vip']);
    const words = rawTitle.trim().split(/\s+/);
    return words
      .map((word, index) => {
        const lower = word.toLowerCase();
        const prev = index > 0 ? words[index - 1] : '';
        const startsClause = index === 0 || prev.endsWith(':') || prev.endsWith('-') || prev === '–' || prev === '—';
        if (romanOrAcronyms.has(lower)) return word.toUpperCase();
        if (!startsClause && minorWords.has(lower)) return lower;
        return lower.replace(/(^|[-/'(])([a-z])/g, (_, prefix, ch) => `${prefix}${ch.toUpperCase()}`);
      })
      .join(' ');
  };

  const getCardRating = (rawRating) => {
    const num = Number.parseFloat(rawRating);
    if (!Number.isFinite(num) || num <= 0) return '';
    return num.toFixed(1);
  };

  const getCardYear = (movie) => {
    if (movie?.release_year) return String(movie.release_year).slice(0, 4);
    if (movie?.release_date) return String(movie.release_date).slice(0, 4);
    return '';
  };

  const headingColor = isDark ? '#ffffff' : '#333333';
  const subtitleColor = isDark ? '#aaaaaa' : '#777777';

  // Helper for direct streaming URL
  const getStreamingRedirectUrl = (provName, movieTitle, fallbackLink) => {
    const p = (provName || '').toLowerCase().trim();
    const encoded = encodeURIComponent((movieTitle || '').trim());
    if (p.includes('netflix')) return `https://www.netflix.com/search?q=${encoded}`;
    if (p.includes('prime') || p.includes('amazon')) return `https://www.primevideo.com/search/ref=atv_nb_sr?phrase=${encoded}`;
    if (p.includes('disney') || p.includes('hotstar')) return `https://www.hotstar.com/in/search?q=${encoded}`;
    if (p.includes('apple') || p.includes('itunes')) return `https://tv.apple.com/search?term=${encoded}`;
    if (p.includes('hulu')) return `https://www.hulu.com/search?q=${encoded}`;
    if (p.includes('max') || p.includes('hbo')) return `https://www.max.com/search?q=${encoded}`;
    if (p.includes('jio')) return `https://www.jiocinema.com/search/${encoded}`;
    if (p.includes('zee')) return `https://www.zee5.com/search?q=${encoded}`;
    if (p.includes('sony')) return `https://www.sonyliv.com/search?query=${encoded}`;
    return fallbackLink || `https://www.google.com/search?q=watch+${encoded}+on+${encodeURIComponent(provName || '')}`;
  };

  const normalizedGenres = Array.isArray(genres)
    ? genres.map((g) => (typeof g === 'string' ? g.trim() : g?.name)).filter(Boolean)
    : String(genres_str || genres || '')
      .split(',')
      .map((g) => g.trim())
      .filter(Boolean);

  const numericRating = Number.parseFloat(vote_average);
  const formattedRating = Number.isFinite(numericRating)
    ? numericRating.toFixed(1)
    : (vote_average || 'N/A');

  const isReleased = String(status || 'Released').toLowerCase() === 'released';
  const hasDistinctBackdrop = Boolean(
    backdrop && backdrop !== poster && failedBackdropUrl !== backdrop
  );
  const isBackdropLoaded = Boolean(hasDistinctBackdrop && loadedBackdropUrl === backdrop);

  return (
    <div>
      {/* 1. Editorial Cinematic Hero Banner */}
      <section id="mycontent" className="movie-hero">
        <div className="movie-hero-backdrop-wrap" aria-hidden="true">
          {/* Soft ambient fallback layer (prevents flash & covers movies without a backdrop) */}
          <div
            className="movie-hero-backdrop-ambient"
            style={{ backgroundImage: `url('${backdrop || poster}')` }}
          />

          {/* Prominent sharp right-side widescreen backdrop with seamless gradient melt */}
          {hasDistinctBackdrop && (
            <div className={`movie-hero-right-media ${isBackdropLoaded ? 'is-loaded' : ''}`}>
              <img
                key={backdrop}
                src={backdrop}
                alt=""
                className="movie-hero-right-img"
                decoding="async"
                onLoad={() => setLoadedBackdropUrl(backdrop)}
                onError={() => setFailedBackdropUrl(backdrop)}
              />
            </div>
          )}

          <div className="movie-hero-overlay-left" />
          <div className="movie-hero-overlay-edge" />
          <div className="movie-hero-overlay-bottom" />
        </div>

        <div id="mcontent" className="movie-hero-inner">
          {/* Editorial Movie Details & Actions (image-less left stage) */}
          <div id="details" className="movie-hero-details">
            <h1 id="title" className="movie-hero-title">
              {title}
            </h1>

            {/* Genre Chips */}
            {normalizedGenres.length > 0 && (
              <div id="genres" className="movie-hero-genres" aria-label="Genres">
                {normalizedGenres.map((genreName) => (
                  <span key={genreName} className="movie-hero-genre-chip">
                    {genreName}
                  </span>
                ))}
              </div>
            )}

            {/* Meta Row: Release Date, Runtime, Status */}
            <div className="movie-hero-meta">
              <span id="date" className="movie-hero-meta-item">
                <Calendar size={14} aria-hidden="true" />
                <span>{release_date || 'Unknown'}</span>
              </span>

              <span className="movie-hero-meta-dot" aria-hidden="true">•</span>

              <span id="runtime" className="movie-hero-meta-item">
                <Clock size={14} aria-hidden="true" />
                <span>{runtime || 'Unknown'}</span>
              </span>

              <span className="movie-hero-meta-dot" aria-hidden="true">•</span>

              <span id="status" className="movie-hero-status-badge">
                <span
                  className={`movie-hero-status-dot ${isReleased ? 'is-released' : ''}`}
                  aria-hidden="true"
                />
                <span>{status || 'Released'}</span>
              </span>
            </div>

            {/* Rating Pill */}
            <div id="rating" className="movie-hero-rating">
              <Star size={16} fill="#ffd700" color="#ffd700" aria-hidden="true" />
              <span className="movie-hero-rating-score">{formattedRating}</span>
              <span className="movie-hero-rating-scale">/ 10</span>
              {vote_count && (
                <span className="movie-hero-rating-votes">({vote_count} votes)</span>
              )}
            </div>

            {/* Overview */}
            <div className="movie-hero-overview-block">
              <h6 className="movie-hero-overview-label">Overview</h6>
              <p id="overview" className="movie-hero-overview">
                {overview || 'No overview available.'}
              </p>
            </div>

            {/* Watchlist Action */}
            <div className="movie-hero-actions">
              <button
                id="watchlist-btn"
                type="button"
                className={`movie-hero-watchlist-btn ${inWatchlist ? 'is-saved' : ''}`}
                onClick={handleWatchlistToggle}
              >
                {inWatchlist ? (
                  <Check size={17} aria-hidden="true" />
                ) : (
                  <Bookmark size={17} aria-hidden="true" />
                )}
                <span>{inWatchlist ? 'Added to Watchlist' : 'Add to Watchlist'}</span>
              </button>
            </div>
          </div>
        </div>
      </section>

      {/* 2. Trailers & Streaming Platforms Section */}
      <section className="section-container streaming-section-outer">
        <div className="section-header-left" style={{ textAlign: 'left', marginBottom: '18px' }}>
          <h3 style={{ color: headingColor, fontWeight: 'bold', fontSize: '26px', margin: 0, display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ color: '#e50914', fontSize: '28px', fontWeight: 'bold' }}>|</span> Trailers &amp; Streaming
          </h3>
        </div>

        <div id="streaming-platforms" className="streaming-platforms-section">
          <div id="video-section">
            {teaser && teaser !== 'None' && teaser.includes('embed/') && !teaser.endsWith('embed/') && (
              <div className="teaser movie-video-wrapper">
                <h4 className="video-label" style={{ color: headingColor }}>
                  <Video size={17} strokeWidth={2} className="video-label-icon" aria-hidden="true" />
                  <span>Watch the Teaser</span>
                </h4>
                <iframe
                  className="movie-video-iframe"
                  src={teaser}
                  title={`${title} Teaser`}
                  allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
                  allowFullScreen
                  loading="lazy"
                />
              </div>
            )}
            {trailer && trailer !== 'None' && trailer.includes('embed/') && !trailer.endsWith('embed/') && (
              <div className="trailer movie-video-wrapper">
                <h4 className="video-label" style={{ color: headingColor }}>
                  <Clapperboard size={17} strokeWidth={2} className="video-label-icon" aria-hidden="true" />
                  <span>Watch the Trailer</span>
                </h4>
                <iframe
                  className="movie-video-iframe"
                  src={trailer}
                  title={`${title} Trailer`}
                  allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
                  allowFullScreen
                  loading="lazy"
                />
              </div>
            )}
          </div>

          <aside className="director-card streaming-info-card">
            <div className="streaming-info-group">
              <span className="director-subsection-label">Streaming On</span>
              <div className="streaming_platform">
                {streaming_availability && streaming_availability.length > 0 ? (
                  streaming_availability.map((rawProv, i) => {
                    const provName = Array.isArray(rawProv) ? rawProv[0] : (rawProv?.provider_name || 'Watch Online');
                    const logoUrl = Array.isArray(rawProv) ? rawProv[1] : (rawProv?.logo_path || 'https://via.placeholder.com/60?text=Stream');
                    const watchUrl = Array.isArray(rawProv) ? rawProv[2] : (rawProv?.watch_url || '');
                    const targetUrl = getStreamingRedirectUrl(provName, title, watchUrl);

                    return (
                      <a
                        key={i}
                        href={targetUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="provider"
                        title={`Watch "${title}" on ${provName}`}
                      >
                        <img src={logoUrl} alt={provName} className="provider-logo" />
                        <p>{provName}</p>
                      </a>
                    );
                  })
                ) : (
                  <p style={{ color: subtitleColor, fontSize: '13.5px', margin: 0 }}>Check local streaming platforms</p>
                )}
              </div>
            </div>

            {((budget && budget !== 'N/A') || (revenue && revenue !== 'N/A') || original_language) && (
              <div className="streaming-meta-list">
                {budget && budget !== 'N/A' && (
                  <div className="streaming-meta-row">
                    <span className="director-subsection-label">Budget</span>
                    <span className="streaming-meta-value">$&nbsp;{budget}</span>
                  </div>
                )}

                {revenue && revenue !== 'N/A' && (
                  <div className="streaming-meta-row">
                    <span className="director-subsection-label">Revenue</span>
                    <span className="streaming-meta-value">$&nbsp;{revenue}</span>
                  </div>
                )}

                {original_language && (
                  <div className="streaming-meta-row">
                    <span className="director-subsection-label">Original Language</span>
                    <span className="streaming-meta-value">{original_language}</span>
                  </div>
                )}
              </div>
            )}
          </aside>
        </div>
      </section>

      {/* 2b. Behind the Story (between Trailers & Streaming and About the Director) */}
      {movie_id && (
        <BehindTheStory
          key={`story-${movie_id}`}
          movieId={movie_id}
          imdbId={imdb_id || ''}
        />
      )}

      {/* 3. Movie Backdrops & Image Gallery */}
      {movie_id && (
        <MovieImageGallery key={`gallery-${movie_id}`} movieId={movie_id} movieTitle={title} />
      )}

      {/* 4. Cast Modal Popup */}
      {selectedCastModal && (
        <div className="modal-overlay-custom" onClick={() => setSelectedCastModal(null)}>
          <div className="modal-content-custom" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header-custom" style={{ backgroundColor: '#e50914', color: 'white' }}>
              <h5 className="modal-title">{selectedCastModal.name}</h5>
              <button className="modal-close-x" onClick={() => setSelectedCastModal(null)}>
                &times;
              </button>
            </div>
            <div className="modal-body-custom">
              <img
                className="profile-pic"
                src={selectedCastModal.profile || 'https://via.placeholder.com/250x400?text=No+Photo'}
                alt={selectedCastModal.name}
              />
              <div style={{ marginLeft: '20px' }}>
                <p><strong>Character:</strong> {selectedCastModal.character || 'Actor'}</p>
                <p>Click below to explore full filmography and biography.</p>
                <button
                  className="btn btn-danger"
                  style={{ backgroundColor: '#e50914', borderColor: '#e50914', marginTop: '15px' }}
                  onClick={() => {
                    setSelectedCastModal(null);
                    navigate(`/actor/${selectedCastModal.id}`);
                  }}
                >
                  View Full Actor Page →
                </button>
              </div>
            </div>
            <div className="modal-footer-custom">
              <button
                type="button"
                className="btn btn-secondary"
                style={{ backgroundColor: '#6c757d', color: '#fff', border: 'none', padding: '6px 16px', borderRadius: '4px', cursor: 'pointer' }}
                onClick={() => setSelectedCastModal(null)}
              >
                Close
              </button>
            </div>
          </div>
        </div>
      )}

      {/* 4. Top Cast Section (Left-aligned IMDb Style, 1 Line Horizontal Scroll on Mobile, Circular Photos) */}
      {castsList && castsList.length > 0 && (
        <div className="section-container" style={{ maxWidth: '1400px', margin: '45px auto 0 auto', padding: '0 20px', width: '100%', boxSizing: 'border-box' }}>
          <div className="section-header-left" style={{ textAlign: 'left', marginBottom: '18px' }}>
            <h3 style={{ color: headingColor, fontWeight: 'bold', fontSize: '26px', margin: 0, display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span style={{ color: '#e50914', fontSize: '28px', fontWeight: 'bold' }}>|</span> Top Cast
            </h3>
          </div>

          <div className="movie-content cast-content-scroll" style={{ justifyContent: 'flex-start' }}>
            {castsList.map((c, idx) => (
              <div
                key={idx}
                className="cast-card-item"
                title={`Click to know more about ${c.name}`}
                onClick={() => setSelectedCastModal(c)}
              >
                <div className="imghvr cast-imghvr">
                  <img
                    className="card-img-top cast-img"
                    alt={`${c.name} - profile`}
                    src={c.profile || 'https://via.placeholder.com/250x250?text=No+Photo'}
                  />
                  <figcaption className="img cast-fig-overlay">
                    <button
                      className="card-btn btn btn-danger"
                      onClick={(e) => {
                        e.stopPropagation();
                        navigate(`/actor/${c.id}`);
                      }}
                    >
                      Know More
                    </button>
                  </figcaption>
                </div>
                <div className="card-body" style={{ textAlign: 'center', padding: '10px 4px' }}>
                  <h5 className="card-title" style={{ fontSize: '15px', fontWeight: 'bold', margin: '4px 0' }}>{c.name}</h5>
                  {c.character && (
                    <h6 style={{ color: isDark ? '#aaa' : '#756969', fontSize: '13px', margin: 0 }}>
                      {c.character}
                    </h6>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* 5. About The Director (Editorial Filmmaker Profile) */}
      <DirectorSection
        key={`director-${movie_id || director_name}`}
        directorName={director_name}
        directorImage={director_image}
        directorBio={director_bio}
        directorRoles={director_roles}
        notableWorks={director_notable_works}
        headingColor={headingColor}
      />

      {/* 6. Soundtrack & Music Section */}
      {movie_id && (
        <MovieSoundtrack
          key={`soundtrack-${movie_id}`}
          movieId={movie_id}
          movieTitle={title}
          releaseDate={release_date}
          backdropUrl={backdrop || poster}
        />
      )}

      {/* 7. Community Reviews Section (Preview: 5 reviews + full-dataset AI sentiment) */}
      <ReviewsSection
        key={`reviews-${movie_id || title}`}
        reviews={reviews}
        movieTitle={title}
        movieData={movieData}
        previewLimit={5}
        headingColor={headingColor}
        subtitleColor={subtitleColor}
      />

      {/* 7. Movie Franchise Timeline & Chronological Order */}
      {movie_id && (
        <FranchiseTimeline
          key={`franchise-${movie_id}`}
          movieId={movie_id}
          collectionId={belongs_to_collection?.id || null}
          movieTitle={title}
        />
      )}

      {/* 8. Recommended Movies Section */}
      {recMoviesList && recMoviesList.length > 0 && (
        <div className="section-container recommended-section-outer" style={{ maxWidth: '1400px', margin: '45px auto 30px auto', padding: '0 20px', width: '100%', boxSizing: 'border-box' }}>
          <div className="section-header-left" style={{ textAlign: 'left', marginBottom: '18px' }}>
            <h3 style={{ color: headingColor, fontWeight: 'bold', fontSize: '26px', margin: 0, display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span style={{ color: '#e50914', fontSize: '28px', fontWeight: 'bold' }}>|</span> More Like This
            </h3>
          </div>

          <div className="movie-content recommended-content-scroll">
            {recMoviesList.map((m, idx) => {
              const rawTitle = m?.title || '';
              const displayTitle = m?.original_title || formatTitleCase(rawTitle);
              const cardRating = getCardRating(m?.vote_average);
              const cardYear = getCardYear(m);

              return (
                <HoverPreviewCard
                  key={`${rawTitle}-${idx}`}
                  previewKey={`rec-${movie_id}-${rawTitle}-${idx}`}
                  movieId={m?.id || m?.movie_id || null}
                  movieTitle={rawTitle}
                  displayTitle={displayTitle}
                  poster={m.poster || ''}
                  rating={cardRating}
                  onOpenMovie={onSelectRecommendedMovie}
                >
                  <div
                    role="button"
                    tabIndex={0}
                    className="franchise-card recommended-card-item"
                    title={displayTitle}
                    onClick={() => {
                      if (onSelectRecommendedMovie) {
                        onSelectRecommendedMovie(rawTitle);
                      }
                    }}
                    onKeyDown={(e) => {
                      if ((e.key === 'Enter' || e.key === ' ') && onSelectRecommendedMovie) {
                        e.preventDefault();
                        onSelectRecommendedMovie(rawTitle);
                      }
                    }}
                  >
                    <div className="franchise-poster-wrap imghvr">
                      <img
                        className="franchise-poster-img"
                        alt={`${displayTitle} poster`}
                        src={m.poster || 'https://via.placeholder.com/240x360?text=No+Poster'}
                        loading="lazy"
                        decoding="async"
                      />
                      <figcaption className="fig">
                        <button
                          type="button"
                          className="card-btn btn btn-danger"
                          onClick={(e) => {
                            e.stopPropagation();
                            if (onSelectRecommendedMovie) {
                              onSelectRecommendedMovie(rawTitle);
                            }
                          }}
                        >
                          Explore Movie
                        </button>
                      </figcaption>
                      {cardRating && (
                        <span className="franchise-rating-badge">
                          <Star size={11} fill="#ffd700" color="#ffd700" aria-hidden="true" />
                          <span>{cardRating}</span>
                        </span>
                      )}
                    </div>
                    <div className="franchise-card-body">
                      <h5 className="franchise-card-title">{displayTitle}</h5>
                      {cardYear && (
                        <div className="franchise-card-meta">
                          <span>{cardYear}</span>
                        </div>
                      )}
                    </div>
                  </div>
                </HoverPreviewCard>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
