import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Calendar, Clock, Star, Bookmark, Check, Share2, TrendingUp, Sparkles } from 'lucide-react';
import { useWatchlist } from '../context/WatchlistContext';
import { useTheme } from '../context/ThemeContext';
import MovieImageGallery from './MovieImageGallery';
import FranchiseTimeline from './FranchiseTimeline';

export default function RecommendationView({ movieData, onSelectRecommendedMovie }) {
  const [selectedCastModal, setSelectedCastModal] = useState(null);
  const [isDirectorBioExpanded, setIsDirectorBioExpanded] = useState(false);
  const [expandedReviews, setExpandedReviews] = useState({});
  const [copiedLink, setCopiedLink] = useState(false);

  const navigate = useNavigate();
  const { isInWatchlist, addToWatchlist, removeFromWatchlist } = useWatchlist();
  const { isDark } = useTheme();

  if (!movieData) return null;

  const {
    movie_id,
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

  const toggleReview = (idx) => {
    setExpandedReviews(prev => ({
      ...prev,
      [idx]: !prev[idx]
    }));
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

  // --- Unique Hero Widget Data: Live NLP Sentiment Pulse & Box Office ROI ---
  const parseCurrency = (val) => {
    if (!val || val === 'N/A') return null;
    const cleaned = Number(String(val).replace(/[^0-9.]/g, ''));
    return Number.isFinite(cleaned) && cleaned > 0 ? cleaned : null;
  };

  const formatCompactUsd = (num) => {
    const abs = Math.abs(num);
    const sign = num < 0 ? '-' : '';
    if (abs >= 1e9) return `${sign}$${(abs / 1e9).toFixed(2)}B`;
    if (abs >= 1e6) return `${sign}$${(abs / 1e6).toFixed(abs >= 1e8 ? 0 : 1)}M`;
    if (abs >= 1e3) return `${sign}$${Math.round(abs / 1e3)}K`;
    return `${sign}$${Math.round(abs)}`;
  };

  const reviewList = Array.isArray(reviews) ? reviews : [];
  const totalReviews = reviewList.length;
  const positiveReviews = reviewList.filter(
    (r) => String(r?.sentiment || '').toLowerCase() === 'good'
  ).length;
  const criticalReviews = totalReviews - positiveReviews;
  const avgConfidenceValues = reviewList
    .map((r) => Number.parseFloat(String(r?.confidence || '').replace('%', '')))
    .filter((n) => Number.isFinite(n));
  const avgConfidence = avgConfidenceValues.length
    ? Math.round(avgConfidenceValues.reduce((a, b) => a + b, 0) / avgConfidenceValues.length)
    : null;

  const hasSentimentData = totalReviews > 0;
  const pulsePercent = hasSentimentData
    ? Math.round((positiveReviews / totalReviews) * 100)
    : Number.isFinite(numericRating)
    ? Math.round(numericRating * 10)
    : null;

  const getPulseVerdict = () => {
    if (pulsePercent === null) return 'Awaiting Audience';
    if (pulsePercent >= 80) return 'Strongly Acclaimed';
    if (pulsePercent >= 65) return 'Generally Positive';
    if (pulsePercent >= 45) return 'Mixed Reception';
    return 'Polarizing';
  };

  const getPulseAccent = () => {
    if (pulsePercent === null) return '#94a3b8';
    if (pulsePercent >= 70) return '#22c55e';
    if (pulsePercent >= 45) return '#f59e0b';
    return '#ef4444';
  };

  const budgetNum = parseCurrency(budget);
  const revenueNum = parseCurrency(revenue);
  const hasRoiData = Boolean(budgetNum && revenueNum);
  const roiMultiple = hasRoiData ? revenueNum / budgetNum : null;
  const netProfit = hasRoiData ? revenueNum - budgetNum : null;
  const roiBarPct = hasRoiData ? Math.min(100, Math.round((budgetNum / revenueNum) * 100)) : 0;

  const getRoiVerdict = (mult) => {
    if (mult >= 3) return { label: 'Blockbuster', tone: 'is-hit' };
    if (mult >= 1.8) return { label: 'Box Office Hit', tone: 'is-hit' };
    if (mult >= 1) return { label: 'Break-Even', tone: 'is-mid' };
    return { label: 'Underperformed', tone: 'is-low' };
  };
  const roiVerdict = roiMultiple !== null ? getRoiVerdict(roiMultiple) : null;

  const handleCopyShareLink = async () => {
    try {
      const shareUrl = `${window.location.origin}/movie/${encodeURIComponent(title)}`;
      await navigator.clipboard.writeText(shareUrl);
      setCopiedLink(true);
      setTimeout(() => setCopiedLink(false), 1800);
    } catch {
      // Clipboard API may be blocked in insecure contexts
    }
  };

  const handleJumpToReviews = () => {
    const el = document.querySelector('.reviews-container');
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  };

  const ringRadius = 32;
  const ringCircumference = 2 * Math.PI * ringRadius;
  const ringOffset =
    pulsePercent !== null
      ? ringCircumference * (1 - Math.max(0, Math.min(100, pulsePercent)) / 100)
      : ringCircumference;
  const pulseAccent = getPulseAccent();

  return (
    <div>
      {/* 1. Cinematic Hero Banner */}
      <section id="mycontent" className="movie-hero">
        <div className="movie-hero-backdrop-wrap" aria-hidden="true">
          <div
            className="movie-hero-backdrop"
            style={{ backgroundImage: `url('${backdrop || poster}')` }}
          />
          <div className="movie-hero-overlay-left" />
          <div className="movie-hero-overlay-bottom" />
        </div>

        <div id="mcontent" className="movie-hero-inner">
          {/* Movie Poster */}
          <div className="movie-hero-poster-wrap">
            <img
              className="movie-hero-poster"
              src={poster}
              alt={title}
            />
          </div>

          {/* Movie Details & Actions */}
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

          {/* Right Side: Live Audience Pulse (NLP Sentiment) & Box Office ROI HUD */}
          {(pulsePercent !== null || hasRoiData) && (
            <aside className="movie-hero-pulse" aria-label="Audience sentiment and box office insights">
              <div className="hero-pulse-header">
                <span className="hero-pulse-eyebrow">
                  <Sparkles size={13} aria-hidden="true" />
                  <span>{hasSentimentData ? 'AI Audience Pulse' : 'Audience Score'}</span>
                </span>
                <button
                  type="button"
                  className={`hero-share-btn ${copiedLink ? 'is-copied' : ''}`}
                  onClick={handleCopyShareLink}
                  title="Copy movie link"
                  aria-label="Copy link to this movie"
                >
                  {copiedLink ? <Check size={13} /> : <Share2 size={13} />}
                  <span>{copiedLink ? 'Copied' : 'Share'}</span>
                </button>
              </div>

              {pulsePercent !== null && (
                <button
                  type="button"
                  className="hero-pulse-meter"
                  onClick={handleJumpToReviews}
                  title="Jump to audience reviews"
                >
                  <div className="hero-ring-wrap">
                    <svg className="hero-ring-svg" width="78" height="78" viewBox="0 0 78 78" aria-hidden="true">
                      <circle
                        cx="39"
                        cy="39"
                        r={ringRadius}
                        className="hero-ring-track"
                      />
                      <circle
                        cx="39"
                        cy="39"
                        r={ringRadius}
                        className="hero-ring-progress"
                        style={{
                          stroke: pulseAccent,
                          strokeDasharray: ringCircumference,
                          strokeDashoffset: ringOffset,
                        }}
                      />
                    </svg>
                    <div className="hero-ring-center">
                      <span className="hero-ring-value" style={{ color: pulseAccent }}>
                        {pulsePercent}%
                      </span>
                      <span className="hero-ring-unit">
                        {hasSentimentData ? 'POS' : 'SCORE'}
                      </span>
                    </div>
                  </div>

                  <div className="hero-pulse-summary">
                    <span className="hero-pulse-verdict">{getPulseVerdict()}</span>
                    {hasSentimentData ? (
                      <>
                        <span className="hero-pulse-sub">
                          <span className="hero-pos-count">{positiveReviews} Positive</span>
                          {' · '}
                          <span className="hero-neg-count">{criticalReviews} Critical</span>
                        </span>
                        {avgConfidence !== null && (
                          <span className="hero-pulse-conf">
                            Avg NLP confidence: {avgConfidence}%
                          </span>
                        )}
                      </>
                    ) : (
                      <span className="hero-pulse-sub">
                        Based on TMDB community rating
                      </span>
                    )}
                  </div>
                </button>
              )}

              {hasRoiData && (
                <div className="hero-roi-section">
                  <div className="hero-roi-top">
                    <span className="hero-roi-title">
                      <TrendingUp size={13} aria-hidden="true" />
                      <span>Box Office ROI</span>
                    </span>
                    <span className={`hero-roi-pill ${roiVerdict.tone}`}>
                      {roiMultiple.toFixed(1)}× · {roiVerdict.label}
                    </span>
                  </div>

                  <div className="hero-roi-bar-track" aria-hidden="true">
                    <div
                      className="hero-roi-bar-rev"
                      style={{ width: `${Math.min(100, Math.max(12, 100 - roiBarPct))}%` }}
                    />
                  </div>

                  <div className="hero-roi-bottom">
                    <span>
                      Net:{' '}
                      <strong className={netProfit >= 0 ? 'is-profit' : 'is-loss'}>
                        {netProfit >= 0 ? '+' : ''}
                        {formatCompactUsd(netProfit)}
                      </strong>
                    </span>
                    <span className="hero-roi-ratio">
                      {formatCompactUsd(budgetNum)} → {formatCompactUsd(revenueNum)}
                    </span>
                  </div>
                </div>
              )}
            </aside>
          )}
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
                <h4 className="video-label" style={{ color: headingColor }}>🎥 Watch the Teaser</h4>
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
                <h4 className="video-label" style={{ color: headingColor }}>🎬 Watch the Trailer</h4>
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

          <div className="vertical-line" />

          <div className="providers-container">
            <h6 className="streaming-heading">Streaming on:</h6>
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
                <p style={{ color: subtitleColor, fontSize: '14px', margin: 0 }}>Check local streaming platforms</p>
              )}
            </div>

            <div className="streaming-meta-list">
              {budget && budget !== 'N/A' && (
                <h6 id="budget" className="streaming-meta-item">
                  <span className="streaming-meta-label">BUDGET:</span> $&nbsp;{budget}
                </h6>
              )}

              {revenue && revenue !== 'N/A' && (
                <h6 id="budget" className="streaming-meta-item">
                  <span className="streaming-meta-label">REVENUE:</span> $&nbsp;{revenue}
                </h6>
              )}

              {original_language && (
                <h6 id="budget" className="streaming-meta-item">
                  <span className="streaming-meta-label">ORIGINAL LANGUAGE:</span> &nbsp;{original_language}
                </h6>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* 3. Movie Backdrops & Image Gallery */}
      {movie_id && (
        <MovieImageGallery key={movie_id} movieId={movie_id} movieTitle={title} />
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

      {/* 5. About The Director (Left-aligned IMDb Style Card - Full Width) */}
      <div className="section-container" style={{ maxWidth: '1400px', margin: '45px auto 0 auto', padding: '0 20px', width: '100%', boxSizing: 'border-box' }}>
        <div className="section-header-left" style={{ textAlign: 'left', marginBottom: '18px' }}>
          <h3 style={{ color: headingColor, fontWeight: 'bold', fontSize: '26px', margin: 0, display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ color: '#e50914', fontSize: '28px', fontWeight: 'bold' }}>|</span> About the Director
          </h3>
        </div>

        <div className="director-section" style={{ width: '100%', maxWidth: '100%', margin: '0 0 30px 0', boxSizing: 'border-box' }}>
          {director_image && (
            <div className="director-image">
              <img
                src={director_image}
                alt={`Director ${director_name}`}
                onError={(e) => { e.target.src = 'https://via.placeholder.com/220x280?text=No+Photo'; }}
              />
            </div>
          )}
          <div className="director-info">
            <h2>Director: {director_name || 'Unknown'}</h2>
            <div className="director-bio-container">
              <p style={{ margin: 0 }}>
                <strong>Bio: </strong>
                {director_bio && director_bio.length > 280 && !isDirectorBioExpanded
                  ? `${director_bio.slice(0, 280)}...`
                  : (director_bio || 'Biography not available for this director.')}
                {director_bio && director_bio.length > 280 && (
                  <button
                    onClick={() => setIsDirectorBioExpanded(!isDirectorBioExpanded)}
                    className="read-more-btn"
                    style={{
                      background: 'none',
                      border: 'none',
                      color: '#e50914',
                      fontWeight: 'bold',
                      fontSize: '14px',
                      cursor: 'pointer',
                      marginLeft: '6px',
                      padding: 0,
                      textDecoration: 'underline'
                    }}
                  >
                    {isDirectorBioExpanded ? 'Show Less' : 'See More'}
                  </button>
                )}
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* 6. User Reviews Section (Left-aligned IMDb Style) */}
      <div className="section-container reviews-container" style={{ maxWidth: '1400px', margin: '45px auto 0 auto', padding: '0 20px', width: '100%', boxSizing: 'border-box', textAlign: 'left' }}>
        <div className="section-header-left" style={{ textAlign: 'left', marginBottom: '18px' }}>
          <h3 style={{ color: headingColor, fontWeight: 'bold', fontSize: '26px', margin: 0, display: 'flex', alignItems: 'center', gap: '10px' }}>
            <span style={{ color: '#e50914', fontSize: '28px', fontWeight: 'bold' }}>|</span> User Reviews
          </h3>
        </div>

        {reviews && reviews.length > 0 ? (
          <div className="reviews-table-wrapper" style={{ margin: 0, padding: 0 }}>

            {/* Desktop / Tablet Reviews Table */}
            <div className="table-responsive reviews-desktop-table" style={{ overflowX: 'auto', WebkitOverflowScrolling: 'touch', width: '100%' }}>
              <table className="table table-bordered table-custom" bordercolor="white" style={{ color: 'white', minWidth: '650px', borderRadius: '12px', overflow: 'hidden' }}>
                <thead>
                  <tr style={{ backgroundColor: isDark ? '#1f1f1f' : '#2d2d2d' }}>
                    <th scope="col" style={{ width: '55%', color: '#ffffff', fontSize: '16px', fontWeight: 'bold', textAlign: 'left', paddingLeft: '16px' }}>
                      User Comments
                    </th>
                    <th scope="col" style={{ width: '22%', color: '#ffffff', fontSize: '16px', fontWeight: 'bold', textAlign: 'center' }}>
                      Author & Rating
                    </th>
                    <th scope="col" style={{ width: '23%', color: '#ffffff', fontSize: '16px', fontWeight: 'bold', textAlign: 'center' }}>
                      Sentiment Analysis
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {reviews.map((rev, i) => {
                    const isExpanded = !!expandedReviews[i];
                    const isLong = rev.content && rev.content.length > 220;
                    const contentToShow = isLong && !isExpanded ? `${rev.content.slice(0, 220)}...` : rev.content;

                    return (
                      <tr key={i} style={{ backgroundColor: '#e5091485' }}>
                        <td style={{ textAlign: 'left', padding: '14px 16px', fontSize: '14px', lineHeight: '1.6', color: 'white' }}>
                          <span>{contentToShow}</span>
                          {isLong && (
                            <button
                              onClick={() => toggleReview(i)}
                              style={{
                                background: 'none',
                                border: 'none',
                                color: '#ffd700',
                                fontWeight: 'bold',
                                fontSize: '13px',
                                cursor: 'pointer',
                                marginLeft: '6px',
                                padding: 0,
                                textDecoration: 'underline'
                              }}
                            >
                              {isExpanded ? 'Show Less' : 'See More'}
                            </button>
                          )}
                        </td>
                        <td style={{ verticalAlign: 'middle', textAlign: 'center', color: 'white', padding: '10px' }}>
                          <strong style={{ fontSize: '15px' }}>{rev.author || 'Anonymous'}</strong><br />
                          <span style={{ color: '#ffd700', fontSize: '15px', fontWeight: 'bold' }}>
                            ★ {rev.rating || 'N/A'}
                          </span>
                        </td>
                        <td style={{ verticalAlign: 'middle', textAlign: 'center', fontSize: '15px', color: 'white', padding: '10px' }}>
                          <strong>{rev.sentiment}</strong> :{' '}
                          <span style={{ fontSize: '22px' }}>
                            {rev.sentiment === 'Good' ? '😃' : '😔'}
                          </span>
                          {rev.confidence && (
                            <>
                              <br />
                              <small style={{ color: '#f8f9fa' }}>({rev.confidence} confident)</small>
                            </>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {/* Mobile Dedicated Reviews Cards View (Stacking clean cards with 'See More') */}
            <div className="reviews-mobile-cards">
              {reviews.map((rev, i) => {
                const isExpanded = !!expandedReviews[i];
                const isLong = rev.content && rev.content.length > 160;
                const contentToShow = isLong && !isExpanded ? `${rev.content.slice(0, 160)}...` : rev.content;

                return (
                  <div
                    key={i}
                    className="review-mobile-card"
                    style={{
                      backgroundColor: '#e5091490',
                      borderRadius: '16px',
                      padding: '16px',
                      marginBottom: '14px',
                      color: 'white',
                      textAlign: 'left',
                      boxShadow: '0 4px 12px rgba(0,0,0,0.3)',
                      border: '1px solid rgba(255,255,255,0.15)'
                    }}
                  >
                    {/* Header with author, rating, sentiment */}
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px', borderBottom: '1px solid rgba(255,255,255,0.2)', paddingBottom: '8px' }}>
                      <div>
                        <strong style={{ fontSize: '15px', color: '#ffffff' }}>{rev.author || 'Anonymous'}</strong>
                        <div style={{ color: '#ffd700', fontSize: '13px', fontWeight: 'bold', marginTop: '2px' }}>
                          ★ {rev.rating || 'N/A'}
                        </div>
                      </div>
                      <div style={{ textAlign: 'right' }}>
                        <span style={{ fontSize: '13px', fontWeight: 'bold', backgroundColor: 'rgba(0,0,0,0.4)', padding: '3px 8px', borderRadius: '10px', display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                          {rev.sentiment} {rev.sentiment === 'Good' ? '😃' : '😔'}
                        </span>
                        {rev.confidence && (
                          <div style={{ fontSize: '11px', color: '#f0f0f0', marginTop: '2px' }}>
                            {rev.confidence}
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Review Body with See More */}
                    <div style={{ fontSize: '14px', lineHeight: '1.6', color: '#ffffff' }}>
                      {contentToShow}
                      {isLong && (
                        <button
                          onClick={() => toggleReview(i)}
                          style={{
                            background: 'none',
                            border: 'none',
                            color: '#ffd700',
                            fontWeight: 'bold',
                            fontSize: '13px',
                            cursor: 'pointer',
                            marginLeft: '6px',
                            padding: 0,
                            textDecoration: 'underline'
                          }}
                        >
                          {isExpanded ? 'Show Less' : 'See More'}
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>

          </div>
        ) : (
          <div style={{ color: headingColor, margin: '20px 0' }}>
            <h4 style={{ color: subtitleColor, fontWeight: 'normal' }}>No reviews available for this movie yet. Stay tuned!</h4>
          </div>
        )}
      </div>

      {/* 7. Movie Franchise Timeline & Chronological Order */}
      {movie_id && (
        <FranchiseTimeline
          key={movie_id}
          movieId={movie_id}
          collectionId={belongs_to_collection?.id || null}
          movieTitle={title}
        />
      )}

      {/* 8. Recommended Movies Section */}
      {recMoviesList && recMoviesList.length > 0 && (
        <div className="section-container" style={{ maxWidth: '1400px', margin: '45px auto 30px auto', padding: '0 20px', width: '100%', boxSizing: 'border-box' }}>
          <div className="section-header-left" style={{ textAlign: 'left', marginBottom: '18px' }}>
            <h3 style={{ color: headingColor, fontWeight: 'bold', fontSize: '26px', margin: 0, display: 'flex', alignItems: 'center', gap: '10px' }}>
              <span style={{ color: '#e50914', fontSize: '28px', fontWeight: 'bold' }}>|</span> More Like This
            </h3>
          </div>

          <div className="movie-content recommended-content-scroll">
            {recMoviesList.map((m, idx) => (
              <div
                key={idx}
                className="card recommended-card-item"
                title={m.title}
                onClick={() => {
                  if (onSelectRecommendedMovie) {
                    onSelectRecommendedMovie(m.title);
                  }
                }}
              >
                <div className="imghvr">
                  <img
                    className="card-img-top"
                    alt={`${m.title} - poster`}
                    src={m.poster || 'https://via.placeholder.com/240x360?text=No+Poster'}
                  />
                  <figcaption className="fig">
                    <button className="card-btn btn btn-danger"> Explore Movie </button>
                  </figcaption>
                </div>
                <div className="card-body" style={{ padding: '14px 10px', textAlign: 'center' }}>
                  <h5 className="card-title" style={{ fontSize: '15px', fontWeight: 'bold', margin: 0, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                    {m.title}
                  </h5>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
