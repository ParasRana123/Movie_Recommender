import React, { useEffect, useRef, useState, useCallback } from 'react';
import {
  Music,
  ExternalLink,
  Disc3,
  AlertCircle,
  RefreshCw,
  ChevronDown,
  ChevronUp,
} from 'lucide-react';
import { fetchMovieSoundtrack } from '../api/movieApi';
import { useTheme } from '../context/ThemeContext';

const INITIAL_VISIBLE_TRACKS = 5;

function isSafeHttpUrl(url) {
  if (!url || typeof url !== 'string') return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

function SpotifyIcon({ size = 16 }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
    >
      <path d="M12 0C5.4 0 0 5.4 0 12s5.4 12 12 12 12-5.4 12-12S18.66 0 12 0zm5.521 17.34c-.24.359-.66.48-1.021.24-2.82-1.74-6.36-2.101-10.561-1.141-.418.122-.779-.179-.899-.539-.12-.421.18-.78.54-.9 4.56-1.021 8.52-.6 11.64 1.32.42.18.479.659.301 1.02zm1.44-3.3c-.301.42-.841.6-1.262.3-3.239-1.98-8.159-2.58-11.939-1.38-.479.12-1.02-.12-1.14-.6-.12-.48.12-1.021.6-1.141C9.6 9.9 15 10.561 18.72 12.84c.361.181.54.78.241 1.2zm.12-3.36C15.24 8.4 8.82 8.16 5.16 9.301c-.6.179-1.2-.181-1.38-.721-.18-.601.18-1.2.72-1.381 4.26-1.26 11.28-1.02 15.721 1.621.539.3.719 1.02.419 1.56-.299.421-1.02.599-1.559.3z" />
    </svg>
  );
}

export default function MovieSoundtrack({
  movieId,
  movieTitle = '',
  releaseDate = '',
  backdropUrl = '',
}) {
  const { isDark } = useTheme();
  const requestSeqRef = useRef(0);

  const [soundtrack, setSoundtrack] = useState(null);
  const [loading, setLoading] = useState(Boolean(movieId));
  const [error, setError] = useState('');
  const [artworkBroken, setArtworkBroken] = useState(false);
  const [backdropBrokenUrl, setBackdropBrokenUrl] = useState('');
  const [backdropLoadedUrl, setBackdropLoadedUrl] = useState('');
  const [showAllTracks, setShowAllTracks] = useState(false);

  const loadSoundtrack = useCallback(
    async (forceRefresh = false) => {
      if (!movieId) {
        setLoading(false);
        return;
      }
      const seq = requestSeqRef.current + 1;
      requestSeqRef.current = seq;
      setLoading(true);
      setError('');
      try {
        const res = await fetchMovieSoundtrack(movieId, {
          title: movieTitle,
          releaseYear: releaseDate,
          forceRefresh,
        });
        if (requestSeqRef.current !== seq) return;
        setSoundtrack(res.has_soundtrack ? res.soundtrack : null);
        setArtworkBroken(false);
        setShowAllTracks(false);
      } catch (err) {
        if (requestSeqRef.current !== seq) return;
        console.error('Error loading movie soundtrack:', err);
        setError(err.message || 'Unable to load soundtrack information.');
        setSoundtrack(null);
      } finally {
        if (requestSeqRef.current === seq) {
          setLoading(false);
        }
      }
    },
    [movieId, movieTitle, releaseDate]
  );

  // Parent keys this component by movieId so state resets cleanly across navigations
  useEffect(() => {
    if (!movieId) return undefined;
    let cancelled = false;

    fetchMovieSoundtrack(movieId, {
      title: movieTitle,
      releaseYear: releaseDate,
    })
      .then((res) => {
        if (!cancelled) {
          setSoundtrack(res.has_soundtrack ? res.soundtrack : null);
          setArtworkBroken(false);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          console.error('Error loading movie soundtrack:', err);
          setError(err.message || 'Unable to load soundtrack information.');
          setSoundtrack(null);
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
  }, [movieId, movieTitle, releaseDate]);

  const headingColor = isDark ? '#ffffff' : '#333333';
  const subtitleColor = isDark ? '#aaaaaa' : '#777777';

  const rawTracks = Array.isArray(soundtrack?.tracks) ? soundtrack.tracks : [];
  const seenTrackKeys = new Set();
  const tracks = rawTracks.filter((t) => {
    const dedupKey = `${t?.track_number || ''}|${String(t?.title || '').trim().toLowerCase()}`;
    if (!t?.title || seenTrackKeys.has(dedupKey)) return false;
    seenTrackKeys.add(dedupKey);
    return true;
  });

  const visibleTracks = showAllTracks ? tracks : tracks.slice(0, INITIAL_VISIBLE_TRACKS);
  const hasMoreTracks = tracks.length > INITIAL_VISIBLE_TRACKS;

  const hasValidSpotify = isSafeHttpUrl(soundtrack?.spotify_url);
  const hasValidApple = isSafeHttpUrl(soundtrack?.apple_music_url);
  const showArtwork = isSafeHttpUrl(soundtrack?.artwork) && !artworkBroken;
  const showMovieBackdrop =
    isSafeHttpUrl(backdropUrl) && backdropBrokenUrl !== backdropUrl;
  const isBackdropReady = showMovieBackdrop && backdropLoadedUrl === backdropUrl;

  return (
    <section
      id="soundtrack-section"
      className="section-container soundtrack-section"
      aria-label={`${movieTitle} soundtrack and music`}
    >
      {/* Section Heading */}
      <div className="soundtrack-header">
        <div className="section-header-left" style={{ textAlign: 'left' }}>
          <h3 className="soundtrack-heading" style={{ color: headingColor }}>
            <span className="soundtrack-heading-accent">|</span>
            Soundtrack &amp; Music
          </h3>
          <p className="soundtrack-subtitle" style={{ color: subtitleColor }}>
            Official film score and soundtrack highlights
          </p>
        </div>
      </div>

      {/* Compact Loading State */}
      {loading && (
        <div className="soundtrack-status-row" role="status" aria-live="polite">
          <span className="soundtrack-status-spinner" aria-hidden="true" />
          <span>Loading soundtrack details…</span>
        </div>
      )}

      {/* Error State */}
      {!loading && error && (
        <div className="gallery-state-card gallery-error-card" role="alert">
          <AlertCircle size={24} className="gallery-state-icon" />
          <p className="gallery-state-title">Couldn&apos;t load soundtrack data</p>
          <p className="gallery-state-desc">{error}</p>
          <button
            type="button"
            className="gallery-retry-btn"
            onClick={() => loadSoundtrack(true)}
          >
            <RefreshCw size={14} />
            <span>Retry</span>
          </button>
        </div>
      )}

      {/* Empty State */}
      {!loading && !error && !soundtrack && (
        <div className="soundtrack-empty-row">
          <Music size={18} aria-hidden="true" />
          <span>
            No official soundtrack release found for {movieTitle || 'this movie'}.
          </span>
        </div>
      )}

      {/* Compact Refined Soundtrack Container */}
      {!loading && !error && soundtrack && (
        <div className="soundtrack-card">
          {showMovieBackdrop && (
            <>
              <img
                key={backdropUrl}
                src={backdropUrl}
                alt=""
                aria-hidden="true"
                loading="lazy"
                decoding="async"
                className={`soundtrack-movie-bg ${isBackdropReady ? 'is-loaded' : ''}`}
                onLoad={() => setBackdropLoadedUrl(backdropUrl)}
                onError={() => setBackdropBrokenUrl(backdropUrl)}
              />
              <div className="soundtrack-movie-scrim" aria-hidden="true" />
            </>
          )}
          {showArtwork && (
            <img
              src={soundtrack.artwork}
              alt=""
              aria-hidden="true"
              className="soundtrack-ambient"
            />
          )}

          {/* Top Row: Square Artwork + Album Info + Spotify Action */}
          <div className="soundtrack-top">
            <div className="soundtrack-cover">
              {showArtwork ? (
                <img
                  src={soundtrack.artwork}
                  alt={`${soundtrack.title} album cover`}
                  className="soundtrack-cover-img"
                  loading="lazy"
                  decoding="async"
                  onError={() => setArtworkBroken(true)}
                />
              ) : (
                <div className="soundtrack-cover-fallback" aria-hidden="true">
                  <Disc3 size={38} />
                </div>
              )}
            </div>

            <div className="soundtrack-info">
              <h4 className="soundtrack-title">{soundtrack.title}</h4>
              <p className="soundtrack-composer">{soundtrack.artist}</p>
              <div className="soundtrack-meta">
                {soundtrack.release_year ? <span>{soundtrack.release_year}</span> : null}
                {soundtrack.release_year && soundtrack.track_count > 0 ? (
                  <span className="soundtrack-sep" aria-hidden="true">•</span>
                ) : null}
                {soundtrack.track_count > 0 ? (
                  <span>{soundtrack.track_count} tracks</span>
                ) : null}
              </div>

              <div className="soundtrack-links">
                {hasValidSpotify && (
                  <a
                    href={soundtrack.spotify_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="soundtrack-spotify-cta"
                  >
                    <SpotifyIcon size={16} />
                    <span>
                      {soundtrack.spotify_is_direct ? 'Open on Spotify' : 'Listen on Spotify'}
                    </span>
                    <ExternalLink size={13} aria-hidden="true" />
                  </a>
                )}

                {hasValidApple && (
                  <a
                    href={soundtrack.apple_music_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="soundtrack-apple-link"
                  >
                    <span>Apple Music</span>
                    <ExternalLink size={12} aria-hidden="true" />
                  </a>
                )}
              </div>
            </div>
          </div>

          {/* Compact Tracklist (5 initially, expandable via View All Tracks) */}
          {tracks.length > 0 && (
            <div className="soundtrack-tracks-wrap">
              <div className="soundtrack-tracks-head" aria-hidden="true">
                <span className="st-num-col">#</span>
                <span>Track</span>
                <span className="st-dur-col">Time</span>
              </div>

              <div
                className={`soundtrack-tracks ${showAllTracks ? 'is-expanded' : ''}`}
                role="list"
              >
                {visibleTracks.map((track, idx) => (
                  <div
                    key={`${track.track_number}-${track.title}-${idx}`}
                    role="listitem"
                    className="soundtrack-row"
                  >
                    <span className="st-num-col st-row-num">{track.track_number}</span>
                    <div className="st-row-text">
                      <span className="st-row-title">{track.title}</span>
                      <span className="st-row-artist">{track.artist}</span>
                    </div>
                    <span className="st-dur-col st-row-dur">{track.duration || '—'}</span>
                  </div>
                ))}
              </div>

              {hasMoreTracks && (
                <div className="soundtrack-toggle-wrap">
                  <button
                    type="button"
                    className="soundtrack-view-all-btn"
                    onClick={() => setShowAllTracks((prev) => !prev)}
                    aria-expanded={showAllTracks}
                  >
                    {showAllTracks ? (
                      <>
                        <ChevronUp size={15} />
                        <span>Show Less</span>
                      </>
                    ) : (
                      <>
                        <ChevronDown size={15} />
                        <span>View All Tracks ({tracks.length})</span>
                      </>
                    )}
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
