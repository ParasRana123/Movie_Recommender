import React, { useEffect, useRef, useState, useCallback } from 'react';
import {
  Music,
  Play,
  Pause,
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

function SpotifyIcon({ size = 18 }) {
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

export default function MovieSoundtrack({ movieId, movieTitle = '', releaseDate = '' }) {
  const { isDark } = useTheme();
  const audioRef = useRef(null);
  const requestSeqRef = useRef(0);

  const [soundtrack, setSoundtrack] = useState(null);
  const [loading, setLoading] = useState(Boolean(movieId));
  const [error, setError] = useState('');
  const [artworkBroken, setArtworkBroken] = useState(false);
  const [showAllTracks, setShowAllTracks] = useState(false);
  const [playingTrackKey, setPlayingTrackKey] = useState(null);
  const [progressPct, setProgressPct] = useState(0);

  const stopAudio = useCallback(() => {
    const audio = audioRef.current;
    if (audio) {
      audio.pause();
      audio.currentTime = 0;
    }
    setPlayingTrackKey(null);
    setProgressPct(0);
  }, []);

  const loadSoundtrack = useCallback(
    async (forceRefresh = false) => {
      if (!movieId) {
        setLoading(false);
        return;
      }
      stopAudio();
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
    [movieId, movieTitle, releaseDate, stopAudio]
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

  // Clean up audio element when unmounting
  useEffect(() => {
    return () => {
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current = null;
      }
    };
  }, []);

  const handleTogglePreview = (track, key) => {
    if (!isSafeHttpUrl(track?.preview_url)) return;

    if (playingTrackKey === key) {
      stopAudio();
      return;
    }

    if (!audioRef.current) {
      audioRef.current = new Audio();
      audioRef.current.volume = 0.7;
    }

    const audio = audioRef.current;
    audio.pause();
    audio.src = track.preview_url;
    audio.currentTime = 0;

    audio.ontimeupdate = () => {
      if (audio.duration && Number.isFinite(audio.duration)) {
        setProgressPct((audio.currentTime / audio.duration) * 100);
      }
    };
    audio.onended = () => {
      setPlayingTrackKey(null);
      setProgressPct(0);
    };
    audio.onerror = () => {
      setPlayingTrackKey(null);
      setProgressPct(0);
    };

    setPlayingTrackKey(key);
    setProgressPct(0);
    audio.play().catch(() => {
      setPlayingTrackKey(null);
      setProgressPct(0);
    });
  };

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
  const remainingTracks = Math.max(0, tracks.length - INITIAL_VISIBLE_TRACKS);

  // Avoid rendering placeholder skeletons while loading
  if (loading) {
    return null;
  }

  return (
    <section
      id="soundtrack-section"
      className="section-container soundtrack-section"
      aria-label={`${movieTitle} soundtrack and music`}
    >
      {/* Header Row */}
      <div className="soundtrack-header">
        <div className="section-header-left" style={{ textAlign: 'left' }}>
          <h3 className="soundtrack-heading" style={{ color: headingColor }}>
            <span className="soundtrack-heading-accent">|</span>
            Soundtrack &amp; Music
          </h3>
          {!error && soundtrack && (
            <p className="soundtrack-subtitle" style={{ color: subtitleColor }}>
              Official movie score &amp; playable 30-second previews
            </p>
          )}
        </div>
      </div>

      {/* Error State */}
      {error && (
        <div className="gallery-state-card gallery-error-card" role="alert">
          <AlertCircle size={26} className="gallery-state-icon" />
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
        <div className="gallery-state-card">
          <Music size={26} className="gallery-state-icon muted" />
          <p className="gallery-state-title">No soundtrack available yet</p>
          <p className="gallery-state-desc">
            We couldn&apos;t find a verified official soundtrack release for {movieTitle || 'this movie'}.
          </p>
        </div>
      )}

      {/* Loaded Soundtrack Content */}
      {!loading && !error && soundtrack && (
        <div className="soundtrack-shell">
          {/* Subtle ambient glow tinted by the movie's own album artwork */}
          {showArtwork && (
            <img
              src={soundtrack.artwork}
              alt=""
              aria-hidden="true"
              className="soundtrack-ambient-glow"
            />
          )}

          {/* Left: Album Overview Panel */}
          <div className="soundtrack-album-panel">
            <div className="soundtrack-art-stage">
              {showArtwork && (
                <img
                  src={soundtrack.artwork}
                  alt=""
                  aria-hidden="true"
                  className="soundtrack-art-shadow"
                />
              )}
              <div className="soundtrack-art-wrap">
                {showArtwork ? (
                  <img
                    src={soundtrack.artwork}
                    alt={`${soundtrack.title} album cover`}
                    className="soundtrack-art-img"
                    loading="lazy"
                    decoding="async"
                    onError={() => setArtworkBroken(true)}
                  />
                ) : (
                  <div className="soundtrack-art-fallback" aria-hidden="true">
                    <Disc3 size={48} />
                  </div>
                )}
              </div>
            </div>

            <div className="soundtrack-album-info">
              <span className="soundtrack-eyebrow">Original Soundtrack</span>
              <h4 className="soundtrack-album-title">{soundtrack.title}</h4>
              <p className="soundtrack-album-artist">{soundtrack.artist}</p>

              <div className="soundtrack-meta-chips">
                {soundtrack.release_year ? (
                  <span className="soundtrack-chip">{soundtrack.release_year}</span>
                ) : null}
                {soundtrack.track_count > 0 ? (
                  <span className="soundtrack-chip">
                    {soundtrack.track_count} tracks
                  </span>
                ) : null}
              </div>

              <div className="soundtrack-actions">
                {hasValidSpotify && (
                  <a
                    href={soundtrack.spotify_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="soundtrack-spotify-btn"
                  >
                    <SpotifyIcon size={17} />
                    <span>
                      {soundtrack.spotify_is_direct ? 'Open on Spotify' : 'Find on Spotify'}
                    </span>
                    <ExternalLink size={13} aria-hidden="true" />
                  </a>
                )}

                {hasValidApple && (
                  <a
                    href={soundtrack.apple_music_url}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="soundtrack-secondary-btn"
                  >
                    <Music size={14} aria-hidden="true" />
                    <span>Apple Music</span>
                    <ExternalLink size={12} aria-hidden="true" />
                  </a>
                )}
              </div>
            </div>
          </div>

          {/* Right: Cinema-Styled Tracklist */}
          {tracks.length > 0 && (
            <div className="soundtrack-tracklist-panel">
              <div className="soundtrack-tracklist-head" aria-hidden="true">
                <span className="st-col-num">#</span>
                <span className="st-col-title">Title</span>
                <span className="st-col-dur">Time</span>
              </div>

              <div
                className={`soundtrack-tracklist ${showAllTracks ? 'is-expanded' : ''}`}
                role="list"
              >
                {visibleTracks.map((track, idx) => {
                  const trackKey = `${track.track_number}-${track.title}-${idx}`;
                  const isPlaying = playingTrackKey === trackKey;
                  const canPreview = isSafeHttpUrl(track.preview_url);

                  return (
                    <div
                      key={trackKey}
                      role="listitem"
                      className={`soundtrack-track-row ${isPlaying ? 'is-playing' : ''}`}
                    >
                      <button
                        type="button"
                        className="soundtrack-track-play"
                        onClick={() => canPreview && handleTogglePreview(track, trackKey)}
                        disabled={!canPreview}
                        aria-label={
                          canPreview
                            ? isPlaying
                              ? `Pause preview of ${track.title}`
                              : `Play preview of ${track.title}`
                            : `Track ${track.track_number}`
                        }
                        title={
                          canPreview
                            ? isPlaying
                              ? 'Pause preview'
                              : 'Play 30s preview'
                            : 'Preview unavailable'
                        }
                      >
                        <span className="st-track-num">{track.track_number}</span>
                        {canPreview && (
                          <span className="st-track-icon">
                            {isPlaying ? (
                              <Pause size={13} fill="currentColor" />
                            ) : (
                              <Play size={13} fill="currentColor" />
                            )}
                          </span>
                        )}
                      </button>

                      <div className="soundtrack-track-meta">
                        <span className="soundtrack-track-title">
                          {isPlaying && (
                            <span className="soundtrack-eq" aria-hidden="true">
                              <i />
                              <i />
                              <i />
                            </span>
                          )}
                          <span>{track.title}</span>
                        </span>
                        <span className="soundtrack-track-artist">{track.artist}</span>
                      </div>

                      <div className="soundtrack-track-right">
                        {track.duration && (
                          <span className="soundtrack-track-dur">{track.duration}</span>
                        )}
                      </div>

                      {isPlaying && (
                        <div className="soundtrack-track-progress" aria-hidden="true">
                          <div
                            className="soundtrack-track-progress-bar"
                            style={{ width: `${Math.min(100, progressPct)}%` }}
                          />
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>

              {hasMoreTracks && (
                <div className="soundtrack-footer">
                  <button
                    type="button"
                    className="soundtrack-expand-btn"
                    onClick={() => setShowAllTracks((prev) => !prev)}
                  >
                    {showAllTracks ? (
                      <>
                        <ChevronUp size={15} />
                        <span>Show Less</span>
                      </>
                    ) : (
                      <>
                        <ChevronDown size={15} />
                        <span>Show More ({remainingTracks})</span>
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
