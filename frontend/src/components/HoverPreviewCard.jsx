import React, { useCallback, useEffect, useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Bookmark, Check, Play, Star } from 'lucide-react';
import { fetchMovieHoverPreview } from '../api/movieApi';
import { useWatchlist } from '../context/WatchlistContext';

const HOVER_DELAY_MS = 700;
const CLOSE_GRACE_MS = 90;
const POPOVER_WIDTH = 340;
const ESTIMATED_HEIGHT = 330;
const VIEWPORT_MARGIN = 12;
const NAVBAR_SAFE_TOP = 76;

// Lightweight global coordinator ensuring only ONE hover preview is open at any time
let activePreviewId = null;
const previewListeners = new Set();

function notifyActivePreview(nextId) {
  activePreviewId = nextId;
  previewListeners.forEach((listener) => listener(nextId));
}

function canUseHoverPreview() {
  if (typeof window === 'undefined' || !window.matchMedia) return false;
  return window.matchMedia('(hover: hover) and (pointer: fine)').matches;
}

function prefersReducedMotion() {
  if (typeof window === 'undefined' || !window.matchMedia) return false;
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function buildPreviewEmbedUrl(videoKey) {
  const params = new URLSearchParams({
    autoplay: '1',
    mute: '1',
    controls: '0',
    playsinline: '1',
    rel: '0',
    modestbranding: '1',
    start: '5',
    end: '25',
    loop: '1',
    playlist: videoKey
  });
  return `https://www.youtube-nocookie.com/embed/${encodeURIComponent(videoKey)}?${params.toString()}`;
}

function computePopoverCoords(anchorEl) {
  if (!anchorEl) return null;
  const rect = anchorEl.getBoundingClientRect();
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const width = Math.min(POPOVER_WIDTH, vw - VIEWPORT_MARGIN * 2);

  let left = rect.left + rect.width / 2 - width / 2;
  left = Math.max(VIEWPORT_MARGIN, Math.min(left, vw - width - VIEWPORT_MARGIN));

  let top = rect.top + rect.height / 2 - ESTIMATED_HEIGHT / 2;
  top = Math.max(NAVBAR_SAFE_TOP, Math.min(top, vh - ESTIMATED_HEIGHT - VIEWPORT_MARGIN));

  return { top, left, width };
}

/**
 * Reusable Netflix-style floating hover preview wrapper for movie cards.
 * - Activates after ~700ms hover or keyboard focus-visible
 * - Disabled on touch devices
 * - Only one preview active across the app at a time
 * - Lazy-fetches metadata + Clip/Teaser video (never full trailer) on hover
 * - Uses portal so the underlying grid never shifts or clips off screen
 */
export default function HoverPreviewCard({
  previewKey,
  movieId = null,
  movieTitle = '',
  displayTitle = '',
  poster = '',
  rating = '',
  onOpenMovie,
  children
}) {
  const wrapperRef = useRef(null);
  const openTimerRef = useRef(null);
  const closeTimerRef = useRef(null);
  const reactId = useId();
  const instanceId = previewKey || `${movieId || movieTitle}-${reactId}`;

  const [isOpen, setIsOpen] = useState(false);
  const [coords, setCoords] = useState(null);
  const [previewData, setPreviewData] = useState(null);
  const [iframeFailed, setIframeFailed] = useState(false);
  const [loading, setLoading] = useState(false);

  const { isInWatchlist, addToWatchlist, removeFromWatchlist } = useWatchlist();

  const clearTimers = useCallback(() => {
    if (openTimerRef.current) {
      clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (closeTimerRef.current) {
      clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  }, []);

  const closePreview = useCallback(() => {
    clearTimers();
    setIsOpen(false);
    setIframeFailed(false);
    if (activePreviewId === instanceId) {
      notifyActivePreview(null);
    }
  }, [clearTimers, instanceId]);

  // Close when another card becomes active
  useEffect(() => {
    const listener = (nextId) => {
      if (nextId !== instanceId) {
        clearTimers();
        setIsOpen(false);
        setIframeFailed(false);
      }
    };
    previewListeners.add(listener);
    return () => {
      previewListeners.delete(listener);
      clearTimers();
      if (activePreviewId === instanceId) {
        activePreviewId = null;
      }
    };
  }, [clearTimers, instanceId]);

  // Close preview cleanly on scroll, resize, or Escape while open
  useEffect(() => {
    if (!isOpen) return undefined;
    const handleViewportChange = () => closePreview();
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') closePreview();
    };
    window.addEventListener('scroll', handleViewportChange, { passive: true });
    window.addEventListener('resize', handleViewportChange);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      window.removeEventListener('scroll', handleViewportChange);
      window.removeEventListener('resize', handleViewportChange);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [isOpen, closePreview]);

  const openAndFetch = useCallback(() => {
    if (!wrapperRef.current) return;
    const nextCoords = computePopoverCoords(wrapperRef.current);
    if (!nextCoords) return;

    notifyActivePreview(instanceId);
    setCoords(nextCoords);
    setIsOpen(true);
    setIframeFailed(false);

    if (!previewData) {
      setLoading(true);
      fetchMovieHoverPreview({ movieId, title: movieTitle })
        .then((data) => {
          setPreviewData(data);
        })
        .catch(() => {
          // Graceful fallback to passed poster / title / rating
        })
        .finally(() => {
          setLoading(false);
        });
    }
  }, [instanceId, movieId, movieTitle, previewData]);

  const handleMouseEnter = () => {
    if (!canUseHoverPreview()) return;
    if (closeTimerRef.current) {
      clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    if (isOpen) return;
    openTimerRef.current = setTimeout(() => {
      openAndFetch();
    }, HOVER_DELAY_MS);
  };

  const handleMouseLeave = () => {
    if (openTimerRef.current) {
      clearTimeout(openTimerRef.current);
      openTimerRef.current = null;
    }
    if (!isOpen) return;
    closeTimerRef.current = setTimeout(() => {
      closePreview();
    }, CLOSE_GRACE_MS);
  };

  const handlePopoverEnter = () => {
    if (closeTimerRef.current) {
      clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
  };

  const handleFocus = (e) => {
    if (!canUseHoverPreview()) return;
    if (e.target && typeof e.target.matches === 'function' && !e.target.matches(':focus-visible')) {
      return;
    }
    clearTimers();
    openAndFetch();
  };

  const handleBlur = (e) => {
    const related = e.relatedTarget;
    if (related && wrapperRef.current?.contains(related)) return;
    if (related && related.closest?.('.hover-preview-portal')) return;
    closePreview();
  };

  const resolvedTitle = previewData?.title || displayTitle || movieTitle;
  const resolvedWatchlistTitle = movieTitle || resolvedTitle;
  const resolvedPoster = previewData?.poster || poster || '';
  const resolvedBackdrop = previewData?.backdrop || resolvedPoster;
  const resolvedRating =
    previewData?.vote_average !== undefined && previewData?.vote_average !== null
      ? Number(previewData.vote_average).toFixed(1)
      : rating;
  const resolvedGenres = Array.isArray(previewData?.genres) ? previewData.genres.slice(0, 3) : [];
  const reducedMotion = prefersReducedMotion();
  const canPlayVideo = Boolean(
    !reducedMotion && !iframeFailed && previewData?.video?.key
  );

  const inWatchlist = isInWatchlist(resolvedWatchlistTitle);

  const handleWatchlistClick = (e) => {
    e.stopPropagation();
    if (inWatchlist) {
      removeFromWatchlist(resolvedWatchlistTitle);
    } else {
      addToWatchlist({
        title: resolvedWatchlistTitle,
        poster: resolvedPoster,
        rating: resolvedRating || 'N/A',
        release_date: previewData?.release_date || '',
        runtime: previewData?.runtime || '',
        overview: previewData?.overview || '',
        genres: resolvedGenres.join(', ')
      });
    }
  };

  const handleOpen = () => {
    closePreview();
    if (onOpenMovie) {
      onOpenMovie(resolvedWatchlistTitle);
    }
  };

  return (
    <div
      ref={wrapperRef}
      className="hover-preview-trigger"
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      onFocus={handleFocus}
      onBlur={handleBlur}
    >
      {children}

      {isOpen && coords &&
        createPortal(
          <div
            className="hover-preview-portal"
            style={{
              top: `${coords.top}px`,
              left: `${coords.left}px`,
              width: `${coords.width}px`
            }}
            role="region"
            aria-label={`Preview of ${resolvedTitle}`}
            onMouseEnter={handlePopoverEnter}
            onMouseLeave={handleMouseLeave}
            onClick={handleOpen}
          >
            {/* 16:9 Media Stage */}
            <div className="hover-preview-media">
              {resolvedBackdrop && (
                <img
                  src={resolvedBackdrop}
                  alt={resolvedTitle}
                  className={`hover-preview-backdrop ${!reducedMotion ? 'is-zooming' : ''}`}
                />
              )}

              {canPlayVideo && (
                <iframe
                  key={previewData.video.key}
                  src={buildPreviewEmbedUrl(previewData.video.key)}
                  title={`${resolvedTitle} preview`}
                  className="hover-preview-iframe"
                  allow="autoplay; encrypted-media; picture-in-picture"
                  referrerPolicy="strict-origin-when-cross-origin"
                  onError={() => setIframeFailed(true)}
                />
              )}

              <div className="hover-preview-media-fade" aria-hidden="true" />

              {previewData?.video?.type && canPlayVideo && (
                <span className="hover-preview-type-pill">
                  <Play size={10} fill="currentColor" aria-hidden="true" />
                  <span>{previewData.video.type}</span>
                </span>
              )}
            </div>

            {/* Info Panel */}
            <div className="hover-preview-body">
              <div className="hover-preview-title-row">
                <h5 className="hover-preview-title">{resolvedTitle}</h5>
                {resolvedRating && (
                  <span className="hover-preview-rating">
                    <Star size={12} fill="#ffd700" color="#ffd700" aria-hidden="true" />
                    <span>{resolvedRating}</span>
                  </span>
                )}
              </div>

              {resolvedGenres.length > 0 && (
                <div className="hover-preview-genres">
                  {resolvedGenres.map((genre) => (
                    <span key={genre} className="hover-preview-genre-chip">
                      {genre}
                    </span>
                  ))}
                </div>
              )}

              {loading && !previewData && (
                <div className="hover-preview-loading-bar" aria-hidden="true" />
              )}

              <div className="hover-preview-actions">
                <button
                  type="button"
                  className={`hover-preview-watchlist-btn ${inWatchlist ? 'is-saved' : ''}`}
                  onClick={handleWatchlistClick}
                >
                  {inWatchlist ? (
                    <Check size={14} aria-hidden="true" />
                  ) : (
                    <Bookmark size={14} aria-hidden="true" />
                  )}
                  <span>{inWatchlist ? 'In Watchlist' : 'Add to Watchlist'}</span>
                </button>
              </div>
            </div>
          </div>,
          document.body
        )}
    </div>
  );
}
