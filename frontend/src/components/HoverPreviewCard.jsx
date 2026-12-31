import React, { useCallback, useEffect, useId, useRef, useState } from 'react';
import { Star, Volume2, VolumeX } from 'lucide-react';
import { fetchMovieHoverPreview } from '../api/movieApi';
import { loadYouTubeIframeApi } from '../utils/youtubePlayerApi';

const HOVER_DELAY_MS = 700;
const AUTOPLAY_FALLBACK_CHECK_MS = 600;
const MUTE_STORAGE_KEY = 'hover_preview_muted';
const START_SECONDS = 5;
const END_SECONDS = 25;

// Global singleton coordinator: only one inline preview can expand/play at a time
let activeCardId = null;
const activeListeners = new Set();

function broadcastActiveCard(nextId) {
  activeCardId = nextId;
  activeListeners.forEach((fn) => fn(nextId));
}

// Persisted mute preference shared across all cards (default: try playing with sound)
function readInitialMutePreference() {
  if (typeof window === 'undefined') return false;
  try {
    const saved = window.localStorage.getItem(MUTE_STORAGE_KEY);
    if (saved === 'true') return true;
    if (saved === 'false') return false;
  } catch {
    // Ignore storage access errors
  }
  return false;
}

let sharedMutePref = readInitialMutePreference();
const muteListeners = new Set();

function setSharedMutePreference(nextMuted) {
  sharedMutePref = Boolean(nextMuted);
  try {
    window.localStorage.setItem(MUTE_STORAGE_KEY, String(sharedMutePref));
  } catch {
    // Ignore storage write errors
  }
  muteListeners.forEach((fn) => fn(sharedMutePref));
}

function canHover() {
  if (typeof window === 'undefined' || !window.matchMedia) return false;
  return window.matchMedia('(hover: hover) and (pointer: fine)').matches;
}

function prefersReducedMotion() {
  if (typeof window === 'undefined' || !window.matchMedia) return false;
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

function computeExpansionLayout(slotEl) {
  if (!slotEl) {
    return { anchor: 'center', width: 360, height: 203 };
  }
  const rect = slotEl.getBoundingClientRect();
  const vw = window.innerWidth;
  const maxWidth = Math.max(240, vw - 24);
  const targetWidth = Math.min(Math.max(Math.round(rect.width * 1.65), 340), 440, maxWidth);
  const targetHeight = Math.round((targetWidth * 9) / 16);

  // Measure horizontal overflow relative to viewport & nearest grid parent
  const parentRect = slotEl.parentElement?.getBoundingClientRect();
  const leftBound = parentRect ? Math.max(12, parentRect.left) : 12;
  const rightBound = parentRect ? Math.min(vw - 12, parentRect.right) : vw - 12;

  const extraEachSide = (targetWidth - rect.width) / 2;
  const overflowsLeft = rect.left - extraEachSide < leftBound;
  const overflowsRight = rect.right + extraEachSide > rightBound;

  let anchor = 'center';
  if (overflowsLeft && !overflowsRight) {
    anchor = 'left';
  } else if (overflowsRight && !overflowsLeft) {
    anchor = 'right';
  }

  return { anchor, width: targetWidth, height: targetHeight };
}

/**
 * Reusable inline Netflix-style expanding card wrapper.
 * - Keeps an exact-size slot in the grid so neighbours never shift
 * - Expands smoothly from its own position into a wider 16:9 card after ~700ms hover
 * - Edge cards expand inward so nothing clips
 * - Uses YouTube IFrame Player API: tries sound first, falls back to muted if blocked,
 *   remembers explicit mute choice across cards, stops audio/video immediately on leave
 * - Keeps poster/backdrop visible until video actually starts playing, then crossfades
 * - Only one card expands/plays at a time; disabled on touch devices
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
  const slotRef = useRef(null);
  const playerMountRef = useRef(null);
  const playerInstanceRef = useRef(null);
  const hoverTimerRef = useRef(null);
  const autoplayCheckTimerRef = useRef(null);
  const isExpandedRef = useRef(false);
  const reactId = useId();
  const cardId = previewKey || `${movieId || movieTitle}-${reactId}`;

  const [isExpanded, setIsExpanded] = useState(false);
  const [layout, setLayout] = useState({ anchor: 'center', width: 360, height: 203 });
  const [previewData, setPreviewData] = useState(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [playerError, setPlayerError] = useState(false);
  const [isMuted, setIsMuted] = useState(sharedMutePref);

  const destroyPlayer = useCallback(() => {
    if (autoplayCheckTimerRef.current) {
      clearTimeout(autoplayCheckTimerRef.current);
      autoplayCheckTimerRef.current = null;
    }
    const player = playerInstanceRef.current;
    playerInstanceRef.current = null;
    if (player) {
      try {
        player.stopVideo();
      } catch {
        // Player may already be stopped/disposed
      }
      try {
        player.destroy();
      } catch {
        // Player DOM may already be unmounted
      }
    }
    setIsPlaying(false);
  }, []);

  const collapse = useCallback(() => {
    if (hoverTimerRef.current) {
      clearTimeout(hoverTimerRef.current);
      hoverTimerRef.current = null;
    }
    isExpandedRef.current = false;
    destroyPlayer();
    setIsExpanded(false);
    setPlayerError(false);
    if (activeCardId === cardId) {
      broadcastActiveCard(null);
    }
  }, [cardId, destroyPlayer]);

  // Listen to shared mute preference across all cards
  useEffect(() => {
    const onMuteChange = (muted) => {
      setIsMuted(muted);
      const player = playerInstanceRef.current;
      if (player) {
        try {
          if (muted) player.mute();
          else player.unMute();
        } catch {
          // Ignore if player not ready
        }
      }
    };
    muteListeners.add(onMuteChange);
    return () => {
      muteListeners.delete(onMuteChange);
    };
  }, []);

  // Ensure only one card can expand/play at a time
  useEffect(() => {
    const onActiveChange = (nextId) => {
      if (nextId !== cardId && isExpandedRef.current) {
        if (hoverTimerRef.current) {
          clearTimeout(hoverTimerRef.current);
          hoverTimerRef.current = null;
        }
        isExpandedRef.current = false;
        destroyPlayer();
        setIsExpanded(false);
        setPlayerError(false);
      }
    };
    activeListeners.add(onActiveChange);
    return () => {
      activeListeners.delete(onActiveChange);
      if (hoverTimerRef.current) {
        clearTimeout(hoverTimerRef.current);
        hoverTimerRef.current = null;
      }
      destroyPlayer();
      if (activeCardId === cardId) {
        activeCardId = null;
      }
    };
  }, [cardId, destroyPlayer]);

  // Collapse on Escape or window resize
  useEffect(() => {
    if (!isExpanded) return undefined;
    const onKeyDown = (e) => {
      if (e.key === 'Escape') collapse();
    };
    const onResize = () => collapse();
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('resize', onResize);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('resize', onResize);
    };
  }, [isExpanded, collapse]);

  // Mount and manage YouTube IFrame Player API when expanded and video key is ready
  const videoKey = previewData?.video?.key || '';
  const reducedMotion = prefersReducedMotion();

  useEffect(() => {
    if (!isExpanded || !videoKey || reducedMotion || playerError) {
      return undefined;
    }

    let cancelled = false;
    const mountNode = playerMountRef.current;
    if (!mountNode) return undefined;

    loadYouTubeIframeApi()
      .then((YT) => {
        if (cancelled || !isExpandedRef.current || !playerMountRef.current) return;

        // Fresh inner div so YT.Player.destroy() never removes React's host node
        const target = document.createElement('div');
        playerMountRef.current.innerHTML = '';
        playerMountRef.current.appendChild(target);

        const initialMuted = sharedMutePref;

        const player = new YT.Player(target, {
          width: '100%',
          height: '100%',
          videoId: videoKey,
          host: 'https://www.youtube-nocookie.com',
          playerVars: {
            autoplay: 1,
            controls: 0,
            disablekb: 1,
            fs: 0,
            iv_load_policy: 3,
            modestbranding: 1,
            playsinline: 1,
            rel: 0,
            start: START_SECONDS,
            end: END_SECONDS,
            loop: 1,
            playlist: videoKey,
            mute: initialMuted ? 1 : 0
          },
          events: {
            onReady: (event) => {
              if (cancelled || !isExpandedRef.current) {
                try {
                  event.target.stopVideo();
                  event.target.destroy();
                } catch {
                  // Ignore cleanup error
                }
                return;
              }

              try {
                if (sharedMutePref) {
                  event.target.mute();
                  setIsMuted(true);
                } else {
                  event.target.unMute();
                  setIsMuted(false);
                }
                event.target.playVideo();
              } catch {
                // Ignore playback API call errors
              }

              // If browser blocked unmuted autoplay, retry muted and reflect muted state on speaker
              if (!sharedMutePref) {
                autoplayCheckTimerRef.current = setTimeout(() => {
                  if (cancelled || !isExpandedRef.current) return;
                  try {
                    const state = event.target.getPlayerState();
                    if (state !== YT.PlayerState.PLAYING && state !== YT.PlayerState.BUFFERING) {
                      event.target.mute();
                      setIsMuted(true);
                      event.target.playVideo();
                    }
                  } catch {
                    // Ignore state query error
                  }
                }, AUTOPLAY_FALLBACK_CHECK_MS);
              }
            },
            onStateChange: (event) => {
              if (cancelled || !isExpandedRef.current) return;
              if (event.data === YT.PlayerState.PLAYING) {
                if (autoplayCheckTimerRef.current) {
                  clearTimeout(autoplayCheckTimerRef.current);
                  autoplayCheckTimerRef.current = null;
                }
                setIsPlaying(true);
              } else if (event.data === YT.PlayerState.ENDED) {
                // Loop the ~20-second clip cleanly
                try {
                  event.target.seekTo(START_SECONDS, true);
                  event.target.playVideo();
                } catch {
                  // Ignore loop error
                }
              }
            },
            onError: () => {
              if (!cancelled) {
                setIsPlaying(false);
                setPlayerError(true);
              }
            }
          }
        });

        playerInstanceRef.current = player;
      })
      .catch(() => {
        if (!cancelled) {
          setPlayerError(true);
        }
      });

    return () => {
      cancelled = true;
      destroyPlayer();
    };
  }, [isExpanded, videoKey, reducedMotion, playerError, destroyPlayer]);

  const expand = useCallback(() => {
    if (!slotRef.current) return;
    const nextLayout = computeExpansionLayout(slotRef.current);
    setLayout(nextLayout);
    broadcastActiveCard(cardId);
    isExpandedRef.current = true;
    setPlayerError(false);
    setIsPlaying(false);
    setIsMuted(sharedMutePref);
    setIsExpanded(true);

    if (!previewData) {
      fetchMovieHoverPreview({ movieId, title: movieTitle })
        .then((data) => {
          setPreviewData(data);
        })
        .catch(() => {
          // Graceful fallback to existing poster / backdrop
        });
    }
  }, [cardId, movieId, movieTitle, previewData]);

  const handleMouseEnter = () => {
    if (!canHover() || isExpandedRef.current) return;
    hoverTimerRef.current = setTimeout(() => {
      expand();
    }, HOVER_DELAY_MS);
  };

  const handleMouseLeave = () => {
    collapse();
  };

  const handleToggleMute = (e) => {
    e.stopPropagation();
    const nextMuted = !isMuted;
    setSharedMutePreference(nextMuted);
    const player = playerInstanceRef.current;
    if (player) {
      try {
        if (nextMuted) {
          player.mute();
        } else {
          player.unMute();
          player.playVideo();
        }
      } catch {
        // Ignore player control error
      }
    }
  };

  const handleCardClick = () => {
    collapse();
    if (onOpenMovie) {
      onOpenMovie(movieTitle || previewData?.title || displayTitle);
    }
  };

  const resolvedTitle = previewData?.title || displayTitle || movieTitle;
  const resolvedRating =
    previewData?.vote_average !== undefined && previewData?.vote_average !== null
      ? Number(previewData.vote_average).toFixed(1)
      : rating;
  const resolvedBackdrop = previewData?.backdrop || previewData?.poster || poster;
  const hasVideo = Boolean(videoKey && !reducedMotion && !playerError);

  const expandedStyle = isExpanded
    ? {
        width: `${layout.width}px`,
        height: `${layout.height}px`
      }
    : undefined;

  return (
    <div
      ref={slotRef}
      className={`inline-preview-slot ${isExpanded ? 'is-active' : ''}`}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
    >
      {/* Resting card preserves exact grid dimensions so neighbours NEVER shift */}
      <div className={`inline-preview-base ${isExpanded ? 'is-hidden' : ''}`}>
        {children}
      </div>

      {/* Expanded inline 16:9 card grows from this card's own position */}
      {isExpanded && (
        <div
          role="button"
          tabIndex={0}
          className={`inline-preview-expanded anchor-${layout.anchor}`}
          style={expandedStyle}
          onClick={handleCardClick}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              handleCardClick();
            }
          }}
          aria-label={`Open ${resolvedTitle}`}
        >
          {/* Poster/backdrop remains visible until YouTube video actually starts playing */}
          {resolvedBackdrop && (
            <img
              src={resolvedBackdrop}
              alt={resolvedTitle}
              className={`inline-preview-still ${!hasVideo && !reducedMotion ? 'is-zooming' : ''}`}
            />
          )}

          {/* YouTube IFrame Player API container (cropped to fill 16:9 with zero black bars) */}
          {hasVideo && (
            <div
              ref={playerMountRef}
              className={`inline-preview-video-layer ${isPlaying ? 'is-playing' : ''}`}
              aria-hidden="true"
            />
          )}

          {/* Subtle bottom gradient for crisp title, rating & speaker contrast */}
          <div className="inline-preview-scrim" aria-hidden="true" />

          {/* Minimal Overlay: Title + Rating + Speaker ONLY */}
          <div className="inline-preview-footer">
            <div className="inline-preview-meta">
              <h5 className="inline-preview-title">{resolvedTitle}</h5>
              {resolvedRating && (
                <span className="inline-preview-rating">
                  <Star size={12} fill="#ffd700" color="#ffd700" aria-hidden="true" />
                  <span>{resolvedRating}</span>
                </span>
              )}
            </div>

            {hasVideo && (
              <button
                type="button"
                className="inline-preview-mute-btn"
                onClick={handleToggleMute}
                aria-label={isMuted ? 'Unmute preview' : 'Mute preview'}
                title={isMuted ? 'Unmute' : 'Mute'}
              >
                {isMuted ? (
                  <VolumeX size={16} strokeWidth={2.2} aria-hidden="true" />
                ) : (
                  <Volume2 size={16} strokeWidth={2.2} aria-hidden="true" />
                )}
              </button>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
