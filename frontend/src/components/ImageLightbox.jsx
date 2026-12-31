import React, { useEffect, useState, useCallback, useRef } from 'react';
import { ChevronLeft, ChevronRight, X, ExternalLink } from 'lucide-react';

const TYPE_LABELS = {
  backdrop: 'Backdrop',
  poster: 'Poster',
  logo: 'Logo',
  photo: 'Photo',
};

const SWIPE_THRESHOLD_PX = 50;

export default function ImageLightbox({
  images = [],
  currentIndex = 0,
  movieTitle = '',
  onClose,
  onChangeIndex,
}) {
  const [loadedSrc, setLoadedSrc] = useState('');
  const [errorSrc, setErrorSrc] = useState('');
  const touchStartXRef = useRef(null);
  const closeBtnRef = useRef(null);
  const previousFocusRef = useRef(null);

  const total = images.length;
  const safeIndex = total > 0 ? ((currentIndex % total) + total) % total : 0;
  const currentImage = images[safeIndex];
  const currentSrc = currentImage?.full || '';
  const imageLoaded = Boolean(currentSrc && loadedSrc === currentSrc);
  const imageError = Boolean(currentSrc && errorSrc === currentSrc);

  const handlePrev = useCallback(() => {
    if (total <= 1) return;
    onChangeIndex((safeIndex - 1 + total) % total);
  }, [onChangeIndex, safeIndex, total]);

  const handleNext = useCallback(() => {
    if (total <= 1) return;
    onChangeIndex((safeIndex + 1) % total);
  }, [onChangeIndex, safeIndex, total]);

  // Save & restore focus around lightbox open/close
  useEffect(() => {
    previousFocusRef.current = document.activeElement;
    closeBtnRef.current?.focus();
    return () => {
      const prev = previousFocusRef.current;
      if (prev && typeof prev.focus === 'function') {
        prev.focus();
      }
    };
  }, []);

  // Preload adjacent high-resolution images for smooth navigation
  useEffect(() => {
    if (total <= 1) return;
    const neighbors = [
      images[(safeIndex + 1) % total],
      images[(safeIndex - 1 + total) % total],
    ];
    neighbors.forEach((img) => {
      if (img?.full) {
        const pre = new Image();
        pre.src = img.full;
      }
    });
  }, [images, safeIndex, total]);

  // Prevent background scrolling while viewer is open
  useEffect(() => {
    const prevOverflow = document.body.style.overflow;
    const prevHtmlOverflow = document.documentElement.style.overflow;
    const scrollbarWidth = window.innerWidth - document.documentElement.clientWidth;
    const prevPaddingRight = document.body.style.paddingRight;

    document.body.style.overflow = 'hidden';
    document.documentElement.style.overflow = 'hidden';
    if (scrollbarWidth > 0) {
      document.body.style.paddingRight = `${scrollbarWidth}px`;
    }

    return () => {
      document.body.style.overflow = prevOverflow;
      document.documentElement.style.overflow = prevHtmlOverflow;
      document.body.style.paddingRight = prevPaddingRight;
    };
  }, []);

  // Keyboard navigation: ArrowLeft, ArrowRight, Escape
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        handlePrev();
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        handleNext();
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [onClose, handlePrev, handleNext]);

  const handleTouchStart = (e) => {
    if (e.touches && e.touches.length === 1) {
      touchStartXRef.current = e.touches[0].clientX;
    }
  };

  const handleTouchEnd = (e) => {
    if (touchStartXRef.current === null || !e.changedTouches || !e.changedTouches.length) {
      return;
    }
    const deltaX = e.changedTouches[0].clientX - touchStartXRef.current;
    touchStartXRef.current = null;
    if (Math.abs(deltaX) >= SWIPE_THRESHOLD_PX) {
      if (deltaX > 0) {
        handlePrev();
      } else {
        handleNext();
      }
    }
  };

  if (!currentImage) return null;

  const typeLabel = TYPE_LABELS[currentImage.type] || 'Image';
  const hasDimensions = currentImage.width > 0 && currentImage.height > 0;

  return (
    <div
      className="lightbox-overlay"
      role="dialog"
      aria-modal="true"
      aria-label={`${movieTitle} ${typeLabel} viewer`}
      onClick={onClose}
      onTouchStart={handleTouchStart}
      onTouchEnd={handleTouchEnd}
    >
      {/* Top Bar */}
      <div className="lightbox-topbar" onClick={(e) => e.stopPropagation()}>
        <div className="lightbox-title-group">
          <span className="lightbox-type-badge">{typeLabel}</span>
          {movieTitle && <span className="lightbox-movie-title">{movieTitle}</span>}
        </div>
        <div className="lightbox-topbar-actions">
          {currentImage.full && (
            <a
              href={currentImage.full}
              target="_blank"
              rel="noopener noreferrer"
              className="lightbox-icon-btn"
              title="Open original resolution in new tab"
              aria-label="Open original image in new tab"
            >
              <ExternalLink size={18} />
            </a>
          )}
          <button
            ref={closeBtnRef}
            type="button"
            className="lightbox-icon-btn lightbox-close-btn"
            onClick={onClose}
            aria-label="Close image viewer"
            title="Close (Esc)"
          >
            <X size={22} />
          </button>
        </div>
      </div>

      {/* Previous Button */}
      {total > 1 && (
        <button
          type="button"
          className="lightbox-nav-btn lightbox-nav-prev"
          onClick={(e) => {
            e.stopPropagation();
            handlePrev();
          }}
          aria-label="Previous image"
          title="Previous (←)"
        >
          <ChevronLeft size={28} />
        </button>
      )}

      {/* Main High-Res Image Stage */}
      <div className="lightbox-stage">
        {!imageLoaded && !imageError && (
          <div className="lightbox-spinner" aria-label="Loading high-resolution image" />
        )}

        {imageError ? (
          <div
            className="lightbox-error-state"
            onClick={(e) => e.stopPropagation()}
          >
            <p>Unable to load the full-resolution image.</p>
          </div>
        ) : (
          <img
            key={currentImage.full}
            src={currentImage.full}
            alt={`${movieTitle} ${typeLabel} ${safeIndex + 1}`}
            className={`lightbox-image ${currentImage.type === 'logo' ? 'lightbox-image-logo' : ''} ${
              imageLoaded ? 'is-loaded' : ''
            }`}
            onClick={(e) => e.stopPropagation()}
            onLoad={() => setLoadedSrc(currentSrc)}
            onError={() => setErrorSrc(currentSrc)}
            draggable={false}
          />
        )}
      </div>

      {/* Next Button */}
      {total > 1 && (
        <button
          type="button"
          className="lightbox-nav-btn lightbox-nav-next"
          onClick={(e) => {
            e.stopPropagation();
            handleNext();
          }}
          aria-label="Next image"
          title="Next (→)"
        >
          <ChevronRight size={28} />
        </button>
      )}

      {/* Bottom Metadata Bar */}
      <div className="lightbox-bottombar" onClick={(e) => e.stopPropagation()}>
        <span className="lightbox-counter">
          {safeIndex + 1} / {total}
        </span>
        {hasDimensions && (
          <span className="lightbox-dimensions">
            {currentImage.width} × {currentImage.height} px
          </span>
        )}
        <span className="lightbox-hint">Use ← → keys or Esc to close</span>
      </div>
    </div>
  );
}
