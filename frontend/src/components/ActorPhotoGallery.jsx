import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ChevronLeft, ChevronRight, Maximize2 } from 'lucide-react';
import { fetchActorImages } from '../api/movieApi';
import { useTheme } from '../context/ThemeContext';
import ImageLightbox from './ImageLightbox';

const MAX_PHOTOS = 20;

export default function ActorPhotoGallery({ actorId, actorName = '' }) {
  const { isDark } = useTheme();
  const trackRef = useRef(null);

  const [photos, setPhotos] = useState([]);
  const [loaded, setLoaded] = useState(false);
  const [failedPaths, setFailedPaths] = useState(() => new Set());
  const [lightboxIndex, setLightboxIndex] = useState(null);
  const [canScrollLeft, setCanScrollLeft] = useState(false);
  const [canScrollRight, setCanScrollRight] = useState(false);

  useEffect(() => {
    if (!actorId || !/^\d+$/.test(String(actorId))) {
      return undefined;
    }
    let cancelled = false;

    fetchActorImages(actorId)
      .then((res) => {
        if (!cancelled) {
          setPhotos((res.photos || []).slice(0, MAX_PHOTOS));
          setFailedPaths(new Set());
        }
      })
      .catch((err) => {
        console.error('Error loading actor photos:', err);
        if (!cancelled) {
          setPhotos([]);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoaded(true);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [actorId]);

  const validPhotos = useMemo(
    () => photos.filter((img) => img?.file_path && !failedPaths.has(img.file_path)),
    [photos, failedPaths]
  );

  const updateScrollButtons = useCallback(() => {
    const el = trackRef.current;
    if (!el) {
      setCanScrollLeft(false);
      setCanScrollRight(false);
      return;
    }
    const maxScrollLeft = el.scrollWidth - el.clientWidth;
    setCanScrollLeft(el.scrollLeft > 4);
    setCanScrollRight(maxScrollLeft > 4 && el.scrollLeft < maxScrollLeft - 4);
  }, []);

  useEffect(() => {
    if (!validPhotos.length) return undefined;
    const raf = requestAnimationFrame(updateScrollButtons);
    window.addEventListener('resize', updateScrollButtons);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener('resize', updateScrollButtons);
    };
  }, [validPhotos, updateScrollButtons]);

  const handleScroll = (direction) => {
    const el = trackRef.current;
    if (!el) return;
    const distance = Math.max(el.clientWidth * 0.78, 240);
    el.scrollBy({
      left: direction === 'left' ? -distance : distance,
      behavior: 'smooth',
    });
  };

  const handleImageError = (filePath) => {
    setFailedPaths((prev) => {
      if (prev.has(filePath)) return prev;
      const next = new Set(prev);
      next.add(filePath);
      return next;
    });
  };

  // Hide the whole section if no photos exist or request failed
  if (!loaded || validPhotos.length === 0) {
    return null;
  }

  const headingColor = isDark ? '#ffffff' : '#333333';
  const subtitleColor = isDark ? '#aaaaaa' : '#777777';

  return (
    <section
      className="section-container gallery-section actor-photo-gallery"
      aria-label={`${actorName} photo gallery`}
    >
      <div className="gallery-header">
        <div className="section-header-left" style={{ textAlign: 'left' }}>
          <h3 className="gallery-heading" style={{ color: headingColor }}>
            <span className="gallery-heading-accent">|</span>
            Photo Gallery
          </h3>
          <p className="gallery-subtitle" style={{ color: subtitleColor }}>
            {validPhotos.length} {validPhotos.length === 1 ? 'portrait photo' : 'portrait photos'}
          </p>
        </div>
      </div>

      {/* Horizontally Scrollable Portrait Carousel (reuses gallery styles) */}
      <div className="gallery-carousel-wrapper">
        <button
          type="button"
          className={`gallery-arrow-btn gallery-arrow-left ${canScrollLeft ? 'is-visible' : ''}`}
          onClick={() => handleScroll('left')}
          aria-label="Scroll photo gallery left"
          disabled={!canScrollLeft}
        >
          <ChevronLeft size={24} />
        </button>

        <div
          ref={trackRef}
          className="gallery-track"
          onScroll={updateScrollButtons}
        >
          {validPhotos.map((img, idx) => (
            <button
              key={img.file_path}
              type="button"
              className="gallery-card gallery-card-poster"
              onClick={() => setLightboxIndex(idx)}
              aria-label={`View ${actorName} photo ${idx + 1} in full screen`}
            >
              <img
                src={img.thumbnail}
                alt={`${actorName} photo ${idx + 1}`}
                loading="lazy"
                decoding="async"
                className="gallery-card-img"
                onError={() => handleImageError(img.file_path)}
              />
              <div className="gallery-card-overlay">
                <span className="gallery-expand-badge">
                  <Maximize2 size={16} />
                </span>
                <div className="gallery-card-meta">
                  <span className="gallery-card-type">Photo</span>
                  {img.width > 0 && img.height > 0 && (
                    <span className="gallery-card-res">
                      {img.width}×{img.height}
                    </span>
                  )}
                </div>
              </div>
            </button>
          ))}
        </div>

        <button
          type="button"
          className={`gallery-arrow-btn gallery-arrow-right ${canScrollRight ? 'is-visible' : ''}`}
          onClick={() => handleScroll('right')}
          aria-label="Scroll photo gallery right"
          disabled={!canScrollRight}
        >
          <ChevronRight size={24} />
        </button>
      </div>

      {/* Full-Screen Lightbox Viewer (closes with Esc, close button, or outside click) */}
      {lightboxIndex !== null && (
        <ImageLightbox
          images={validPhotos}
          currentIndex={lightboxIndex}
          movieTitle={actorName}
          onClose={() => setLightboxIndex(null)}
          onChangeIndex={setLightboxIndex}
        />
      )}
    </section>
  );
}
