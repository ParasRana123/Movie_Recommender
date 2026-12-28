import React, { useEffect, useMemo, useRef, useState, useCallback } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Maximize2,
  Images,
  AlertCircle,
  RefreshCw,
} from 'lucide-react';
import { fetchMovieImages } from '../api/movieApi';
import { useTheme } from '../context/ThemeContext';
import ImageLightbox from './ImageLightbox';

const CATEGORIES = [
  { id: 'all', label: 'All' },
  { id: 'backdrops', label: 'Backdrops' },
  { id: 'posters', label: 'Posters' },
];

const SKELETON_ITEMS = [
  'backdrop',
  'backdrop',
  'backdrop',
  'poster',
  'poster',
];

export default function MovieImageGallery({ movieId, movieTitle = '' }) {
  const { isDark } = useTheme();
  const trackRef = useRef(null);

  const [imagesData, setImagesData] = useState({
    backdrops: [],
    posters: [],
    logos: [],
  });
  const [activeCategory, setActiveCategory] = useState('all');
  const [loading, setLoading] = useState(Boolean(movieId));
  const [error, setError] = useState('');
  const [failedPaths, setFailedPaths] = useState(() => new Set());
  const [lightboxIndex, setLightboxIndex] = useState(null);
  const [canScrollLeft, setCanScrollLeft] = useState(false);
  const [canScrollRight, setCanScrollRight] = useState(false);

  const loadImages = useCallback(
    async (forceRefresh = false) => {
      if (!movieId) {
        setLoading(false);
        setImagesData({ backdrops: [], posters: [], logos: [] });
        return;
      }

      setLoading(true);
      setError('');
      try {
        const data = await fetchMovieImages(movieId, { forceRefresh });
        setImagesData(data);
        setFailedPaths(new Set());
      } catch (err) {
        console.error('Error loading movie gallery images:', err);
        setError(err.message || 'Unable to load movie gallery images.');
        setImagesData({ backdrops: [], posters: [], logos: [] });
      } finally {
        setLoading(false);
      }
    },
    [movieId]
  );

  // Reset state and fetch whenever movieId changes
  useEffect(() => {
    let cancelled = false;
    setActiveCategory('all');
    setLightboxIndex(null);

    if (!movieId) {
      setLoading(false);
      setError('');
      setImagesData({ backdrops: [], posters: [], logos: [] });
      return undefined;
    }

    setLoading(true);
    setError('');

    fetchMovieImages(movieId)
      .then((data) => {
        if (!cancelled) {
          setImagesData(data);
          setFailedPaths(new Set());
        }
      })
      .catch((err) => {
        if (!cancelled) {
          console.error('Error loading movie gallery images:', err);
          setError(err.message || 'Unable to load movie gallery images.');
          setImagesData({ backdrops: [], posters: [], logos: [] });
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
  }, [movieId]);

  const filterFailed = useCallback(
    (list) => list.filter((img) => img?.file_path && !failedPaths.has(img.file_path)),
    [failedPaths]
  );

  const validBackdrops = useMemo(
    () => filterFailed(imagesData.backdrops || []),
    [imagesData.backdrops, filterFailed]
  );
  const validPosters = useMemo(
    () => filterFailed(imagesData.posters || []),
    [imagesData.posters, filterFailed]
  );
  const validLogos = useMemo(
    () => filterFailed(imagesData.logos || []),
    [imagesData.logos, filterFailed]
  );

  const allImages = useMemo(
    () => [...validBackdrops, ...validPosters, ...validLogos],
    [validBackdrops, validPosters, validLogos]
  );

  const categoryCounts = useMemo(
    () => ({
      all: allImages.length,
      backdrops: validBackdrops.length,
      posters: validPosters.length,
    }),
    [allImages.length, validBackdrops.length, validPosters.length]
  );

  const displayedImages = useMemo(() => {
    if (activeCategory === 'backdrops') return validBackdrops;
    if (activeCategory === 'posters') return validPosters;
    return allImages;
  }, [activeCategory, allImages, validBackdrops, validPosters]);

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

  // Recompute arrow visibility whenever images, category, or viewport changes
  useEffect(() => {
    const timer = requestAnimationFrame(updateScrollButtons);
    window.addEventListener('resize', updateScrollButtons);
    return () => {
      cancelAnimationFrame(timer);
      window.removeEventListener('resize', updateScrollButtons);
    };
  }, [displayedImages, loading, updateScrollButtons]);

  const handleCategoryChange = (categoryId) => {
    setActiveCategory(categoryId);
    setLightboxIndex(null);
    if (trackRef.current) {
      trackRef.current.scrollTo({ left: 0, behavior: 'smooth' });
    }
  };

  const handleScroll = (direction) => {
    const el = trackRef.current;
    if (!el) return;
    const distance = Math.max(el.clientWidth * 0.78, 260);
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

  const headingColor = isDark ? '#ffffff' : '#333333';
  const subtitleColor = isDark ? '#aaaaaa' : '#777777';

  return (
    <section
      className="section-container gallery-section"
      aria-label={`${movieTitle} image gallery`}
    >
      {/* Header Row */}
      <div className="gallery-header">
        <div className="section-header-left" style={{ textAlign: 'left' }}>
          <h3 className="gallery-heading" style={{ color: headingColor }}>
            <span className="gallery-heading-accent">|</span>
            Backdrops &amp; Image Gallery
          </h3>
          {!loading && !error && allImages.length > 0 && (
            <p className="gallery-subtitle" style={{ color: subtitleColor }}>
              Explore {allImages.length} high-resolution stills, posters &amp; artwork
            </p>
          )}
        </div>

        {/* Category Filter Tabs */}
        {!loading && !error && allImages.length > 0 && (
          <div
            className="gallery-tabs"
            role="tablist"
            aria-label="Image categories"
          >
            {CATEGORIES.map((cat) => {
              const isActive = activeCategory === cat.id;
              const count = categoryCounts[cat.id];
              return (
                <button
                  key={cat.id}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  className={`gallery-tab-btn ${isActive ? 'is-active' : ''}`}
                  onClick={() => handleCategoryChange(cat.id)}
                >
                  <span>{cat.label}</span>
                  <span className="gallery-tab-count">{count}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Loading Skeleton State */}
      {loading && (
        <div
          className="gallery-track gallery-skeleton-track"
          aria-busy="true"
          aria-label="Loading movie images"
        >
          {SKELETON_ITEMS.map((kind, idx) => (
            <div
              key={idx}
              className={`gallery-skeleton-card gallery-card-${kind}`}
            />
          ))}
        </div>
      )}

      {/* Error State */}
      {!loading && error && (
        <div className="gallery-state-card gallery-error-card" role="alert">
          <AlertCircle size={28} className="gallery-state-icon" />
          <p className="gallery-state-title">Couldn&apos;t load gallery images</p>
          <p className="gallery-state-desc">{error}</p>
          <button
            type="button"
            className="gallery-retry-btn"
            onClick={() => loadImages(true)}
          >
            <RefreshCw size={15} />
            <span>Retry</span>
          </button>
        </div>
      )}

      {/* Empty State */}
      {!loading && !error && displayedImages.length === 0 && (
        <div className="gallery-state-card">
          <Images size={28} className="gallery-state-icon muted" />
          <p className="gallery-state-title">
            {allImages.length === 0
              ? 'No gallery images available'
              : `No ${activeCategory} available`}
          </p>
          <p className="gallery-state-desc">
            {allImages.length === 0
              ? 'TMDB has no additional stills or posters for this movie yet.'
              : 'Try switching to another category to view available artwork.'}
          </p>
        </div>
      )}

      {/* Horizontally Scrollable Image Carousel */}
      {!loading && !error && displayedImages.length > 0 && (
        <div className="gallery-carousel-wrapper">
          <button
            type="button"
            className={`gallery-arrow-btn gallery-arrow-left ${canScrollLeft ? 'is-visible' : ''}`}
            onClick={() => handleScroll('left')}
            aria-label="Scroll gallery left"
            disabled={!canScrollLeft}
          >
            <ChevronLeft size={24} />
          </button>

          <div
            ref={trackRef}
            className="gallery-track"
            onScroll={updateScrollButtons}
          >
            {displayedImages.map((img, idx) => {
              const cardClass =
                img.type === 'poster'
                  ? 'gallery-card-poster'
                  : img.type === 'logo'
                  ? 'gallery-card-logo'
                  : 'gallery-card-backdrop';

              const label =
                img.type === 'poster'
                  ? 'Poster'
                  : img.type === 'logo'
                  ? 'Logo'
                  : 'Backdrop';

              return (
                <button
                  key={`${img.type}-${img.file_path}`}
                  type="button"
                  className={`gallery-card ${cardClass}`}
                  onClick={() => setLightboxIndex(idx)}
                  aria-label={`View ${movieTitle} ${label} ${idx + 1} in full screen`}
                >
                  <img
                    src={img.thumbnail}
                    alt={`${movieTitle} ${label} ${idx + 1}`}
                    loading="lazy"
                    decoding="async"
                    className={`gallery-card-img ${
                      img.type === 'logo' ? 'is-logo' : ''
                    }`}
                    onError={() => handleImageError(img.file_path)}
                  />

                  <div className="gallery-card-overlay">
                    <span className="gallery-expand-badge">
                      <Maximize2 size={16} />
                    </span>
                    <div className="gallery-card-meta">
                      <span className="gallery-card-type">{label}</span>
                      {img.width > 0 && img.height > 0 && (
                        <span className="gallery-card-res">
                          {img.width}×{img.height}
                        </span>
                      )}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>

          <button
            type="button"
            className={`gallery-arrow-btn gallery-arrow-right ${canScrollRight ? 'is-visible' : ''}`}
            onClick={() => handleScroll('right')}
            aria-label="Scroll gallery right"
            disabled={!canScrollRight}
          >
            <ChevronRight size={24} />
          </button>
        </div>
      )}

      {/* Full-Screen Lightbox Viewer */}
      {lightboxIndex !== null && displayedImages.length > 0 && (
        <ImageLightbox
          images={displayedImages}
          currentIndex={lightboxIndex}
          movieTitle={movieTitle}
          onClose={() => setLightboxIndex(null)}
          onChangeIndex={setLightboxIndex}
        />
      )}
    </section>
  );
}
