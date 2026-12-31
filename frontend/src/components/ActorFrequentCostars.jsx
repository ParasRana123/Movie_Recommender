import React, { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { fetchActorFrequentCostars } from '../api/movieApi';
import { useTheme } from '../context/ThemeContext';
import { getInitials, isUsableImageUrl } from '../utils/actorHelpers';

const SKELETON_COUNT = 6;

export default function ActorFrequentCostars({ actorId, actorName = '' }) {
  const { isDark } = useTheme();
  const navigate = useNavigate();
  const sectionRef = useRef(null);

  const [inView, setInView] = useState(false);
  const [status, setStatus] = useState('idle'); // idle | loading | done | error
  const [costarsData, setCostarsData] = useState({
    costars: [],
    analyzed_movies: 0,
    is_capped: false
  });
  const [brokenImages, setBrokenImages] = useState(() => new Set());

  // Lazy-trigger fetch only when the user scrolls near this section
  useEffect(() => {
    if (!actorId || !/^\d+$/.test(String(actorId)) || inView) return undefined;
    const node = sectionRef.current;
    if (!node || typeof IntersectionObserver === 'undefined') {
      const raf = requestAnimationFrame(() => setInView(true));
      return () => cancelAnimationFrame(raf);
    }

    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setInView(true);
          observer.disconnect();
        }
      },
      { rootMargin: '260px 0px' }
    );
    observer.observe(node);

    return () => observer.disconnect();
  }, [actorId, inView]);

  // Fetch frequent co-stars once visible
  useEffect(() => {
    if (!inView || !actorId || !/^\d+$/.test(String(actorId))) return undefined;
    let cancelled = false;
    const raf = requestAnimationFrame(() => {
      if (!cancelled) setStatus('loading');
    });

    fetchActorFrequentCostars(actorId)
      .then((res) => {
        if (cancelled) return;
        setCostarsData({
          costars: (res.costars || []).slice(0, 10),
          analyzed_movies: res.analyzed_movies || 0,
          is_capped: Boolean(res.is_capped)
        });
        setBrokenImages(new Set());
        setStatus('done');
      })
      .catch((err) => {
        console.error('Error loading frequent co-stars:', err);
        if (!cancelled) {
          setStatus('error');
        }
      });

    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
    };
  }, [inView, actorId]);

  const handleImageError = (id) => {
    setBrokenImages((prev) => {
      if (prev.has(id)) return prev;
      const next = new Set(prev);
      next.add(id);
      return next;
    });
  };

  const handleOpenActor = (personId) => {
    navigate(`/actor/${personId}`);
    window.scrollTo({ top: 0, behavior: 'auto' });
  };

  // Hide the entire section if request failed or nobody qualifies (2+ shared movies)
  if (status === 'error' || (status === 'done' && costarsData.costars.length === 0)) {
    return null;
  }

  const headingColor = isDark ? '#ffffff' : '#333333';
  const subtitleColor = isDark ? '#aaaaaa' : '#777777';
  const subtitleText = costarsData.is_capped
    ? 'Based on 30 popular movies'
    : costarsData.analyzed_movies > 0
      ? `Based on ${costarsData.analyzed_movies} released ${costarsData.analyzed_movies === 1 ? 'movie' : 'movies'}`
      : 'Frequent collaborators on screen';

  return (
    <section
      ref={sectionRef}
      className="section-container costars-section"
      aria-label={`${actorName} frequent co-stars`}
    >
      <div className="section-header-left costars-header">
        <h3 className="costars-heading" style={{ color: headingColor }}>
          <span className="costars-heading-accent" aria-hidden="true">|</span>
          Frequent Co-stars
        </h3>
        <p className="costars-subtitle" style={{ color: subtitleColor }}>
          {subtitleText}
        </p>
      </div>

      {/* Skeleton while lazy-loading */}
      {(status === 'idle' || status === 'loading') && (
        <div
          className="movie-content cast-content-scroll costars-skeleton-row"
          aria-busy="true"
          aria-label="Loading frequent co-stars"
        >
          {Array.from({ length: SKELETON_COUNT }).map((_, idx) => (
            <div key={idx} className="cast-card-item costars-skeleton-item">
              <div className="costars-skeleton-circle" />
              <div className="costars-skeleton-line is-name" />
              <div className="costars-skeleton-line is-sub" />
            </div>
          ))}
        </div>
      )}

      {/* Reusing Top Cast circular photo card styling */}
      {status === 'done' && costarsData.costars.length > 0 && (
        <div className="movie-content cast-content-scroll costars-grid">
          {costarsData.costars.map((person) => {
            const hasPhoto = isUsableImageUrl(person.profile) && !brokenImages.has(person.id);
            const sharedLabel = `${person.count} ${person.count === 1 ? 'movie' : 'movies'} together`;

            return (
              <div
                key={person.id}
                role="button"
                tabIndex={0}
                className="cast-card-item costar-card-item"
                title={`View ${person.name} (${sharedLabel})`}
                onClick={() => handleOpenActor(person.id)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    handleOpenActor(person.id);
                  }
                }}
              >
                <div className="imghvr cast-imghvr costar-avatar-wrap">
                  {hasPhoto ? (
                    <img
                      className="card-img-top cast-img"
                      alt={`${person.name} - profile`}
                      src={person.profile}
                      loading="lazy"
                      decoding="async"
                      onError={() => handleImageError(person.id)}
                    />
                  ) : (
                    <div className="costar-avatar-fallback" aria-hidden="true">
                      <span>{getInitials(person.name)}</span>
                    </div>
                  )}

                  <figcaption className="img cast-fig-overlay">
                    <span className="card-btn btn btn-danger costar-hover-btn">
                      Know More
                    </span>
                  </figcaption>
                </div>

                <div className="card-body costar-card-body">
                  <h5 className="card-title costar-name">{person.name}</h5>
                  <h6 className="costar-shared-count">{sharedLabel}</h6>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
