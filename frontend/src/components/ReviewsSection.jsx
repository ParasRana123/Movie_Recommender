import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ChevronDown, ChevronUp, Minus, Star, ThumbsDown, ThumbsUp } from 'lucide-react';
import { renderSafeMarkdown } from '../utils/safeMarkdown';

const INITIAL_VISIBLE_REVIEWS = 4;
const AVATAR_TONE_COUNT = 6;

const SENTIMENT_META = [
  { key: 'positive', label: 'Positive' },
  { key: 'negative', label: 'Negative' },
  { key: 'neutral', label: 'Neutral' }
];

const getInitials = (name) => {
  const clean = String(name || '').trim();
  if (!clean) return 'A';
  const parts = clean.split(/\s+/).filter(Boolean);
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
};

const getToneIndex = (name) => {
  const str = String(name || 'Anonymous');
  let hash = 0;
  for (let i = 0; i < str.length; i += 1) {
    hash = (hash * 31 + str.charCodeAt(i)) % AVATAR_TONE_COUNT;
  }
  return Math.abs(hash);
};

const getAvatarUrl = (review) => {
  const raw =
    review?.avatar ||
    review?.author_avatar ||
    review?.author_details?.avatar_path ||
    '';
  if (!raw || typeof raw !== 'string') return '';
  const trimmed = raw.trim();
  if (!trimmed) return '';
  if (trimmed.startsWith('/https://') || trimmed.startsWith('/http://')) {
    return trimmed.slice(1);
  }
  if (trimmed.startsWith('http://') || trimmed.startsWith('https://')) {
    return trimmed;
  }
  if (trimmed.startsWith('/')) {
    return `https://image.tmdb.org/t/p/w185${trimmed}`;
  }
  return '';
};

const normalizeSentiment = (rawSentiment) => {
  const value = String(rawSentiment || '').trim().toLowerCase();
  if (value === 'good' || value === 'positive') {
    return { key: 'positive', label: 'Positive' };
  }
  if (value === 'bad' || value === 'negative') {
    return { key: 'negative', label: 'Negative' };
  }
  return { key: 'neutral', label: 'Neutral' };
};

const parseConfidencePercent = (rawConfidence) => {
  if (rawConfidence === null || rawConfidence === undefined || rawConfidence === '') {
    return null;
  }
  const num = Number.parseFloat(String(rawConfidence).replace('%', '').trim());
  if (!Number.isFinite(num)) return null;
  return Math.round(Math.max(0, Math.min(100, num)));
};

const getValidRating = (rawRating) => {
  if (rawRating === null || rawRating === undefined) return '';
  const text = String(rawRating).trim();
  if (!text) return '';
  const lower = text.toLowerCase();
  if (lower === 'n/a' || lower === 'none' || lower === 'null' || lower === 'unknown') {
    return '';
  }
  return text;
};

const SentimentIcon = ({ sentimentKey, size = 12 }) => {
  if (sentimentKey === 'positive') return <ThumbsUp size={size} strokeWidth={2.2} aria-hidden="true" />;
  if (sentimentKey === 'negative') return <ThumbsDown size={size} strokeWidth={2.2} aria-hidden="true" />;
  return <Minus size={size} strokeWidth={2.4} aria-hidden="true" />;
};

function ReviewerAvatar({ author, avatarUrl }) {
  const [imgError, setImgError] = useState(false);
  const toneIndex = getToneIndex(author);

  if (avatarUrl && !imgError) {
    return (
      <img
        src={avatarUrl}
        alt={`${author} avatar`}
        className="review-avatar review-avatar-img"
        loading="lazy"
        decoding="async"
        onError={() => setImgError(true)}
      />
    );
  }

  return (
    <div
      className={`review-avatar review-avatar-initials tone-${toneIndex}`}
      aria-hidden="true"
    >
      {getInitials(author)}
    </div>
  );
}

/**
 * Compute sentiment distribution strictly from actual review predictions.
 */
function computeSentimentStats(reviews) {
  const counts = { positive: 0, negative: 0, neutral: 0 };
  for (let i = 0; i < reviews.length; i += 1) {
    const { key } = normalizeSentiment(reviews[i]?.sentiment);
    counts[key] += 1;
  }

  const total = reviews.length;
  const toPercent = (count) => (total > 0 ? Math.round((count / total) * 100) : 0);

  return SENTIMENT_META.map((meta) => ({
    ...meta,
    count: counts[meta.key],
    percent: toPercent(counts[meta.key])
  }));
}

/**
 * Single summary card styled like DirectorCard with one stacked distribution bar.
 */
export function SentimentOverview({ reviews = [] }) {
  const stats = useMemo(() => computeSentimentStats(reviews), [reviews]);
  const legendStats = stats.filter(
    (stat) => !(stat.key === 'neutral' && stat.count === 0)
  );

  return (
    <div
      className="director-card sentiment-summary-card"
      aria-label="AI sentiment distribution"
    >
      <div className="sentiment-stacked-bar" role="img" aria-label={
        legendStats.map((s) => `${s.label}: ${s.percent}% (${s.count})`).join(', ')
      }>
        {stats.map((stat) =>
          stat.count > 0 ? (
            <div
              key={stat.key}
              className={`sentiment-stacked-segment is-${stat.key}`}
              style={{ flexGrow: stat.count }}
              title={`${stat.label}: ${stat.percent}% (${stat.count})`}
            />
          ) : null
        )}
      </div>

      <div className="sentiment-legend-row">
        {legendStats.map((stat) => (
          <div key={stat.key} className={`sentiment-legend-item is-${stat.key}`}>
            <span className="sentiment-legend-dot" aria-hidden="true" />
            <span className="sentiment-legend-label">{stat.label}</span>
            <span className="sentiment-legend-percent">{stat.percent}%</span>
            <span className="sentiment-legend-count">
              ({stat.count} {stat.count === 1 ? 'review' : 'reviews'})
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

/**
 * Compact editorial review card: rating beside username, single AI badge,
 * 3-line clamp with real overflow detection, safe Markdown, no footer/divider.
 */
export function ReviewCard({ review, isExpanded, onToggleExpand }) {
  const bodyRef = useRef(null);
  const [isOverflowing, setIsOverflowing] = useState(false);

  const author = review?.author || 'Anonymous';
  const avatarUrl = getAvatarUrl(review);
  const sentiment = normalizeSentiment(review?.sentiment);
  const confidencePct = parseConfidencePercent(review?.confidence);
  const ratingText = getValidRating(review?.rating);
  const content = typeof review?.content === 'string' ? review.content : '';

  const badgeLabel =
    confidencePct !== null
      ? `AI: ${sentiment.label} · ${confidencePct}%`
      : `AI: ${sentiment.label}`;

  const renderedContent = useMemo(
    () => renderSafeMarkdown(content, { collapseBlankLines: !isExpanded }),
    [content, isExpanded]
  );

  // Measure actual 3-line clamp overflow only while collapsed
  useEffect(() => {
    const el = bodyRef.current;
    if (!el || isExpanded) return undefined;

    const measure = () => {
      setIsOverflowing(el.scrollHeight > el.clientHeight + 1);
    };

    const rafId = requestAnimationFrame(measure);
    const timeoutId = setTimeout(measure, 0);
    let observer = null;
    if (typeof ResizeObserver !== 'undefined') {
      observer = new ResizeObserver(measure);
      observer.observe(el);
    }

    return () => {
      cancelAnimationFrame(rafId);
      clearTimeout(timeoutId);
      if (observer) observer.disconnect();
    };
  }, [renderedContent, isExpanded]);

  const showToggle = isOverflowing || isExpanded;

  return (
    <article className="review-card">
      <header className="review-card-top">
        <div className="review-author-group">
          <ReviewerAvatar author={author} avatarUrl={avatarUrl} />
          <div className="review-author-line">
            <h4 className="review-author-name">{author}</h4>
            {ratingText && (
              <span className="review-inline-rating" aria-label={`Rated ${ratingText}`}>
                <Star size={12.5} className="review-star-icon" aria-hidden="true" />
                <span>{ratingText}</span>
              </span>
            )}
          </div>
        </div>

        <span className={`review-sentiment-badge is-${sentiment.key}`}>
          <SentimentIcon sentimentKey={sentiment.key} size={11.5} />
          <span>{badgeLabel}</span>
        </span>
      </header>

      <div className="review-card-content">
        <div
          ref={bodyRef}
          className={`review-body-text ${isExpanded ? 'is-expanded' : 'is-clamped'}`}
        >
          {renderedContent}
        </div>
        {showToggle && (
          <button
            type="button"
            className="review-expand-btn"
            aria-expanded={isExpanded}
            onClick={onToggleExpand}
          >
            {isExpanded ? 'Show less' : 'Read more'}
          </button>
        )}
      </div>
    </article>
  );
}

/**
 * Movie Details Community Reviews section:
 * - Single Director-styled summary card with stacked bar
 * - Gallery-styled filter pills (hides sentiments with 0 reviews)
 * - 2-column compact card grid (1 column on mobile)
 * - Shows 4 reviews initially with View all reviews (N) / Show less toggle
 */
export default function ReviewsSection({
  reviews = [],
  headingColor,
  subtitleColor
}) {
  const [activeFilter, setActiveFilter] = useState('all');
  const [showAllReviews, setShowAllReviews] = useState(false);
  const [expandedKeys, setExpandedKeys] = useState({});

  const validReviews = useMemo(
    () => (Array.isArray(reviews) ? reviews.filter((rev) => rev && rev.content) : []),
    [reviews]
  );

  const reviewList = useMemo(
    () =>
      validReviews.map((rev, originalIndex) => ({
        review: rev,
        key: `${rev.author || 'Anonymous'}-${originalIndex}`,
        sentimentKey: normalizeSentiment(rev.sentiment).key
      })),
    [validReviews]
  );

  const totalCount = reviewList.length;

  const filterTabs = useMemo(() => {
    const counts = { positive: 0, negative: 0, neutral: 0 };
    reviewList.forEach((item) => {
      counts[item.sentimentKey] += 1;
    });

    const tabs = [{ id: 'all', label: 'All', count: totalCount }];
    SENTIMENT_META.forEach((meta) => {
      if (counts[meta.key] > 0) {
        tabs.push({ id: meta.key, label: meta.label, count: counts[meta.key] });
      }
    });
    return tabs;
  }, [reviewList, totalCount]);

  // Fall back to 'all' if the previously active sentiment disappears
  const effectiveFilter = filterTabs.some((t) => t.id === activeFilter)
    ? activeFilter
    : 'all';

  const filteredReviews = useMemo(() => {
    if (effectiveFilter === 'all') return reviewList;
    return reviewList.filter((item) => item.sentimentKey === effectiveFilter);
  }, [reviewList, effectiveFilter]);

  const filteredCount = filteredReviews.length;
  const visibleReviews = showAllReviews
    ? filteredReviews
    : filteredReviews.slice(0, INITIAL_VISIBLE_REVIEWS);
  const hasMoreReviews = filteredCount > INITIAL_VISIBLE_REVIEWS;

  const handleFilterChange = (filterId) => {
    setActiveFilter(filterId);
    setShowAllReviews(false);
  };

  const toggleReview = (reviewKey) => {
    setExpandedKeys((prev) => ({
      ...prev,
      [reviewKey]: !prev[reviewKey]
    }));
  };

  return (
    <section
      className="section-container reviews-section"
      aria-labelledby="community-reviews-heading"
    >
      {/* Section Header */}
      <div className="reviews-header-row">
        <div className="section-header-left reviews-header">
          <div className="reviews-heading-row">
            <h3
              id="community-reviews-heading"
              className="reviews-heading"
              style={headingColor ? { color: headingColor } : undefined}
            >
              <span className="reviews-heading-accent" aria-hidden="true">|</span>
              Community Reviews
            </h3>
            {totalCount > 0 && (
              <span className="reviews-count-pill" aria-label={`${totalCount} total reviews`}>
                {totalCount} {totalCount === 1 ? 'review' : 'reviews'}
              </span>
            )}
          </div>
          <p
            className="reviews-subtitle"
            style={subtitleColor ? { color: subtitleColor } : undefined}
          >
            What movie enthusiasts are saying
          </p>
        </div>

        {/* Filter Toggle Pills (reusing gallery tab styles) */}
        {totalCount > 0 && filterTabs.length > 1 && (
          <div
            className="gallery-tabs reviews-filter-tabs"
            role="tablist"
            aria-label="Filter reviews by sentiment"
          >
            {filterTabs.map((tab) => {
              const isActive = effectiveFilter === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  className={`gallery-tab-btn ${isActive ? 'is-active' : ''}`}
                  onClick={() => handleFilterChange(tab.id)}
                >
                  <span>{tab.label}</span>
                  <span className="gallery-tab-count">{tab.count}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {totalCount > 0 ? (
        <>
          {/* Single Summary Card styled like About the Director */}
          <SentimentOverview reviews={validReviews} />

          {/* Compact 2-Column Review Grid (1 column on mobile) */}
          <div className="reviews-cards-grid">
            {visibleReviews.map((item) => (
              <ReviewCard
                key={item.key}
                review={item.review}
                isExpanded={Boolean(expandedKeys[item.key])}
                onToggleExpand={() => toggleReview(item.key)}
              />
            ))}
          </div>

          {/* Expand / Collapse Toggle reusing View All Tracks button styling */}
          {hasMoreReviews && (
            <div className="soundtrack-toggle-wrap reviews-toggle-wrap">
              <button
                type="button"
                className="soundtrack-view-all-btn"
                onClick={() => setShowAllReviews((prev) => !prev)}
                aria-expanded={showAllReviews}
              >
                {showAllReviews ? (
                  <>
                    <ChevronUp size={15} aria-hidden="true" />
                    <span>Show less</span>
                  </>
                ) : (
                  <>
                    <ChevronDown size={15} aria-hidden="true" />
                    <span>View all reviews ({filteredCount})</span>
                  </>
                )}
              </button>
            </div>
          )}
        </>
      ) : (
        <div className="reviews-empty-card">
          <p>No reviews available for this movie yet. Stay tuned!</p>
        </div>
      )}
    </section>
  );
}
