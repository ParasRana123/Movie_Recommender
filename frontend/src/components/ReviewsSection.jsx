import React, { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { ArrowRight, Minus, Star, ThumbsDown, ThumbsUp } from 'lucide-react';

const AVATAR_TONE_COUNT = 6;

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
    return {
      key: 'positive',
      label: 'Positive',
      rawLabel: rawSentiment ? String(rawSentiment).trim() : 'Positive'
    };
  }
  if (value === 'bad' || value === 'negative') {
    return {
      key: 'negative',
      label: 'Negative',
      rawLabel: rawSentiment ? String(rawSentiment).trim() : 'Negative'
    };
  }
  return {
    key: 'neutral',
    label: 'Neutral',
    rawLabel: rawSentiment ? String(rawSentiment).trim() : 'Neutral'
  };
};

const parseConfidencePercent = (rawConfidence) => {
  if (rawConfidence === null || rawConfidence === undefined || rawConfidence === '') {
    return null;
  }
  const num = Number.parseFloat(String(rawConfidence).replace('%', '').trim());
  if (!Number.isFinite(num)) return null;
  return Math.max(0, Math.min(100, num));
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
 * Reusable compact AI sentiment overview computed strictly from all review predictions.
 */
export function SentimentOverview({ reviews = [] }) {
  const sentimentStats = useMemo(() => {
    const counts = { positive: 0, negative: 0, neutral: 0 };
    for (let i = 0; i < reviews.length; i += 1) {
      const { key } = normalizeSentiment(reviews[i]?.sentiment);
      counts[key] += 1;
    }

    const total = reviews.length;
    const toPercent = (count) => (total > 0 ? Math.round((count / total) * 100) : 0);

    return [
      { key: 'positive', label: 'Positive', count: counts.positive, percent: toPercent(counts.positive) },
      { key: 'negative', label: 'Negative', count: counts.negative, percent: toPercent(counts.negative) },
      { key: 'neutral', label: 'Neutral', count: counts.neutral, percent: toPercent(counts.neutral) }
    ];
  }, [reviews]);

  return (
    <div className="sentiment-overview-grid" aria-label="AI sentiment distribution">
      {sentimentStats.map((stat) => (
        <div key={stat.key} className={`sentiment-stat-card is-${stat.key}`}>
          <div className="sentiment-stat-top">
            <span className="sentiment-stat-label-wrap">
              <span className="sentiment-stat-dot" aria-hidden="true" />
              <span className="sentiment-stat-label">{stat.label}</span>
            </span>
            <span className="sentiment-stat-percent">{stat.percent}%</span>
          </div>

          <div className="sentiment-stat-count">
            {stat.count} {stat.count === 1 ? 'review' : 'reviews'}
          </div>

          <div
            className="sentiment-stat-track"
            role="progressbar"
            aria-label={`${stat.label} reviews`}
            aria-valuenow={stat.percent}
            aria-valuemin={0}
            aria-valuemax={100}
          >
            <div className="sentiment-stat-fill" style={{ width: `${stat.percent}%` }} />
          </div>
        </div>
      ))}
    </div>
  );
}

/**
 * Reusable individual editorial review card with independent Read more / Show less state.
 */
export function ReviewCard({ review, isExpanded, onToggleExpand }) {
  const author = review?.author || 'Anonymous';
  const avatarUrl = getAvatarUrl(review);
  const sentiment = normalizeSentiment(review?.sentiment);
  const confidencePct = parseConfidencePercent(review?.confidence);
  const hasConfidenceText = Boolean(review?.confidence && String(review.confidence).trim());
  const content = typeof review?.content === 'string' ? review.content : '';
  const isLong = content.length > 260;
  const ratingText = review?.rating || 'N/A';

  return (
    <article className="review-card">
      {/* Top: Reviewer identity & AI Sentiment badge */}
      <header className="review-card-top">
        <div className="review-author-group">
          <ReviewerAvatar author={author} avatarUrl={avatarUrl} />
          <div className="review-author-meta">
            <h4 className="review-author-name">{author}</h4>
          </div>
        </div>

        <span className={`review-sentiment-badge is-${sentiment.key}`}>
          <SentimentIcon sentimentKey={sentiment.key} size={12} />
          <span>{sentiment.label}</span>
        </span>
      </header>

      {/* Middle: Review content with independent 4-line clamp toggle */}
      <div className="review-card-content">
        <p className={`review-body-text ${isExpanded || !isLong ? 'is-expanded' : 'is-clamped'}`}>
          {content}
        </p>
        {isLong && (
          <button
            type="button"
            className="review-expand-btn"
            aria-expanded={isExpanded}
            onClick={onToggleExpand}
          >
            {isExpanded ? 'Show less' : 'Read more →'}
          </button>
        )}
      </div>

      {/* Bottom: User Rating & AI Sentiment Metadata */}
      <footer className="review-card-footer">
        <div className="review-meta-col">
          <span className="review-meta-label">User Rating</span>
          <span className="review-rating-value">
            <Star size={14} className="review-star-icon" aria-hidden="true" />
            <span>{ratingText}</span>
          </span>
        </div>

        <div className="review-meta-col is-right">
          <span className="review-meta-label">AI Sentiment</span>
          <div className="review-ai-detail">
            <span className={`review-ai-label is-${sentiment.key}`}>
              {sentiment.rawLabel}
            </span>
            {hasConfidenceText && (
              <span className="review-confidence-text">
                {String(review.confidence).trim()} confidence
              </span>
            )}
          </div>
          {confidencePct !== null && (
            <div
              className={`review-confidence-track is-${sentiment.key}`}
              aria-hidden="true"
            >
              <div
                className="review-confidence-fill"
                style={{ width: `${confidencePct}%` }}
              />
            </div>
          )}
        </div>
      </footer>
    </article>
  );
}

/**
 * Movie Details preview section: full-dataset sentiment overview + up to previewLimit cards + CTA.
 */
export default function ReviewsSection({
  reviews = [],
  movieTitle = '',
  movieData = null,
  previewLimit = 5,
  headingColor,
  subtitleColor
}) {
  const [expandedReviews, setExpandedReviews] = useState({});
  const navigate = useNavigate();

  const reviewList = useMemo(
    () => (Array.isArray(reviews) ? reviews.filter((rev) => rev && rev.content) : []),
    [reviews]
  );

  const totalCount = reviewList.length;
  const visibleReviews =
    typeof previewLimit === 'number' && previewLimit > 0
      ? reviewList.slice(0, previewLimit)
      : reviewList;
  const hasMoreReviews =
    Boolean(movieTitle) && typeof previewLimit === 'number' && totalCount > previewLimit;

  const toggleReview = (idx) => {
    setExpandedReviews((prev) => ({
      ...prev,
      [idx]: !prev[idx]
    }));
  };

  const handleViewAllClick = () => {
    if (!movieTitle) return;
    navigate(`/movie/${encodeURIComponent(movieTitle)}/reviews`, {
      state: movieData ? { movieData } : undefined
    });
  };

  return (
    <section
      className="section-container reviews-section"
      aria-labelledby="community-reviews-heading"
    >
      {/* Section Header */}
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

      {totalCount > 0 ? (
        <>
          {/* Compact AI Sentiment Overview based on the COMPLETE review dataset */}
          <SentimentOverview reviews={reviewList} />

          {/* Preview Review Cards (max 5 on Movie Details page) */}
          <div className="reviews-cards-list">
            {visibleReviews.map((rev, idx) => (
              <ReviewCard
                key={`${rev.author || 'Anonymous'}-${idx}`}
                review={rev}
                isExpanded={Boolean(expandedReviews[idx])}
                onToggleExpand={() => toggleReview(idx)}
              />
            ))}
          </div>

          {/* Centered View All Reviews CTA */}
          {hasMoreReviews && (
            <div className="reviews-view-all-wrap">
              <button
                type="button"
                className="reviews-view-all-btn"
                onClick={handleViewAllClick}
              >
                <span>View All {totalCount} Reviews</span>
                <ArrowRight size={16} strokeWidth={2.2} aria-hidden="true" />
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
