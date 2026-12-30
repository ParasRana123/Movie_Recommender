import React, { useEffect, useMemo, useState } from 'react';
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom';
import { ArrowLeft, Star } from 'lucide-react';
import Navbar from '../components/Navbar';
import Loader from '../components/Loader';
import { ReviewCard, SentimentOverview } from '../components/ReviewsSection';
import { fetchMovieDetails } from '../api/movieApi';

export default function AllReviewsPage() {
  const { movieTitle } = useParams();
  const location = useLocation();
  const navigate = useNavigate();

  const decodedTitle = movieTitle ? decodeURIComponent(movieTitle) : '';
  const stateMovieData = location.state?.movieData || null;
  const hasMatchingState = Boolean(
    stateMovieData &&
      stateMovieData.title &&
      stateMovieData.title.toLowerCase() === decodedTitle.toLowerCase()
  );

  const [fetchedState, setFetchedState] = useState({ key: '', data: null, error: false });
  const [expandedReviews, setExpandedReviews] = useState({});
  const [posterFailed, setPosterFailed] = useState(false);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, [movieTitle]);

  useEffect(() => {
    if (!decodedTitle || hasMatchingState) {
      return undefined;
    }

    let isMounted = true;
    fetchMovieDetails(decodedTitle)
      .then((data) => {
        if (!isMounted) return;
        setFetchedState({ key: decodedTitle, data, error: false });
      })
      .catch((err) => {
        if (!isMounted) return;
        console.error('Error loading all reviews:', err);
        setFetchedState({ key: decodedTitle, data: null, error: true });
      });

    return () => {
      isMounted = false;
    };
  }, [decodedTitle, hasMatchingState]);

  const isFetchCurrent = fetchedState.key === decodedTitle;
  const movieData = hasMatchingState
    ? stateMovieData
    : (isFetchCurrent ? fetchedState.data : null);
  const error = !decodedTitle || (!hasMatchingState && isFetchCurrent && fetchedState.error);
  const loading = Boolean(decodedTitle && !hasMatchingState && !isFetchCurrent);

  const reviewList = useMemo(
    () =>
      Array.isArray(movieData?.reviews)
        ? movieData.reviews.filter((rev) => rev && rev.content)
        : [],
    [movieData]
  );

  const resolvedTitle = movieData?.title || decodedTitle;
  const movieDetailsPath = `/movie/${encodeURIComponent(resolvedTitle)}`;
  const releaseYear = movieData?.release_date
    ? String(movieData.release_date).slice(0, 4)
    : '';
  const hasPoster = Boolean(
    movieData?.poster && !movieData.poster.includes('placeholder') && !posterFailed
  );

  const numericRating = Number.parseFloat(movieData?.vote_average);
  const formattedRating = Number.isFinite(numericRating) ? numericRating.toFixed(1) : '';

  const toggleReview = (idx) => {
    setExpandedReviews((prev) => ({
      ...prev,
      [idx]: !prev[idx]
    }));
  };

  return (
    <div id="content" className="all-reviews-page">
      <Navbar
        onSearchMovie={(newTitle) => navigate(`/movie/${encodeURIComponent(newTitle)}`)}
        initialQuery={resolvedTitle}
      />

      {loading && <Loader />}

      {!loading && error && (
        <main className="all-reviews-container">
          <div className="all-reviews-error-card">
            <h2>Movie Not Found</h2>
            <p>
              We couldn&apos;t load reviews for <strong>{decodedTitle || 'this movie'}</strong>.
              Please check the URL or search for another movie above.
            </p>
            <Link to="/" className="all-reviews-back-btn">
              <ArrowLeft size={16} aria-hidden="true" />
              <span>Back to Home</span>
            </Link>
          </div>
        </main>
      )}

      {!loading && !error && movieData && (
        <main className="all-reviews-container">
          {/* Top Back Navigation */}
          <Link to={movieDetailsPath} className="all-reviews-back-link">
            <ArrowLeft size={16} strokeWidth={2.2} aria-hidden="true" />
            <span>Back to Movie Details</span>
          </Link>

          {/* Compact Movie Identification Header */}
          <header className="all-reviews-movie-header">
            {hasPoster && (
              <Link to={movieDetailsPath} className="all-reviews-poster-link" tabIndex={-1}>
                <img
                  src={movieData.poster}
                  alt={resolvedTitle}
                  className="all-reviews-poster"
                  onError={() => setPosterFailed(true)}
                />
              </Link>
            )}

            <div className="all-reviews-movie-meta">
              <div className="all-reviews-title-row">
                <h1 className="all-reviews-heading">
                  <span className="reviews-heading-accent" aria-hidden="true">|</span>
                  All Community Reviews
                </h1>
                <span className="reviews-count-pill">
                  {reviewList.length} {reviewList.length === 1 ? 'review' : 'reviews'}
                </span>
              </div>

              <div className="all-reviews-movie-sub">
                <Link to={movieDetailsPath} className="all-reviews-movie-title">
                  {resolvedTitle}
                </Link>
                {releaseYear && (
                  <span className="all-reviews-movie-year">{releaseYear}</span>
                )}
                {formattedRating && (
                  <span className="all-reviews-movie-rating">
                    <Star size={13} className="review-star-icon" aria-hidden="true" />
                    <span>{formattedRating} / 10</span>
                  </span>
                )}
              </div>
            </div>
          </header>

          {reviewList.length > 0 ? (
            <>
              <SentimentOverview reviews={reviewList} />

              <div className="reviews-cards-list">
                {reviewList.map((rev, idx) => (
                  <ReviewCard
                    key={`${rev.author || 'Anonymous'}-${idx}`}
                    review={rev}
                    isExpanded={Boolean(expandedReviews[idx])}
                    onToggleExpand={() => toggleReview(idx)}
                  />
                ))}
              </div>
            </>
          ) : (
            <div className="reviews-empty-card">
              <p>No reviews available for this movie yet. Stay tuned!</p>
            </div>
          )}
        </main>
      )}
    </div>
  );
}
