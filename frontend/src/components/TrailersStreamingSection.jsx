import React, { useMemo, useState } from 'react';
import { ChevronUp, Play } from 'lucide-react';
import {
  buildYouTubeEmbedUrl,
  extractYouTubeId,
  formatLanguageName,
  formatShortCurrency,
  normalizeStreamingProviders,
  parseCurrencyAmount
} from '../utils/streamingHelpers';

const MAX_COLLAPSED_LOGOS = 8;

export default function TrailersStreamingSection({
  movieTitle = '',
  trailer = '',
  teaser = '',
  backdrop = '',
  streamingAvailability = [],
  budget = '',
  revenue = '',
  originalLanguage = '',
  headingColor,
  subtitleColor
}) {
  const trailerId = extractYouTubeId(trailer);
  const teaserId = extractYouTubeId(teaser);

  const videoOptions = useMemo(() => {
    const list = [];
    if (trailerId) list.push({ id: 'trailer', label: 'Trailer', videoId: trailerId });
    if (teaserId) list.push({ id: 'teaser', label: 'Teaser', videoId: teaserId });
    return list;
  }, [trailerId, teaserId]);

  const defaultTab = videoOptions[0]?.id || '';
  const [selectedTab, setSelectedTab] = useState(defaultTab);
  const [isPlaying, setIsPlaying] = useState(false);
  const [thumbStage, setThumbStage] = useState(0); // 0: maxresdefault, 1: hqdefault, 2: backdrop
  const [showAllLogos, setShowAllLogos] = useState(false);

  const activeVideo =
    videoOptions.find((v) => v.id === selectedTab) || videoOptions[0] || null;
  const hasVideos = Boolean(activeVideo);
  const showToggle = videoOptions.length > 1;

  const providers = useMemo(
    () => normalizeStreamingProviders(streamingAvailability, movieTitle),
    [streamingAvailability, movieTitle]
  );

  const hasOverflowLogos = providers.length > MAX_COLLAPSED_LOGOS;
  const visibleProviders =
    showAllLogos || !hasOverflowLogos
      ? providers
      : providers.slice(0, MAX_COLLAPSED_LOGOS - 1);
  const remainingCount = hasOverflowLogos
    ? providers.length - (MAX_COLLAPSED_LOGOS - 1)
    : 0;

  const budgetAmount = parseCurrencyAmount(budget);
  const revenueAmount = parseCurrencyAmount(revenue);
  const budgetText = formatShortCurrency(budgetAmount);
  const revenueText = formatShortCurrency(revenueAmount);
  const roiMultiplier =
    budgetAmount && revenueAmount ? (revenueAmount / budgetAmount).toFixed(1) : '';
  const languageName = formatLanguageName(originalLanguage);
  const hasMeta = Boolean(budgetText || revenueText || languageName);

  const getThumbnailSrc = () => {
    if (!activeVideo) return backdrop || '';
    if (thumbStage === 0) {
      return `https://i.ytimg.com/vi/${activeVideo.videoId}/maxresdefault.jpg`;
    }
    if (thumbStage === 1) {
      return `https://i.ytimg.com/vi/${activeVideo.videoId}/hqdefault.jpg`;
    }
    return backdrop || '';
  };

  const handleThumbError = () => {
    setThumbStage((prev) => (prev < 2 ? prev + 1 : prev));
  };

  const handleSwitchVideo = (tabId) => {
    if (tabId === activeVideo?.id) return;
    setSelectedTab(tabId);
    // Switching toggle stops current video immediately and resets thumbnail fallback
    setIsPlaying(false);
    setThumbStage(0);
  };

  return (
    <section
      className="section-container streaming-section-outer"
      aria-labelledby="trailers-streaming-heading"
    >
      <div className="ts-header-row">
        <div className="section-header-left" style={{ textAlign: 'left' }}>
          <h3
            id="trailers-streaming-heading"
            className="ts-section-heading"
            style={headingColor ? { color: headingColor } : undefined}
          >
            <span className="director-heading-accent" aria-hidden="true">|</span>
            Trailers &amp; Streaming
          </h3>
        </div>

        {/* Trailer / Teaser Toggle reusing Gallery tab styles */}
        {showToggle && (
          <div
            className="gallery-tabs ts-video-toggle"
            role="tablist"
            aria-label="Video type"
          >
            {videoOptions.map((opt) => {
              const isActive = opt.id === activeVideo?.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  className={`gallery-tab-btn ${isActive ? 'is-active' : ''}`}
                  onClick={() => handleSwitchVideo(opt.id)}
                >
                  <span>{opt.label}</span>
                </button>
              );
            })}
          </div>
        )}
      </div>

      <div className={`ts-layout ${hasVideos ? 'has-video' : 'no-video'}`}>
        {/* Left: Single Large 16:9 Lazy Video Player */}
        {hasVideos && activeVideo && (
          <div className="ts-player-shell">
            {isPlaying ? (
              <iframe
                key={activeVideo.videoId}
                src={buildYouTubeEmbedUrl(activeVideo.videoId)}
                title={`${movieTitle} ${activeVideo.label}`}
                className="ts-player-iframe"
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
                allowFullScreen
              />
            ) : (
              <button
                type="button"
                className="ts-thumb-btn"
                onClick={() => setIsPlaying(true)}
                aria-label={`Play ${movieTitle} ${activeVideo.label}`}
              >
                {getThumbnailSrc() && (
                  <img
                    key={`${activeVideo.videoId}-${thumbStage}`}
                    src={getThumbnailSrc()}
                    alt={`${movieTitle} ${activeVideo.label} thumbnail`}
                    className="ts-thumb-img"
                    loading="lazy"
                    decoding="async"
                    onError={handleThumbError}
                  />
                )}
                <span className="ts-thumb-scrim" aria-hidden="true" />
                <span className="ts-play-circle" aria-hidden="true">
                  <Play size={26} fill="currentColor" strokeWidth={1.6} />
                </span>
              </button>
            )}
          </div>
        )}

        {/* Right (or full-width if no videos): Streaming On & Box Office Card */}
        <div className="ts-info-slot">
          <aside className="director-card ts-info-card">
          <div className="ts-providers-section">
            <span className="director-subsection-label">Streaming On</span>

            {providers.length > 0 ? (
              <div className={`ts-logo-scroll ${showAllLogos ? 'is-expanded' : ''}`}>
                <div className="ts-logo-grid">
                  {visibleProviders.map((prov) => (
                    <a
                      key={prov.key}
                      href={prov.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="ts-logo-tile"
                      aria-label={`Watch ${movieTitle} on ${prov.name}`}
                      title={prov.name}
                      data-tooltip={prov.name}
                    >
                      <img
                        src={prov.logo}
                        alt={prov.name}
                        className="ts-logo-img"
                        loading="lazy"
                        decoding="async"
                      />
                    </a>
                  ))}

                  {hasOverflowLogos && !showAllLogos && (
                    <button
                      type="button"
                      className="ts-logo-tile ts-more-tile"
                      onClick={() => setShowAllLogos(true)}
                      aria-label={`Show ${remainingCount} more streaming platforms`}
                      title={`Show ${remainingCount} more`}
                    >
                      <span>+{remainingCount}</span>
                    </button>
                  )}

                  {hasOverflowLogos && showAllLogos && (
                    <button
                      type="button"
                      className="ts-logo-tile ts-more-tile is-collapse"
                      onClick={() => setShowAllLogos(false)}
                      aria-label="Show fewer streaming platforms"
                      title="Show less"
                    >
                      <ChevronUp size={18} strokeWidth={2.3} aria-hidden="true" />
                    </button>
                  )}
                </div>
              </div>
            ) : (
              <p
                className="ts-empty-text"
                style={subtitleColor ? { color: subtitleColor } : undefined}
              >
                Check local streaming platforms
              </p>
            )}
          </div>

          {hasMeta && (
            <div className="ts-meta-section">
              {(budgetText || revenueText) && (
                <div className="ts-finance-row">
                  {budgetText && (
                    <div className="ts-meta-item">
                      <span className="director-subsection-label">Budget</span>
                      <span className="ts-meta-value">{budgetText}</span>
                    </div>
                  )}

                  {revenueText && (
                    <div className="ts-meta-item">
                      <span className="director-subsection-label">Revenue</span>
                      <div className="ts-revenue-line">
                        <span className="ts-meta-value">{revenueText}</span>
                        {roiMultiplier && (
                          <span className="ts-roi-tag">{roiMultiplier}x of budget</span>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {languageName && (
                <div className="ts-meta-item">
                  <span className="director-subsection-label">Original Language</span>
                  <span className="ts-meta-value">{languageName}</span>
                </div>
              )}
            </div>
          )}
          </aside>
        </div>
      </div>
    </section>
  );
}
