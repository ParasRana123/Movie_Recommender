import React, { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowUpRight, Play } from 'lucide-react';
import {
  buildIndiaWatchTabs,
  buildYouTubeEmbedUrl,
  extractYouTubeId,
  formatKeyCrew,
  formatLanguageName,
  formatShortCurrency,
  parseCurrencyAmount
} from '../utils/streamingHelpers';

export default function TrailersStreamingSection({
  movieTitle = '',
  trailer = '',
  teaser = '',
  backdrop = '',
  streamingAvailability = [],
  watchProvidersIn = null,
  keyCrew = null,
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

  const activeVideo =
    videoOptions.find((v) => v.id === selectedTab) || videoOptions[0] || null;
  const hasVideos = Boolean(activeVideo);
  const showToggle = videoOptions.length > 1;

  // India watch providers grouped by Stream / Rent / Buy (only non-empty tabs)
  const watchTabs = useMemo(
    () => buildIndiaWatchTabs(watchProvidersIn, streamingAvailability),
    [watchProvidersIn, streamingAvailability]
  );
  const [selectedWatchTab, setSelectedWatchTab] = useState('');
  const activeWatchTab =
    watchTabs.find((tab) => tab.id === selectedWatchTab) || watchTabs[0] || null;
  const activeProviders = activeWatchTab ? activeWatchTab.providers : [];
  const showWatchTabs = watchTabs.length > 1;

  // Key Crew (Writer, Music, Cinematography), omitting missing roles
  const keyCrewItems = useMemo(() => formatKeyCrew(keyCrew), [keyCrew]);

  // Measure card height on desktop so Key Crew only shows when vertical room remains
  const infoCardRef = useRef(null);
  const [cardSize, setCardSize] = useState({ height: 0, width: 0 });
  const [isStackedLayout, setIsStackedLayout] = useState(false);

  useEffect(() => {
    if (typeof window === 'undefined') return undefined;
    const mq = window.matchMedia('(max-width: 900px)');
    const syncStacked = () => setIsStackedLayout(mq.matches);
    syncStacked();
    mq.addEventListener?.('change', syncStacked);
    return () => mq.removeEventListener?.('change', syncStacked);
  }, []);

  useEffect(() => {
    const el = infoCardRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return undefined;
    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      setCardSize({ height: rect.height, width: rect.width });
    };
    updateSize();
    const observer = new ResizeObserver(updateSize);
    observer.observe(el);
    return () => observer.disconnect();
  }, [hasVideos]);

  const minRoomForCrew =
    activeProviders.length === 0 ? 330 : activeProviders.length === 1 ? 385 : 445;
  const hasRoomForCrew =
    !hasVideos || isStackedLayout || (cardSize.height > 0 && cardSize.height >= minRoomForCrew);
  const showKeyCrew =
    activeProviders.length <= 2 && keyCrewItems.length > 0 && hasRoomForCrew;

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
          <aside ref={infoCardRef} className="director-card ts-info-card">
            <div className="ts-providers-section">
              <div className="ts-card-top">
                <span className="director-subsection-label">Streaming On</span>

                {showWatchTabs && (
                  <div
                    className="gallery-tabs ts-watch-tabs"
                    role="tablist"
                    aria-label="Availability options"
                  >
                    {watchTabs.map((tab) => {
                      const isActive = tab.id === activeWatchTab?.id;
                      return (
                        <button
                          key={tab.id}
                          type="button"
                          role="tab"
                          aria-selected={isActive}
                          className={`gallery-tab-btn ts-watch-tab-btn ${isActive ? 'is-active' : ''}`}
                          onClick={() => setSelectedWatchTab(tab.id)}
                        >
                          <span>{tab.label}</span>
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>

              {activeProviders.length > 0 ? (
                <div className="ts-provider-scroll">
                  <div className="ts-provider-list">
                    {activeProviders.map((prov) => {
                      const rowContent = (
                        <>
                          <img
                            src={prov.logo}
                            alt={prov.name}
                            className="ts-row-logo"
                            loading="lazy"
                            decoding="async"
                          />
                          <div className="ts-row-text">
                            <span className="ts-row-name">{prov.name}</span>
                            <span className="ts-row-badge">{activeWatchTab.badgeLabel}</span>
                          </div>
                          {prov.url && (
                            <ArrowUpRight
                              size={16}
                              strokeWidth={2}
                              className="ts-row-arrow"
                              aria-hidden="true"
                            />
                          )}
                        </>
                      );

                      if (prov.url) {
                        return (
                          <a
                            key={`${activeWatchTab.id}-${prov.key}`}
                            href={prov.url}
                            target="_blank"
                            rel="noopener noreferrer"
                            className="ts-provider-row"
                            aria-label={`${prov.name} (${activeWatchTab.badgeLabel}) — open JustWatch link`}
                          >
                            {rowContent}
                          </a>
                        );
                      }

                      return (
                        <div
                          key={`${activeWatchTab.id}-${prov.key}`}
                          className="ts-provider-row is-static"
                        >
                          {rowContent}
                        </div>
                      );
                    })}
                  </div>
                </div>
              ) : (
                <p
                  className="ts-empty-text"
                  style={subtitleColor ? { color: subtitleColor } : undefined}
                >
                  Not available to stream in India right now
                </p>
              )}

              {showKeyCrew && (
                <div className="ts-key-crew">
                  <span className="director-subsection-label">Key Crew</span>
                  <div className="ts-crew-list">
                    {keyCrewItems.map((item) => (
                      <div key={item.role} className="ts-crew-row">
                        <span className="ts-crew-role">{item.role}</span>
                        <span className="ts-crew-name" title={item.name}>{item.name}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <p
                className="ts-attribution"
                style={subtitleColor ? { color: subtitleColor } : undefined}
              >
                Availability in India · Data by JustWatch
              </p>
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
