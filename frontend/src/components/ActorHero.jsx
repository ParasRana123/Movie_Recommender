import React, { useState } from 'react';
import { Calendar, Camera, MapPin, Star } from 'lucide-react';
import { getInitials, isUsableImageUrl, mapDepartmentLabel } from '../utils/actorHelpers';

export default function ActorHero({
  actorData,
  stats,
  backdropUrl = '',
  externalIds = null
}) {
  const [profileFailed, setProfileFailed] = useState(false);
  const [loadedBackdropUrl, setLoadedBackdropUrl] = useState('');
  const [failedBackdropUrl, setFailedBackdropUrl] = useState('');

  const name = actorData?.name || 'Unknown';
  const professionLabel = mapDepartmentLabel(actorData?.known_for_department);
  const birthday =
    actorData?.birthday && actorData.birthday !== 'Unknown' ? actorData.birthday : '';
  const birthPlace =
    actorData?.birth_place && actorData.birth_place !== 'Unknown' ? actorData.birth_place : '';

  const hasProfile = isUsableImageUrl(actorData?.profile) && !profileFailed;
  const hasBackdrop = Boolean(backdropUrl && failedBackdropUrl !== backdropUrl);
  const isBackdropLoaded = hasBackdrop && loadedBackdropUrl === backdropUrl;
  const ambientBg = hasBackdrop ? backdropUrl : (hasProfile ? actorData.profile : '');

  const statItems = [
    { key: 'movies', label: 'Movies', value: stats.totalMovies, icon: null },
    stats.avgRating !== null
      ? { key: 'rating', label: 'Avg Rating', value: stats.avgRating, icon: 'star' }
      : null,
    stats.activeSince !== null
      ? { key: 'since', label: 'Active Since', value: stats.activeSince, icon: null }
      : null
  ].filter(Boolean);

  const socialLinks = [
    externalIds?.imdb_id
      ? {
          key: 'imdb',
          href: `https://www.imdb.com/name/${encodeURIComponent(externalIds.imdb_id)}/`,
          label: `${name} on IMDb`,
          title: 'IMDb',
          kind: 'imdb'
        }
      : null,
    externalIds?.instagram_id
      ? {
          key: 'instagram',
          href: `https://www.instagram.com/${encodeURIComponent(externalIds.instagram_id)}/`,
          label: `${name} on Instagram`,
          title: 'Instagram',
          kind: 'instagram'
        }
      : null,
    externalIds?.twitter_id
      ? {
          key: 'x',
          href: `https://x.com/${encodeURIComponent(externalIds.twitter_id)}`,
          label: `${name} on X`,
          title: 'X',
          kind: 'x'
        }
      : null
  ].filter(Boolean);

  return (
    <section className="movie-hero actor-hero" aria-label={`${name} profile overview`}>
      {/* Ambient & Right-Side Backdrop (matches Movie Details hero fade in light & dark mode) */}
      <div className="movie-hero-backdrop-wrap" aria-hidden="true">
        {ambientBg && (
          <div
            className="movie-hero-backdrop-ambient"
            style={{ backgroundImage: `url('${ambientBg}')` }}
          />
        )}

        {hasBackdrop && (
          <div className={`movie-hero-right-media ${isBackdropLoaded ? 'is-loaded' : ''}`}>
            <img
              key={backdropUrl}
              src={backdropUrl}
              alt=""
              className="movie-hero-right-img"
              decoding="async"
              onLoad={() => setLoadedBackdropUrl(backdropUrl)}
              onError={() => setFailedBackdropUrl(backdropUrl)}
            />
          </div>
        )}

        <div className="movie-hero-overlay-left" />
        <div className="movie-hero-overlay-edge" />
        <div className="movie-hero-overlay-bottom" />
      </div>

      <div className="movie-hero-inner actor-hero-inner">
        {/* Left: Portrait matching Director photo radius & shadow */}
        <div className="director-portrait-wrap actor-hero-portrait">
          {hasProfile ? (
            <img
              src={actorData.profile}
              alt={name}
              className="director-portrait-img"
              decoding="async"
              onError={() => setProfileFailed(true)}
            />
          ) : (
            <div className="director-portrait-fallback" aria-label={`Portrait unavailable for ${name}`}>
              <span>{getInitials(name)}</span>
            </div>
          )}
        </div>

        {/* Right: Actor Identity, Metadata & Stats */}
        <div className="actor-hero-details">
          <h1 className="movie-hero-title actor-hero-title">{name}</h1>

          <div className="actor-hero-chip-row">
            <span className="movie-hero-genre-chip">{professionLabel}</span>

            {socialLinks.length > 0 && (
              <div className="actor-social-links" aria-label="Social links">
                {socialLinks.map((link) => (
                  <a
                    key={link.key}
                    href={link.href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className={`actor-social-btn is-${link.kind}`}
                    aria-label={link.label}
                    title={link.title}
                  >
                    {link.kind === 'imdb' && <span>IMDb</span>}
                    {link.kind === 'instagram' && (
                      <Camera size={15} strokeWidth={2} aria-hidden="true" />
                    )}
                    {link.kind === 'x' && <span>X</span>}
                  </a>
                ))}
              </div>
            )}
          </div>

          {(birthday || birthPlace) && (
            <div className="movie-hero-meta actor-hero-meta">
              {birthday && (
                <span className="movie-hero-meta-item">
                  <Calendar size={14} aria-hidden="true" />
                  <span>{birthday}</span>
                </span>
              )}
              {birthday && birthPlace && (
                <span className="movie-hero-meta-dot" aria-hidden="true">•</span>
              )}
              {birthPlace && (
                <span className="movie-hero-meta-item">
                  <MapPin size={14} aria-hidden="true" />
                  <span>{birthPlace}</span>
                </span>
              )}
            </div>
          )}

          {statItems.length > 0 && (
            <div className="actor-hero-stats" aria-label="Career statistics">
              {statItems.map((item) => (
                <div key={item.key} className="actor-stat-box">
                  <span className="actor-stat-value">
                    {item.icon === 'star' && (
                      <Star size={14} className="review-star-icon" aria-hidden="true" />
                    )}
                    <span>{item.value}</span>
                  </span>
                  <span className="actor-stat-label">{item.label}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
