import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';

const getInitials = (name) => {
  if (!name || typeof name !== 'string') return '?';
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return '?';
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
};

const isUsablePortraitUrl = (url) =>
  Boolean(url && typeof url === 'string' && !url.includes('placeholder'));

export default function DirectorSection({
  directorName,
  directorImage,
  directorBio,
  directorRoles = [],
  notableWorks = [],
  headingColor
}) {
  const [isBioExpanded, setIsBioExpanded] = useState(false);
  const [imgFailed, setImgFailed] = useState(false);
  const navigate = useNavigate();

  const resolvedName = directorName && directorName !== 'Unknown' ? directorName : 'Unknown';
  const resolvedBio =
    directorBio && directorBio.trim()
      ? directorBio.trim()
      : 'Biography not available for this director.';
  const showBioToggle = resolvedBio.length > 260;

  const validRoles = Array.isArray(directorRoles)
    ? directorRoles.map((role) => String(role).trim()).filter(Boolean)
    : [];
  const rolesToDisplay = validRoles.length > 0 ? validRoles : (resolvedName !== 'Unknown' ? ['Director'] : []);

  const validWorks = Array.isArray(notableWorks)
    ? notableWorks.filter((work) => work && typeof work.title === 'string' && work.title.trim())
    : [];

  const hasPortrait = isUsablePortraitUrl(directorImage) && !imgFailed;

  const handleWorkClick = (workTitle) => {
    navigate(`/movie/${encodeURIComponent(workTitle)}`);
  };

  return (
    <section
      className="section-container director-profile-section"
      aria-labelledby="about-director-heading"
    >
      <div className="section-header-left director-section-heading-wrap">
        <h3
          id="about-director-heading"
          className="director-section-heading"
          style={headingColor ? { color: headingColor } : undefined}
        >
          <span className="director-heading-accent" aria-hidden="true">|</span>
          About the Director
        </h3>
      </div>

      <article className="director-card">
        {/* Left: Refined Director Portrait */}
        <div className="director-portrait-wrap">
          {hasPortrait ? (
            <img
              src={directorImage}
              alt={resolvedName}
              className="director-portrait-img"
              loading="lazy"
              decoding="async"
              onError={() => setImgFailed(true)}
            />
          ) : (
            <div
              className="director-portrait-fallback"
              aria-label={`Portrait unavailable for ${resolvedName}`}
            >
              <span>{getInitials(resolvedName)}</span>
            </div>
          )}
        </div>

        {/* Right: Editorial Filmmaker Details */}
        <div className="director-card-body">
          <div className="director-header-group">
            <span className="director-eyebrow">Film Director</span>
            <h2 className="director-name">{resolvedName}</h2>
            {rolesToDisplay.length > 0 && (
              <div className="director-roles" aria-label="Professional roles">
                {rolesToDisplay.map((role, idx) => (
                  <React.Fragment key={role}>
                    {idx > 0 && (
                      <span className="director-role-dot" aria-hidden="true">·</span>
                    )}
                    <span className="director-role-item">{role}</span>
                  </React.Fragment>
                ))}
              </div>
            )}
          </div>

          <div className="director-bio-block">
            <span className="director-subsection-label">Biography</span>
            <p className={`director-bio-text ${isBioExpanded || !showBioToggle ? 'is-expanded' : 'is-clamped'}`}>
              {resolvedBio}
            </p>
            {showBioToggle && (
              <button
                type="button"
                className="director-bio-toggle"
                aria-expanded={isBioExpanded}
                onClick={() => setIsBioExpanded((prev) => !prev)}
              >
                {isBioExpanded ? 'See Less' : 'See More'}
              </button>
            )}
          </div>

          {validWorks.length > 0 && (
            <div className="director-works-block">
              <span className="director-subsection-label">Notable Works</span>
              <div className="director-works-list">
                {validWorks.map((work) => (
                  <button
                    key={work.id || work.title}
                    type="button"
                    className="director-work-pill"
                    onClick={() => handleWorkClick(work.title)}
                    title={`Explore ${work.title}`}
                  >
                    <span className="director-work-title">{work.title}</span>
                    {work.release_year && (
                      <span className="director-work-year">{work.release_year}</span>
                    )}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </article>
    </section>
  );
}
