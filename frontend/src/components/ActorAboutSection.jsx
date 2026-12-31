import React, { useMemo, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  computeAgeFromBirthday,
  mapDepartmentLabel,
  splitBiographyIntoParagraphs
} from '../utils/actorHelpers';

const BIO_COLLAPSE_PARAGRAPH_COUNT = 2;

export default function ActorAboutSection({
  actorData,
  stats,
  careerHighlights = [],
  headingColor
}) {
  const [isBioExpanded, setIsBioExpanded] = useState(false);
  const navigate = useNavigate();

  const rawBio = actorData?.biography || '';
  const paragraphs = useMemo(() => splitBiographyIntoParagraphs(rawBio), [rawBio]);
  const isLongBio = paragraphs.length > BIO_COLLAPSE_PARAGRAPH_COUNT;
  const visibleParagraphs =
    isLongBio && !isBioExpanded
      ? paragraphs.slice(0, BIO_COLLAPSE_PARAGRAPH_COUNT)
      : paragraphs;

  const birthday =
    actorData?.birthday && actorData.birthday !== 'Unknown' ? actorData.birthday : '';
  const birthPlace =
    actorData?.birth_place && actorData.birth_place !== 'Unknown' ? actorData.birth_place : '';
  const age = computeAgeFromBirthday(birthday);
  const professionLabel = mapDepartmentLabel(actorData?.known_for_department);

  const quickFacts = [
    birthday ? { label: 'Born', value: birthday } : null,
    age !== null ? { label: 'Age', value: `${age}` } : null,
    birthPlace ? { label: 'Place of Birth', value: birthPlace } : null,
    { label: 'Known for', value: professionLabel },
    { label: 'Total Movies', value: `${stats.totalMovies}` }
  ].filter(Boolean);

  return (
    <section
      className="section-container director-profile-section actor-about-section"
      aria-labelledby="about-actor-heading"
    >
      <div className="section-header-left director-section-heading-wrap">
        <h3
          id="about-actor-heading"
          className="director-section-heading"
          style={headingColor ? { color: headingColor } : undefined}
        >
          <span className="director-heading-accent" aria-hidden="true">|</span>
          About the Actor
        </h3>
      </div>

      <article className="director-card actor-about-card">
        <div className="actor-about-grid">
          {/* Left (~65%): Biography in short readable paragraphs, no inner scrollbar */}
          <div className="actor-bio-col">
            <span className="director-subsection-label">Biography</span>
            {visibleParagraphs.length > 0 ? (
              <div className="actor-bio-paragraphs">
                {visibleParagraphs.map((para, idx) => (
                  <p key={idx} className="director-bio-text actor-bio-para">
                    {para}
                  </p>
                ))}
              </div>
            ) : (
              <p className="director-bio-text actor-bio-para">
                Biography not available for this actor.
              </p>
            )}

            {isLongBio && (
              <button
                type="button"
                className="director-bio-toggle"
                aria-expanded={isBioExpanded}
                onClick={() => setIsBioExpanded((prev) => !prev)}
              >
                {isBioExpanded ? 'Show less' : 'Read full biography'}
              </button>
            )}
          </div>

          {/* Right (~35%): Quick Facts */}
          <aside className="actor-facts-col" aria-label="Quick facts">
            <span className="director-subsection-label">Quick Facts</span>
            <dl className="actor-facts-list">
              {quickFacts.map((fact) => (
                <div key={fact.label} className="actor-fact-row">
                  <dt className="actor-fact-label">{fact.label}</dt>
                  <dd className="actor-fact-value">{fact.value}</dd>
                </div>
              ))}
            </dl>
          </aside>
        </div>

        {/* Bottom: Career Highlights chips (reusing Notable Works pill styles) */}
        {careerHighlights.length > 0 && (
          <div className="actor-highlights-block">
            <span className="director-subsection-label">Career Highlights</span>
            <div className="director-works-list">
              {careerHighlights.map((movie) => (
                <button
                  key={movie.id || movie.title}
                  type="button"
                  className="director-work-pill"
                  onClick={() => navigate(`/movie/${encodeURIComponent(movie.title)}`)}
                  title={`Explore ${movie.title}`}
                >
                  <span className="director-work-title">{movie.title}</span>
                  {movie.release_year && (
                    <span className="director-work-year">{movie.release_year}</span>
                  )}
                </button>
              ))}
            </div>
          </div>
        )}
      </article>
    </section>
  );
}
