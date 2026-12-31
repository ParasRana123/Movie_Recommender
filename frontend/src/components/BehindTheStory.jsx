import React, { useEffect, useState } from 'react';
import { BookOpen, ExternalLink, Landmark, ScrollText } from 'lucide-react';
import { fetchMovieBehindTheStory } from '../api/movieApi';
import { useTheme } from '../context/ThemeContext';

const isSafeWikipediaUrl = (url) => {
  if (!url || typeof url !== 'string') return false;
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'https:' && parsed.hostname.endsWith('wikipedia.org');
  } catch {
    return false;
  }
};

function StoryBadgeIcon({ kind }) {
  if (kind === 'book') return <BookOpen size={14} strokeWidth={2.2} aria-hidden="true" />;
  if (kind === 'true_events') return <Landmark size={14} strokeWidth={2.2} aria-hidden="true" />;
  return <ScrollText size={14} strokeWidth={2.2} aria-hidden="true" />;
}

export default function BehindTheStory({ movieId, imdbId = '' }) {
  const { isDark } = useTheme();
  const [story, setStory] = useState(null);
  const [resolved, setResolved] = useState(false);

  // Loaded independently so it never blocks or breaks the rest of the Movie Details page.
  // Parent keys this component by movieId so state resets cleanly on movie change.
  useEffect(() => {
    if (!movieId || !/^\d+$/.test(String(movieId))) {
      return undefined;
    }
    let cancelled = false;

    fetchMovieBehindTheStory(movieId, { imdbId })
      .then((res) => {
        if (!cancelled) {
          setStory(res.has_story ? res.story : null);
          setResolved(true);
        }
      })
      .catch((err) => {
        console.warn('Behind the Story lookup skipped:', err);
        if (!cancelled) {
          setStory(null);
          setResolved(true);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [movieId, imdbId]);

  if (!resolved || !story) {
    return null;
  }

  const headingColor = isDark ? '#ffffff' : '#333333';
  const showWikiLink = isSafeWikipediaUrl(story.wikipedia_url);
  const isKeywordOnly = story.origin === 'tmdb_keywords';

  return (
    <section
      className="section-container director-profile-section story-section"
      aria-labelledby="behind-the-story-heading"
    >
      <div className="section-header-left director-section-heading-wrap">
        <h3
          id="behind-the-story-heading"
          className="director-section-heading"
          style={{ color: headingColor }}
        >
          <span className="director-heading-accent" aria-hidden="true">|</span>
          Behind the Story
        </h3>
      </div>

      <article className="director-card story-card">
        <div className="story-badge-row">
          <span className={`story-badge is-${story.kind || 'other'}`}>
            <StoryBadgeIcon kind={story.kind} />
            <span>{story.badge}</span>
          </span>
        </div>

        {!isKeywordOnly && story.source_title && (
          <div className="story-title-group">
            <h4 className="story-source-title">{story.source_title}</h4>
            {story.author && (
              <p className="story-author">by {story.author}</p>
            )}
          </div>
        )}

        {story.description && (
          <p className="story-description">{story.description}</p>
        )}

        {(showWikiLink || story.from_wikipedia) && (
          <div className="story-footer-row">
            {showWikiLink && (
              <a
                href={story.wikipedia_url}
                target="_blank"
                rel="noopener noreferrer"
                className="story-wiki-link"
              >
                <span>Read more on Wikipedia</span>
                <ExternalLink size={13} strokeWidth={2.2} aria-hidden="true" />
              </a>
            )}
            {story.from_wikipedia && (
              <span className="story-credit">Source: Wikipedia</span>
            )}
          </div>
        )}
      </article>
    </section>
  );
}
