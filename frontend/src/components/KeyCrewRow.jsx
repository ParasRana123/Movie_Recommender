import React, { useState } from 'react';
import { getInitials } from '../utils/actorHelpers';

/**
 * Non-clickable compact Key Crew row: 36px circular TMDB photo (or initials fallback),
 * lead name with optional "+N" indicator, and role label below.
 * Kept non-clickable because the existing /actor/:id route only loads cast (acting) credits.
 */
export default function KeyCrewRow({ role, name, profileUrl = '', extraCount = 0, titleText = '' }) {
  const [failedUrl, setFailedUrl] = useState('');
  const showPhoto = Boolean(profileUrl && failedUrl !== profileUrl);
  const fullTitle = titleText || name;

  return (
    <div className="ts-crew-row" title={fullTitle}>
      <div className="ts-crew-avatar" aria-hidden="true">
        {showPhoto ? (
          <img
            src={profileUrl}
            alt=""
            className="ts-crew-avatar-img"
            loading="lazy"
            decoding="async"
            onError={() => setFailedUrl(profileUrl)}
          />
        ) : (
          <span className="ts-crew-initials">{getInitials(name)}</span>
        )}
      </div>

      <div className="ts-crew-meta">
        <div className="ts-crew-name-line">
          <span className="ts-crew-name">{name}</span>
          {extraCount > 0 && (
            <span className="ts-crew-extra">+{extraCount}</span>
          )}
        </div>
        <span className="director-subsection-label ts-crew-role">{role}</span>
      </div>
    </div>
  );
}
