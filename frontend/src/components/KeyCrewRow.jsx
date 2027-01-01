import React, { useState } from 'react';
import { getInitials } from '../utils/actorHelpers';

/**
 * Non-clickable compact Key Crew column item: 40px circular TMDB photo
 * (or initials fallback), lead name (max 2 lines) with optional "+N",
 * and small role label below.
 * Kept non-clickable because the existing /actor/:id route only loads cast credits.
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
            decoding="async"
            onError={() => setFailedUrl(profileUrl)}
          />
        ) : (
          <span className="ts-crew-initials">{getInitials(name)}</span>
        )}
      </div>

      <div className="ts-crew-meta">
        <span className="ts-crew-name">
          {name}
          {extraCount > 0 && (
            <span className="ts-crew-extra"> +{extraCount}</span>
          )}
        </span>
        <span className="director-subsection-label ts-crew-role">{role}</span>
      </div>
    </div>
  );
}
