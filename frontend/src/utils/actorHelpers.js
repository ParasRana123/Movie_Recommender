const DEPARTMENT_LABELS = {
  acting: 'Actor',
  directing: 'Director',
  writing: 'Writer',
  production: 'Producer',
  editing: 'Editor',
  sound: 'Sound',
  camera: 'Cinematography',
  art: 'Art Department',
  'visual effects': 'Visual Effects',
  crew: 'Crew'
};

export function mapDepartmentLabel(rawDepartment) {
  if (!rawDepartment || typeof rawDepartment !== 'string') return 'Actor';
  const trimmed = rawDepartment.trim();
  if (!trimmed) return 'Actor';
  return DEPARTMENT_LABELS[trimmed.toLowerCase()] || trimmed;
}

export function getInitials(name) {
  if (!name || typeof name !== 'string') return '?';
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return '?';
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

export function isUsableImageUrl(url) {
  return Boolean(url && typeof url === 'string' && !url.includes('placeholder'));
}

export function parseNumericRating(rawRating) {
  const num = Number.parseFloat(rawRating);
  if (!Number.isFinite(num) || num <= 0) return null;
  return num;
}

export function parseReleaseYear(rawYear) {
  const year = Number.parseInt(String(rawYear || '').slice(0, 4), 10);
  if (!Number.isFinite(year) || year < 1888 || year > 2100) return null;
  return year;
}

/**
 * Computes age in years from a formatted TMDB birthday string (e.g. "Apr 04, 1965" or "1965-04-04").
 * Returns null if missing or unparseable — never invents values.
 */
export function computeAgeFromBirthday(birthdayStr) {
  if (!birthdayStr || typeof birthdayStr !== 'string') return null;
  const trimmed = birthdayStr.trim();
  if (!trimmed || trimmed.toLowerCase() === 'unknown') return null;

  const parsed = new Date(trimmed);
  if (Number.isNaN(parsed.getTime())) return null;

  const now = new Date();
  let age = now.getFullYear() - parsed.getFullYear();
  const monthDiff = now.getMonth() - parsed.getMonth();
  if (monthDiff < 0 || (monthDiff === 0 && now.getDate() < parsed.getDate())) {
    age -= 1;
  }
  if (age < 0 || age > 130) return null;
  return age;
}

/**
 * Derives truthful hero/quick-fact statistics strictly from the existing movies array.
 */
export function computeActorStats(movies = []) {
  const list = Array.isArray(movies) ? movies : [];
  const totalMovies = list.length;

  let ratingSum = 0;
  let ratingCount = 0;
  let earliestYear = null;

  for (let i = 0; i < list.length; i += 1) {
    const rating = parseNumericRating(list[i]?.rating);
    if (rating !== null) {
      ratingSum += rating;
      ratingCount += 1;
    }
    const year = parseReleaseYear(list[i]?.release_year);
    if (year !== null && (earliestYear === null || year < earliestYear)) {
      earliestYear = year;
    }
  }

  return {
    totalMovies,
    avgRating: ratingCount > 0 ? (ratingSum / ratingCount).toFixed(1) : null,
    activeSince: earliestYear
  };
}

/**
 * Returns top-rated movies sorted by rating descending (preserving original popularity order on ties).
 */
export function getTopRatedMovies(movies = [], limit = 6) {
  if (!Array.isArray(movies) || movies.length === 0) return [];
  const indexed = movies
    .map((movie, index) => ({
      movie,
      index,
      rating: parseNumericRating(movie?.rating)
    }))
    .filter((entry) => entry.movie?.title && entry.rating !== null);

  indexed.sort((a, b) => {
    if (b.rating !== a.rating) return b.rating - a.rating;
    return a.index - b.index;
  });

  return indexed.slice(0, limit).map((entry) => entry.movie);
}

/**
 * Breaks a biography into clean, short readable paragraphs without modifying its wording.
 */
export function splitBiographyIntoParagraphs(rawBio) {
  if (!rawBio || typeof rawBio !== 'string') return [];
  const cleaned = rawBio.replace(/\r\n/g, '\n').trim();
  if (!cleaned) return [];

  const existingParagraphs = cleaned
    .split(/\n\s*\n+/)
    .map((p) => p.replace(/\n+/g, ' ').trim())
    .filter(Boolean);

  const paragraphs = [];
  for (let i = 0; i < existingParagraphs.length; i += 1) {
    const block = existingParagraphs[i];
    // Split overly dense walls of text (> 360 chars) on sentence boundaries into 2-sentence chunks
    if (block.length > 360) {
      const sentences = block.match(/[^.!?]+[.!?]+(?:\s+|$)|[^.!?]+$/g) || [block];
      let chunk = '';
      let sentenceCount = 0;
      for (let j = 0; j < sentences.length; j += 1) {
        const sentence = sentences[j].trim();
        if (!sentence) continue;
        chunk = chunk ? `${chunk} ${sentence}` : sentence;
        sentenceCount += 1;
        if (sentenceCount >= 2 && chunk.length >= 180) {
          paragraphs.push(chunk);
          chunk = '';
          sentenceCount = 0;
        }
      }
      if (chunk) paragraphs.push(chunk);
    } else {
      paragraphs.push(block);
    }
  }

  return paragraphs;
}

const TMDB_DOCUMENTARY_GENRE_ID = 99;
const MIN_TOP_RATED_VOTES = 50;
const SELF_APPEARANCE_REGEX =
  /^(?:self|himself|herself|themselves)\b|\(\s*(?:self|himself|herself|themselves|archive footage)\s*\)|^as\s+(?:himself|herself|themselves)\b/i;

export function isSelfOrDocumentaryCredit(movie) {
  if (!movie) return true;
  if (Array.isArray(movie.genre_ids) && movie.genre_ids.includes(TMDB_DOCUMENTARY_GENRE_ID)) {
    return true;
  }
  const character = String(movie.character || '').trim();
  if (character && SELF_APPEARANCE_REGEX.test(character)) {
    return true;
  }
  return false;
}

function getMovieDateMeta(movie, todayIso, currentYear) {
  const rawDate = typeof movie?.release_date === 'string' ? movie.release_date.trim() : '';
  const hasFullDate = /^\d{4}-\d{2}-\d{2}$/.test(rawDate);
  const year = hasFullDate
    ? Number.parseInt(rawDate.slice(0, 4), 10)
    : parseReleaseYear(movie?.release_year);

  if (year === null) {
    return { status: 'tba', sortKey: '9999-99-99', yearLabel: 'TBA' };
  }

  const isUpcoming = hasFullDate ? rawDate > todayIso : year > currentYear;
  const sortKey = hasFullDate ? rawDate : `${String(year).padStart(4, '0')}-06-30`;

  return {
    status: isUpcoming ? 'upcoming' : 'released',
    sortKey,
    yearLabel: String(year)
  };
}

/**
 * Builds deduplicated, chronologically ordered movie acting credits for the Career Timeline.
 * Excludes "Self" appearances and documentaries.
 * Released movies appear oldest → newest, followed by unreleased ("upcoming") and undated ("tba").
 */
export function buildCareerTimelineMovies(movies = []) {
  if (!Array.isArray(movies) || movies.length === 0) return [];

  const today = new Date();
  const todayIso = today.toISOString().slice(0, 10);
  const currentYear = today.getFullYear();

  const seenIds = new Set();
  const seenTitles = new Set();
  const items = [];

  for (let i = 0; i < movies.length; i += 1) {
    const movie = movies[i];
    const title = String(movie?.title || '').trim();
    if (!title) continue;
    if (isSelfOrDocumentaryCredit(movie)) continue;

    const idKey = movie.id !== undefined && movie.id !== null ? String(movie.id) : '';
    const titleKey = title.toLowerCase();
    if ((idKey && seenIds.has(idKey)) || seenTitles.has(titleKey)) continue;
    if (idKey) seenIds.add(idKey);
    seenTitles.add(titleKey);

    const { status, sortKey, yearLabel } = getMovieDateMeta(movie, todayIso, currentYear);
    const numericRating = parseNumericRating(movie.rating);
    const hasVoteCount = movie.vote_count !== undefined && movie.vote_count !== null;
    const voteCount = hasVoteCount ? Number(movie.vote_count) : null;

    items.push({
      ...movie,
      title,
      timelineStatus: status,
      timelineSortKey: sortKey,
      timelineYearLabel: yearLabel,
      numericRating,
      voteCount
    });
  }

  const groupOrder = { released: 0, upcoming: 1, tba: 2 };
  items.sort((a, b) => {
    const groupDiff = groupOrder[a.timelineStatus] - groupOrder[b.timelineStatus];
    if (groupDiff !== 0) return groupDiff;
    if (a.timelineSortKey !== b.timelineSortKey) {
      return a.timelineSortKey.localeCompare(b.timelineSortKey);
    }
    return a.title.localeCompare(b.title);
  });

  return items;
}

/**
 * Filters timeline movies for "Top Rated": released movies with rating >= 7.0
 * and enough votes (when vote_count is provided), keeping chronological year order.
 */
export function filterTopRatedTimelineMovies(timelineMovies = []) {
  return timelineMovies.filter((movie) => {
    if (movie.timelineStatus !== 'released') return false;
    if (movie.numericRating === null || movie.numericRating < 7.0) return false;
    if (movie.voteCount !== null && movie.voteCount < MIN_TOP_RATED_VOTES) return false;
    return true;
  });
}
