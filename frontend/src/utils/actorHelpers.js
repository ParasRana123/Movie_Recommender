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
