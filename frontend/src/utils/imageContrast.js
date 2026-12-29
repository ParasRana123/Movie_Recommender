/**
 * Computes lightweight pixel-level luminance & color signatures on TMDB w300
 * thumbnails so the hero's left foreground still visually contrasts against
 * the right-side hero backdrop (dark right -> bright/warm left, and vice versa).
 *
 * Uses TMDB's CORS-enabled image CDN (`Access-Control-Allow-Origin: *`).
 */

const SAMPLE_W = 24;
const SAMPLE_H = 16;

function toSmallTmdbUrl(url) {
  if (!url || typeof url !== 'string') return '';
  return url.replace(/\/t\/p\/(original|w1280|w780|w500|w342)\//, '/t/p/w300/');
}

function getFilename(url) {
  if (!url || typeof url !== 'string') return '';
  const clean = url.split('?')[0].split('#')[0];
  return clean.slice(clean.lastIndexOf('/') + 1).toLowerCase();
}

function analyzeImage(url) {
  const sampleUrl = toSmallTmdbUrl(url);
  if (!sampleUrl) return Promise.reject(new Error('Invalid URL'));

  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.decoding = 'async';

    const timer = setTimeout(() => {
      reject(new Error('Image analysis timed out'));
    }, 3500);

    img.onload = () => {
      clearTimeout(timer);
      try {
        const canvas = document.createElement('canvas');
        canvas.width = SAMPLE_W;
        canvas.height = SAMPLE_H;
        const ctx = canvas.getContext('2d', { willReadFrequently: true });
        if (!ctx) {
          reject(new Error('Canvas context unavailable'));
          return;
        }
        ctx.drawImage(img, 0, 0, SAMPLE_W, SAMPLE_H);
        const { data } = ctx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);

        const count = SAMPLE_W * SAMPLE_H;
        const pixels = new Float32Array(count * 3);
        let sumR = 0;
        let sumG = 0;
        let sumB = 0;
        let sumY = 0;

        for (let i = 0; i < count; i += 1) {
          const r = data[i * 4];
          const g = data[i * 4 + 1];
          const b = data[i * 4 + 2];
          pixels[i * 3] = r;
          pixels[i * 3 + 1] = g;
          pixels[i * 3 + 2] = b;
          sumR += r;
          sumG += g;
          sumB += b;
          sumY += 0.2126 * r + 0.7152 * g + 0.0722 * b;
        }

        resolve({
          meanR: sumR / count,
          meanG: sumG / count,
          meanB: sumB / count,
          luminance: sumY / count, // 0 (black) -> 255 (white)
          pixels,
        });
      } catch (err) {
        reject(err);
      }
    };

    img.onerror = () => {
      clearTimeout(timer);
      reject(new Error('Failed to load sample image'));
    };

    img.src = sampleUrl;
  });
}

function scoreContrast(heroSig, candSig, isTextless) {
  const brightnessDiff = Math.abs(candSig.luminance - heroSig.luminance) / 255;

  const dr = candSig.meanR - heroSig.meanR;
  const dg = candSig.meanG - heroSig.meanG;
  const db = candSig.meanB - heroSig.meanB;
  const colorDiff = Math.sqrt(dr * dr + dg * dg + db * db) / 441.673;

  // Detect near-duplicate crops / variants of the exact same artwork
  const pixelCount = SAMPLE_W * SAMPLE_H;
  let diffSum = 0;
  for (let i = 0; i < pixelCount; i += 1) {
    const idx = i * 3;
    diffSum +=
      Math.abs(candSig.pixels[idx] - heroSig.pixels[idx]) +
      Math.abs(candSig.pixels[idx + 1] - heroSig.pixels[idx + 1]) +
      Math.abs(candSig.pixels[idx + 2] - heroSig.pixels[idx + 2]);
  }
  const pixelDiff = diffSum / (pixelCount * 3 * 255);

  // Actively push opposite brightness (dark right -> lighter left, light right -> darker left)
  let oppositeToneBonus = 0;
  if (heroSig.luminance < 115 && candSig.luminance > heroSig.luminance + 25) {
    oppositeToneBonus = Math.min(0.35, (candSig.luminance - heroSig.luminance) / 220);
  } else if (heroSig.luminance >= 115 && candSig.luminance < heroSig.luminance - 25) {
    oppositeToneBonus = Math.min(0.35, (heroSig.luminance - candSig.luminance) / 220);
  }

  let score =
    0.45 * brightnessDiff +
    0.28 * colorDiff +
    0.27 * pixelDiff +
    oppositeToneBonus +
    (isTextless ? 0.1 : 0);

  // Heavily penalize near-identical frames / alternate crops of the same key art
  if (pixelDiff < 0.14) {
    score -= 0.5;
  }

  return score;
}

/**
 * Selects the backdrop still with the strongest brightness & color contrast
 * relative to `heroBackdropUrl`. Always excludes the hero backdrop and poster.
 */
export async function pickContrastingHeroStill({
  backdrops = [],
  heroBackdropUrl = '',
  posterUrl = '',
}) {
  const heroFile = getFilename(heroBackdropUrl);
  const posterFile = getFilename(posterUrl);

  const distinct = backdrops.filter((img) => {
    const fp = getFilename(img?.file_path);
    return fp && fp !== heroFile && fp !== posterFile;
  });

  if (!distinct.length) return null;

  // Prefer textless scene stills first, keep top candidates from both pools
  const textless = distinct.filter((img) => !img?.iso_639_1);
  const labeled = distinct.filter((img) => Boolean(img?.iso_639_1));
  const candidatePool = [...textless.slice(0, 10), ...labeled.slice(0, 4)].slice(0, 12);

  // Fallback pick if canvas/CORS fails: prefer a later textless scene rather than index 0
  const fallbackCandidate =
    textless.length > 2 ? textless[Math.floor(textless.length / 2)] : (textless[0] || distinct[0]);

  try {
    const heroSig = await analyzeImage(heroBackdropUrl || posterUrl);
    const settled = await Promise.allSettled(
      candidatePool.map(async (item) => {
        const sig = await analyzeImage(item.thumbnail || item.full);
        return {
          item,
          score: scoreContrast(heroSig, sig, !item?.iso_639_1),
        };
      })
    );

    let best = null;
    for (const res of settled) {
      if (res.status === 'fulfilled') {
        if (!best || res.value.score > best.score) {
          best = res.value;
        }
      }
    }

    return best ? best.item : fallbackCandidate;
  } catch {
    return fallbackCandidate;
  }
}
