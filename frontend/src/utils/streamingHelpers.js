export function extractYouTubeId(rawUrl) {
  if (!rawUrl || typeof rawUrl !== 'string' || rawUrl === 'None') return '';
  const trimmed = rawUrl.trim();
  const embedMatch = trimmed.match(/youtube(?:-nocookie)?\.com\/embed\/([A-Za-z0-9_-]{6,})/);
  if (embedMatch) return embedMatch[1];
  const watchMatch = trimmed.match(/[?&]v=([A-Za-z0-9_-]{6,})/);
  if (watchMatch) return watchMatch[1];
  const shortMatch = trimmed.match(/youtu\.be\/([A-Za-z0-9_-]{6,})/);
  if (shortMatch) return shortMatch[1];
  return '';
}

export function buildYouTubeEmbedUrl(videoId) {
  const params = new URLSearchParams({
    autoplay: '1',
    rel: '0',
    modestbranding: '1',
    playsinline: '1'
  });
  return `https://www.youtube-nocookie.com/embed/${encodeURIComponent(videoId)}?${params.toString()}`;
}

export function parseCurrencyAmount(rawValue) {
  if (rawValue === null || rawValue === undefined) return null;
  const cleaned = String(rawValue).replace(/[^0-9.]/g, '');
  if (!cleaned) return null;
  const num = Number.parseFloat(cleaned);
  if (!Number.isFinite(num) || num <= 0) return null;
  return num;
}

export function formatShortCurrency(amount) {
  if (!Number.isFinite(amount) || amount <= 0) return '';
  if (amount >= 1_000_000_000) {
    const billions = amount / 1_000_000_000;
    return `$${billions >= 10 ? billions.toFixed(0) : Number(billions.toFixed(1))}B`;
  }
  if (amount >= 1_000_000) {
    const millions = amount / 1_000_000;
    return `$${millions >= 10 ? millions.toFixed(0) : Number(millions.toFixed(1))}M`;
  }
  if (amount >= 1_000) {
    const thousands = amount / 1_000;
    return `$${thousands >= 10 ? thousands.toFixed(0) : Number(thousands.toFixed(1))}K`;
  }
  return `$${Math.round(amount)}`;
}

export function formatLanguageName(rawCode) {
  if (!rawCode || typeof rawCode !== 'string') return '';
  const trimmed = rawCode.trim();
  if (!trimmed || trimmed.toLowerCase() === 'n/a' || trimmed.toLowerCase() === 'unknown') {
    return '';
  }
  // If backend already passed a full name (>3 chars), keep it
  if (trimmed.length > 3) return trimmed;
  try {
    const displayNames = new Intl.DisplayNames(['en'], { type: 'language' });
    const resolved = displayNames.of(trimmed.toLowerCase());
    if (resolved && resolved.toLowerCase() !== trimmed.toLowerCase()) {
      return resolved;
    }
  } catch {
    // Fallback cleanly if Intl.DisplayNames is unavailable
  }
  return trimmed.toUpperCase();
}

const PROVIDER_VARIANT_SUFFIX_RE =
  /\s+(?:standard with ads|basic with ads|free with ads|with ads|amazon channel|apple tv channel|roku premium channel|youtube channel|channels?|ad[- ]free|no ads)$/i;

function normalizeProviderKey(rawName) {
  let name = String(rawName || '').trim().replace(/\s+/g, ' ');
  let prev = '';
  while (name !== prev) {
    prev = name;
    name = name.replace(PROVIDER_VARIANT_SUFFIX_RE, '').trim();
  }
  return name.toLowerCase();
}

/**
 * Normalizes and deduplicates streaming service variants (e.g.
 * "Amazon Prime Video" and "Amazon Prime Video with Ads" -> "Amazon Prime Video").
 * Prefers the cleanest/shortest base name.
 */
export function normalizeStreamingProviders(rawList = [], movieTitle = '') {
  if (!Array.isArray(rawList) || rawList.length === 0) return [];

  const getRedirectUrl = (provName, fallbackLink) => {
    const p = (provName || '').toLowerCase().trim();
    const encoded = encodeURIComponent((movieTitle || '').trim());
    if (p.includes('netflix')) return `https://www.netflix.com/search?q=${encoded}`;
    if (p.includes('prime') || p.includes('amazon')) return `https://www.primevideo.com/search/ref=atv_nb_sr?phrase=${encoded}`;
    if (p.includes('disney') || p.includes('hotstar')) return `https://www.hotstar.com/in/search?q=${encoded}`;
    if (p.includes('apple') || p.includes('itunes')) return `https://tv.apple.com/search?term=${encoded}`;
    if (p.includes('hulu')) return `https://www.hulu.com/search?q=${encoded}`;
    if (p.includes('max') || p.includes('hbo')) return `https://www.max.com/search?q=${encoded}`;
    if (p.includes('jio')) return `https://www.jiocinema.com/search/${encoded}`;
    if (p.includes('zee')) return `https://www.zee5.com/search?q=${encoded}`;
    if (p.includes('sony')) return `https://www.sonyliv.com/search?query=${encoded}`;
    return fallbackLink || `https://www.google.com/search?q=watch+${encoded}+on+${encodeURIComponent(provName || '')}`;
  };

  const merged = new Map();

  for (let i = 0; i < rawList.length; i += 1) {
    const rawProv = rawList[i];
    const provName = String(
      Array.isArray(rawProv) ? rawProv[0] : (rawProv?.provider_name || '')
    ).trim();
    const logoUrl = String(
      Array.isArray(rawProv) ? rawProv[1] : (rawProv?.logo_path || '')
    ).trim();
    const watchUrl = String(
      Array.isArray(rawProv) ? rawProv[2] : (rawProv?.watch_url || '')
    ).trim();

    if (!provName || !logoUrl) continue;

    const baseKey = normalizeProviderKey(provName);
    if (!baseKey) continue;

    const entry = {
      key: baseKey,
      name: provName,
      logo: logoUrl,
      url: getRedirectUrl(provName, watchUrl)
    };

    const existing = merged.get(baseKey);
    if (!existing) {
      merged.set(baseKey, entry);
    } else if (provName.length < existing.name.length) {
      // Keep the cleaner base variant name (e.g., "Amazon Prime Video" over "... with Ads")
      merged.set(baseKey, entry);
    }
  }

  return Array.from(merged.values());
}
