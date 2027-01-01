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
 * Prefers the cleanest/shortest base name and uses only the provided TMDB watch link
 * (never invents platform search URLs).
 */
export function normalizeStreamingProviders(rawList = [], countryWatchLink = '') {
  if (!Array.isArray(rawList) || rawList.length === 0) return [];

  const merged = new Map();
  const sharedLink = String(countryWatchLink || '').trim();

  for (let i = 0; i < rawList.length; i += 1) {
    const rawProv = rawList[i];
    const provName = String(
      Array.isArray(rawProv) ? rawProv[0] : (rawProv?.provider_name || '')
    ).trim();
    const logoUrl = String(
      Array.isArray(rawProv) ? rawProv[1] : (rawProv?.logo_path || '')
    ).trim();
    const entryLink = String(
      Array.isArray(rawProv) ? rawProv[2] : (rawProv?.watch_url || '')
    ).trim();

    if (!provName || !logoUrl) continue;

    const baseKey = normalizeProviderKey(provName);
    if (!baseKey) continue;

    const resolvedUrl = sharedLink || entryLink || '';
    const entry = {
      key: baseKey,
      name: provName,
      logo: logoUrl,
      url: resolvedUrl
    };

    const existing = merged.get(baseKey);
    if (!existing) {
      merged.set(baseKey, entry);
    } else {
      const preferredName = provName.length < existing.name.length ? provName : existing.name;
      const preferredLogo = provName.length < existing.name.length ? logoUrl : existing.logo;
      const preferredUrl = existing.url || resolvedUrl;
      merged.set(baseKey, {
        key: baseKey,
        name: preferredName,
        logo: preferredLogo,
        url: preferredUrl
      });
    }
  }

  return Array.from(merged.values());
}

/**
 * Builds Stream / Rent / Buy tabs strictly for India using TMDB watch_providers_in.
 * Only tabs with at least one provider are returned.
 * Falls back to legacy streaming_availability only if watch_providers_in is absent.
 */
export function buildIndiaWatchTabs(watchProvidersIn, legacyFallback = []) {
  if (watchProvidersIn && typeof watchProvidersIn === 'object') {
    const countryLink = String(watchProvidersIn.link || '').trim();
    const definitions = [
      { id: 'stream', label: 'Stream', badgeLabel: 'Subscription', raw: watchProvidersIn.flatrate },
      { id: 'rent', label: 'Rent', badgeLabel: 'Rent', raw: watchProvidersIn.rent },
      { id: 'buy', label: 'Buy', badgeLabel: 'Buy', raw: watchProvidersIn.buy }
    ];

    return definitions
      .map((def) => ({
        id: def.id,
        label: def.label,
        badgeLabel: def.badgeLabel,
        providers: normalizeStreamingProviders(def.raw, countryLink)
      }))
      .filter((tab) => tab.providers.length > 0);
  }

  // Compatibility fallback only when an older backend response omits watch_providers_in
  const fallbackProviders = normalizeStreamingProviders(legacyFallback, '');
  if (fallbackProviders.length === 0) return [];
  return [
    {
      id: 'stream',
      label: 'Stream',
      badgeLabel: 'Subscription',
      providers: fallbackProviders
    }
  ];
}

/**
 * Extracts visible Key Crew rows (Writer, Music, Cinematography), omitting missing roles.
 * Supports structured TMDB role objects ({ name, profile_path, extra_count, all_names })
 * as well as legacy comma-separated strings.
 */
export function formatKeyCrew(keyCrew) {
  if (!keyCrew || typeof keyCrew !== 'object') return [];

  const normalizeEntry = (roleLabel, raw) => {
    if (!raw) return null;

    if (typeof raw === 'object') {
      const name = String(raw.name || '').trim();
      if (!name) return null;
      const profilePath = String(raw.profile_path || '').trim();
      const profileUrl = profilePath
        ? (profilePath.startsWith('http')
          ? profilePath
          : `https://image.tmdb.org/t/p/w185${profilePath}`)
        : '';
      const allNames = Array.isArray(raw.all_names)
        ? raw.all_names.map((n) => String(n || '').trim()).filter(Boolean)
        : [name];
      const extraCount = Number.isFinite(Number(raw.extra_count))
        ? Math.max(0, Number(raw.extra_count))
        : Math.max(0, allNames.length - 1);

      return {
        role: roleLabel,
        name,
        profileUrl,
        extraCount,
        titleText: allNames.join(', ')
      };
    }

    const parts = String(raw)
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    if (parts.length === 0) return null;

    return {
      role: roleLabel,
      name: parts[0],
      profileUrl: '',
      extraCount: Math.max(0, parts.length - 1),
      titleText: parts.join(', ')
    };
  };

  return [
    normalizeEntry('Writer', keyCrew.writer),
    normalizeEntry('Music', keyCrew.music),
    normalizeEntry('Cinematography', keyCrew.cinematography)
  ].filter(Boolean);
}
