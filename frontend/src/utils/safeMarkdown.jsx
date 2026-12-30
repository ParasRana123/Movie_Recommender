import React from 'react';

const MAX_MARKDOWN_DEPTH = 6;

const isSafeUrl = (raw) => {
  if (!raw || typeof raw !== 'string') return false;
  try {
    const parsed = new URL(raw);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
};

// Source pattern only — always instantiate a fresh RegExp per recursive call
// so `lastIndex` is NEVER shared across nested calls.
// Links, inline code, and bare URLs come first so underscores inside URLs or
// code spans are never interpreted as italic/bold markdown.
const INLINE_TOKEN_SOURCE =
  '(\\[([^\\]]+)\\]\\((https?:\\/\\/[^\\s)]+)\\)|`([^`\\n]+)`|(https?:\\/\\/[^\\s<>"\')\\]]+)|\\*\\*([^*\\n]+)\\*\\*|__([^_\\n]+)__|~~([^~\\n]+)~~|(?<![A-Za-z0-9\\\\])\\*([^*\\n]+)\\*(?![A-Za-z0-9])|(?<![A-Za-z0-9\\\\])_([^_\\n]+)_(?![A-Za-z0-9]))';

function parseInlineMarkdown(text, keyPrefix = 'md', depth = 0) {
  if (!text) return null;
  if (depth >= MAX_MARKDOWN_DEPTH) return text;

  const regex = new RegExp(INLINE_TOKEN_SOURCE, 'g');
  const nodes = [];
  let lastIndex = 0;
  let tokenIndex = 0;

  let match = regex.exec(text);

  while (match !== null) {
    // Guarantee forward progress against any pathological regex edge case
    if (match[0].length === 0) {
      regex.lastIndex = match.index + 1;
      match = regex.exec(text);
      continue;
    }

    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }

    const key = `${keyPrefix}-${tokenIndex}`;
    tokenIndex += 1;

    const [
      fullMatch,
      ,
      linkLabel,
      linkHref,
      codeText,
      bareUrl,
      boldStar,
      boldUnder,
      strikeText,
      italicStar,
      italicUnder
    ] = match;

    if (linkLabel && linkHref) {
      if (isSafeUrl(linkHref)) {
        nodes.push(
          <a
            key={key}
            href={linkHref}
            target="_blank"
            rel="noopener noreferrer"
            className="review-md-link"
          >
            {parseInlineMarkdown(linkLabel, key, depth + 1)}
          </a>
        );
      } else {
        nodes.push(fullMatch);
      }
    } else if (codeText !== undefined) {
      nodes.push(
        <code key={key} className="review-md-code">
          {codeText}
        </code>
      );
    } else if (bareUrl) {
      let cleanUrl = bareUrl;
      let trailing = '';
      while (cleanUrl.length > 0 && /[.,!?;:]/.test(cleanUrl[cleanUrl.length - 1])) {
        trailing = cleanUrl[cleanUrl.length - 1] + trailing;
        cleanUrl = cleanUrl.slice(0, -1);
      }
      if (isSafeUrl(cleanUrl)) {
        nodes.push(
          <a
            key={key}
            href={cleanUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="review-md-link"
          >
            {cleanUrl}
          </a>
        );
        if (trailing) nodes.push(trailing);
      } else {
        nodes.push(fullMatch);
      }
    } else if (boldStar !== undefined) {
      nodes.push(<strong key={key}>{parseInlineMarkdown(boldStar, key, depth + 1)}</strong>);
    } else if (boldUnder !== undefined) {
      nodes.push(<strong key={key}>{parseInlineMarkdown(boldUnder, key, depth + 1)}</strong>);
    } else if (strikeText !== undefined) {
      nodes.push(<del key={key}>{parseInlineMarkdown(strikeText, key, depth + 1)}</del>);
    } else if (italicStar !== undefined) {
      nodes.push(<em key={key}>{parseInlineMarkdown(italicStar, key, depth + 1)}</em>);
    } else if (italicUnder !== undefined) {
      nodes.push(<em key={key}>{parseInlineMarkdown(italicUnder, key, depth + 1)}</em>);
    } else {
      nodes.push(fullMatch);
    }

    lastIndex = match.index + fullMatch.length;
    regex.lastIndex = lastIndex;
    match = regex.exec(text);
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

/**
 * Safely renders review text supporting common inline Markdown without raw HTML.
 * Raw HTML tags are rendered strictly as escaped text nodes by React.
 * Pass `{ collapseBlankLines: true }` for clamped previews so "…" never sits alone on an empty line.
 */
export function renderSafeMarkdown(rawText, { collapseBlankLines = false } = {}) {
  if (!rawText || typeof rawText !== 'string') return null;

  let normalized = rawText.replace(/\r\n/g, '\n');
  if (collapseBlankLines) {
    normalized = normalized
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean)
      .join('\n');
  }
  const lines = normalized.split('\n');
  const elements = [];

  lines.forEach((line, lineIdx) => {
    if (lineIdx > 0) {
      elements.push(<br key={`br-${lineIdx}`} />);
    }
    const trimmedStart = line.trimStart();
    if (trimmedStart.startsWith('> ')) {
      elements.push(
        <span key={`q-${lineIdx}`} className="review-md-quote">
          {parseInlineMarkdown(trimmedStart.slice(2), `q-${lineIdx}`, 0)}
        </span>
      );
    } else {
      elements.push(
        <React.Fragment key={`l-${lineIdx}`}>
          {parseInlineMarkdown(line, `l-${lineIdx}`, 0)}
        </React.Fragment>
      );
    }
  });

  return elements;
}
