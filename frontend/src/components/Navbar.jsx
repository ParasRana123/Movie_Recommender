import React, { useState, useEffect, useRef } from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { SignedIn, SignedOut, SignInButton, SignUpButton, UserButton } from '@clerk/clerk-react';
import {
  ArrowRight,
  Bookmark,
  Home,
  LayoutGrid,
  Moon,
  Search,
  Sun,
  X
} from 'lucide-react';
import localSuggestions from '../data/suggestions.json';
import { fetchSuggestions } from '../api/movieApi';
import { useTheme } from '../context/ThemeContext';

const escapeRegex = (str) => str.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

export default function Navbar({ onSearchMovie, onHomeClick, initialQuery = '' }) {
  const [query, setQuery] = useState(initialQuery);
  const [films, setFilms] = useState(localSuggestions || []);
  const [filteredSuggestions, setFilteredSuggestions] = useState([]);
  const [showDropdown, setShowDropdown] = useState(false);
  const [selectedIndex, setSelectedIndex] = useState(-1);
  const [showMobileSearch, setShowMobileSearch] = useState(false);

  const { toggleTheme, isDark } = useTheme();
  const navigate = useNavigate();
  const location = useLocation();
  const searchContainerRef = useRef(null);
  const mobileSearchRef = useRef(null);
  const mobileInputRef = useRef(null);
  const isSelectingRef = useRef(false);

  const isHomeActive = location.pathname === '/';
  const isWatchlistActive = location.pathname.startsWith('/watchlist');
  const isGenresActive = location.pathname.startsWith('/genres');

  useEffect(() => {
    if (initialQuery) {
      setQuery(initialQuery);
    }
  }, [initialQuery]);

  useEffect(() => {
    let mounted = true;
    fetchSuggestions()
      .then((data) => {
        if (mounted && Array.isArray(data) && data.length > 0) {
          setFilms(data);
        }
      })
      .catch(() => {});
    return () => {
      mounted = false;
    };
  }, []);

  // Autofocus mobile input when opened
  useEffect(() => {
    if (showMobileSearch && mobileInputRef.current) {
      const timer = setTimeout(() => {
        mobileInputRef.current?.focus();
      }, 80);
      return () => clearTimeout(timer);
    }
    return undefined;
  }, [showMobileSearch]);

  const computeSuggestions = (val) => {
    const trimmed = val.trim().toLowerCase();
    if (trimmed.length < 2) {
      setFilteredSuggestions([]);
      setShowDropdown(false);
      return;
    }

    const startsWithMatches = [];
    const containsMatches = [];

    for (let i = 0; i < films.length; i++) {
      const title = films[i];
      const lower = title.toLowerCase();
      if (lower.startsWith(trimmed)) {
        startsWithMatches.push(title);
        if (startsWithMatches.length >= 10) break;
      } else if (lower.includes(trimmed)) {
        containsMatches.push(title);
      }
    }

    const combined = [...startsWithMatches, ...containsMatches].slice(0, 10);
    setFilteredSuggestions(combined);
    setShowDropdown(combined.length > 0);
    setSelectedIndex(-1);
  };

  // Compute live search suggestions on typing
  const handleInputChange = (e) => {
    const val = e.target.value;
    setQuery(val);
    isSelectingRef.current = false;
    computeSuggestions(val);
  };

  const handleClearQuery = () => {
    setQuery('');
    setFilteredSuggestions([]);
    setShowDropdown(false);
    setSelectedIndex(-1);
  };

  useEffect(() => {
    function handleClickOutside(event) {
      const clickedDesktop = searchContainerRef.current?.contains(event.target);
      const clickedMobile = mobileSearchRef.current?.contains(event.target);
      if (!clickedDesktop && !clickedMobile) {
        setShowDropdown(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const handleSelect = (selectedTitle) => {
    isSelectingRef.current = true;
    setQuery(selectedTitle);
    setShowDropdown(false);
    setFilteredSuggestions([]);
    setShowMobileSearch(false);

    if (onSearchMovie) {
      onSearchMovie(selectedTitle);
    } else {
      navigate(`/movie/${encodeURIComponent(selectedTitle)}`);
    }
  };

  const handleKeyDown = (e) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setSelectedIndex((prev) => (prev < filteredSuggestions.length - 1 ? prev + 1 : prev));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSelectedIndex((prev) => (prev > 0 ? prev - 1 : -1));
    } else if (e.key === 'Enter') {
      e.preventDefault();
      if (selectedIndex >= 0 && filteredSuggestions[selectedIndex]) {
        handleSelect(filteredSuggestions[selectedIndex]);
      } else if (query.trim()) {
        handleSelect(query.trim());
      }
    } else if (e.key === 'Escape') {
      setShowDropdown(false);
      setShowMobileSearch(false);
    }
  };

  const handleSubmit = (e) => {
    if (e) e.preventDefault();
    if (query.trim()) {
      handleSelect(query.trim());
    }
  };

  const renderHighlighted = (text, highlight) => {
    const clean = highlight.trim();
    if (!clean) return text;
    const regex = new RegExp(`(${escapeRegex(clean)})`, 'gi');
    const parts = text.split(regex);
    return (
      <span>
        {parts.map((part, i) =>
          part.toLowerCase() === clean.toLowerCase() ? (
            <mark key={i}>{part}</mark>
          ) : (
            part
          )
        )}
      </span>
    );
  };

  return (
    <>
      {/* GitHub Corner (Desktop only) */}
      <a
        href="https://github.com/ParasRana123/Movie-Recommender-with-Sentiment-Analysis"
        className="github-corner desktop-only"
        title="View source on GitHub"
      >
        <svg
          data-toggle="tooltip"
          data-placement="left"
          width="80"
          height="80"
          viewBox="0 0 250 250"
          style={{
            fill: '#e50914',
            color: '#fff',
            position: 'fixed',
            zIndex: 100,
            top: 0,
            border: 0,
            right: 0
          }}
          aria-hidden="true"
        >
          <path d="M0,0 L115,115 L130,115 L142,142 L250,250 L250,0 Z"></path>
          <path
            d="M128.3,109.0 C113.8,99.7 119.0,89.6 119.0,89.6 C122.0,82.7 120.5,78.6 120.5,78.6 C119.2,72.0 123.4,76.3 123.4,76.3 C127.3,80.9 125.5,87.3 125.5,87.3 C122.9,97.6 130.6,101.9 134.4,103.2"
            fill="currentColor"
            style={{ transformOrigin: '130px 106px' }}
            className="octo-arm"
          ></path>
          <path
            d="M115.0,115.0 C114.9,115.1 118.7,116.5 119.8,115.4 L133.7,101.6 C136.9,99.2 139.9,98.4 142.2,98.6 C133.8,88.0 127.5,74.4 143.8,58.0 C148.5,53.4 154.0,51.2 159.7,51.0 C160.3,49.4 163.2,43.6 171.4,40.1 C171.4,40.1 176.1,42.5 178.8,56.2 C183.1,58.6 187.2,61.8 190.9,65.4 C194.5,69.0 197.7,73.2 200.1,77.6 C213.8,80.2 216.3,84.9 216.3,84.9 C212.7,93.1 206.9,96.0 205.4,96.6 C205.1,102.4 203.0,107.8 198.3,112.5 C181.9,128.9 168.3,122.5 157.7,114.1 C157.9,116.9 156.7,120.9 152.7,124.9 L141.0,136.5 C139.8,137.7 141.6,141.9 141.8,141.8 Z"
            fill="currentColor"
            className="octo-body"
          ></path>
        </svg>
      </a>

      {/* Editorial Sticky Top Navbar */}
      <nav className="app-navbar" aria-label="Primary navigation">
        <div className="app-navbar-inner">
          {/* Left: Primary Navigation Links */}
          <div className="nav-left-section">
            <button
              type="button"
              className={`nav-link-item home-nav ${isHomeActive ? 'is-active' : ''}`}
              onClick={() => {
                if (onHomeClick) onHomeClick();
                navigate('/');
              }}
              aria-current={isHomeActive ? 'page' : undefined}
              aria-label="Home"
              title="Home"
            >
              <Home size={16} strokeWidth={1.9} aria-hidden="true" />
              <span>Home</span>
            </button>

            <button
              type="button"
              className={`nav-link-item watchlist ${isWatchlistActive ? 'is-active' : ''}`}
              onClick={() => navigate('/watchlist')}
              aria-current={isWatchlistActive ? 'page' : undefined}
              aria-label="Watchlist"
              title="Watchlist"
            >
              <Bookmark size={16} strokeWidth={1.9} aria-hidden="true" />
              <span>Watchlist</span>
            </button>

            <button
              type="button"
              className={`nav-link-item genres ${isGenresActive ? 'is-active' : ''}`}
              onClick={() => navigate('/genres')}
              aria-current={isGenresActive ? 'page' : undefined}
              aria-label="Genre-Wise"
              title="Genre-Wise"
            >
              <LayoutGrid size={16} strokeWidth={1.9} aria-hidden="true" />
              <span>Genre-Wise</span>
            </button>
          </div>

          {/* Center: Integrated Editorial Search Pill (Desktop) */}
          <form
            className="app-navbar-search desktop-search-group"
            ref={searchContainerRef}
            onSubmit={handleSubmit}
            role="search"
          >
            <div className="app-navbar-search-box">
              <Search size={16} strokeWidth={2} className="app-navbar-search-icon" aria-hidden="true" />
              <input
                type="text"
                name="movie"
                className="app-navbar-search-input"
                id="autoComplete"
                autoComplete="off"
                placeholder="Search movies..."
                aria-label="Search movies"
                value={query}
                onChange={handleInputChange}
                onKeyDown={handleKeyDown}
                onFocus={() => {
                  if (!isSelectingRef.current && filteredSuggestions.length > 0) {
                    setShowDropdown(true);
                  }
                }}
              />
              {query && (
                <button
                  type="button"
                  className="app-navbar-clear-btn"
                  onClick={handleClearQuery}
                  aria-label="Clear search"
                  title="Clear"
                >
                  <X size={14} strokeWidth={2.2} aria-hidden="true" />
                </button>
              )}
              <button
                type="submit"
                className={`app-navbar-submit-btn ${query.trim() ? 'is-ready' : ''}`}
                disabled={!query.trim()}
                aria-label="Search"
                title="Search"
              >
                <ArrowRight size={15} strokeWidth={2.3} aria-hidden="true" />
              </button>
            </div>

            {showDropdown && filteredSuggestions.length > 0 && (
              <ul id="movie_list" className="app-navbar-dropdown" role="listbox">
                {filteredSuggestions.map((title, idx) => (
                  <li
                    key={title}
                    role="option"
                    aria-selected={idx === selectedIndex}
                    className={idx === selectedIndex ? 'selected' : ''}
                    onClick={() => handleSelect(title)}
                    onMouseEnter={() => setSelectedIndex(idx)}
                  >
                    <Search size={13} strokeWidth={2} className="dropdown-item-icon" aria-hidden="true" />
                    <span className="dropdown-item-text">{renderHighlighted(title, query)}</span>
                  </li>
                ))}
              </ul>
            )}
          </form>

          {/* Right: Mobile Search, Theme Toggle & Auth Controls */}
          <div className="nav-right-section">
            <button
              type="button"
              className="mobile-search-btn nav-icon-btn"
              onClick={() => setShowMobileSearch(true)}
              title="Search Movies"
              aria-label="Search Movies"
            >
              <Search size={18} strokeWidth={2} aria-hidden="true" />
            </button>

            <button
              type="button"
              className="theme-toggle-btn nav-icon-btn"
              onClick={toggleTheme}
              title={`Switch to ${isDark ? 'Light' : 'Dark'} Mode`}
              aria-label={`Switch to ${isDark ? 'Light' : 'Dark'} Mode`}
            >
              {isDark ? (
                <Sun size={18} strokeWidth={2} aria-hidden="true" />
              ) : (
                <Moon size={18} strokeWidth={2} aria-hidden="true" />
              )}
            </button>

            <span className="nav-divider desktop-separator" aria-hidden="true" />

            <div className="auth-nav-container">
              <SignedOut>
                <div className="auth-btn-group">
                  <SignInButton mode="modal">
                    <button type="button" className="auth-btn-signin">
                      Sign In
                    </button>
                  </SignInButton>
                  <SignUpButton mode="modal">
                    <button type="button" className="auth-btn-signup">
                      Sign Up
                    </button>
                  </SignUpButton>
                </div>
              </SignedOut>

              <SignedIn>
                <div className="auth-user-wrap">
                  <UserButton
                    afterSignOutUrl="/"
                    appearance={{
                      elements: {
                        avatarBox: {
                          width: '32px',
                          height: '32px',
                          border: '1.5px solid #e50914'
                        }
                      }
                    }}
                  />
                </div>
              </SignedIn>
            </div>
          </div>
        </div>
      </nav>
      <div className="app-navbar-spacer" aria-hidden="true" />

      {/* Mobile Search Overlay Drawer */}
      {showMobileSearch && (
        <div
          className="mobile-search-overlay"
          ref={mobileSearchRef}
          role="dialog"
          aria-label="Search movies"
        >
          <form className="mobile-search-form" onSubmit={handleSubmit}>
            <div className="mobile-search-input-wrap">
              <Search size={17} strokeWidth={2} className="app-navbar-search-icon" aria-hidden="true" />
              <input
                ref={mobileInputRef}
                type="text"
                className="mobile-search-input"
                placeholder="Search movies (e.g. Avengers)..."
                value={query}
                onChange={handleInputChange}
                onKeyDown={handleKeyDown}
              />
              {query && (
                <button
                  type="button"
                  className="app-navbar-clear-btn"
                  onClick={handleClearQuery}
                  aria-label="Clear search"
                >
                  <X size={15} strokeWidth={2.2} aria-hidden="true" />
                </button>
              )}
            </div>

            <button
              type="submit"
              className={`app-navbar-submit-btn is-mobile ${query.trim() ? 'is-ready' : ''}`}
              disabled={!query.trim()}
              aria-label="Search"
            >
              <ArrowRight size={17} strokeWidth={2.2} aria-hidden="true" />
            </button>

            <button
              type="button"
              className="mobile-search-close"
              onClick={() => {
                setShowMobileSearch(false);
                setShowDropdown(false);
              }}
              aria-label="Close Search"
              title="Close Search"
            >
              <X size={20} strokeWidth={2} aria-hidden="true" />
            </button>
          </form>

          {showDropdown && filteredSuggestions.length > 0 && (
            <ul className="mobile-search-dropdown" role="listbox">
              {filteredSuggestions.map((title, idx) => (
                <li
                  key={title}
                  role="option"
                  aria-selected={idx === selectedIndex}
                  className={idx === selectedIndex ? 'selected' : ''}
                  onClick={() => handleSelect(title)}
                >
                  <Search size={14} strokeWidth={2} className="dropdown-item-icon" aria-hidden="true" />
                  <span>{renderHighlighted(title, query)}</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </>
  );
}
