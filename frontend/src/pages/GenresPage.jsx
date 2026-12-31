import React from 'react';
import { useNavigate } from 'react-router-dom';
import Navbar from '../components/Navbar';
import { GENRES_DATA } from '../data/genresData';

export default function GenresPage() {
  const navigate = useNavigate();

  return (
    <div id="content" className="genres-page">
      <Navbar onSearchMovie={(title) => navigate(`/movie/${encodeURIComponent(title)}`)} />

      <main id="genre-main-content" className="section-container genres-page-container">
        <header className="genres-page-header">
          <div className="reviews-heading-row">
            <h1 className="director-section-heading genres-page-heading">
              <span className="director-heading-accent" aria-hidden="true">|</span>
              Movie Genres
            </h1>
            <span className="reviews-count-pill">
              {GENRES_DATA.length} {GENRES_DATA.length === 1 ? 'genre' : 'genres'}
            </span>
          </div>
          <p className="genres-page-subtitle">
            Explore curated collections across all popular genres
          </p>
        </header>

        <div className="genres-card">
          {GENRES_DATA.map((genre) => (
            <button
              key={genre.id}
              type="button"
              className="card-genre"
              onClick={() => navigate(`/genres/${genre.id}`)}
              aria-label={`Explore ${genre.name} movies`}
            >
              <img
                src={genre.image}
                className="card-img"
                alt={genre.name}
                loading="lazy"
                decoding="async"
              />
              <span className="card-genre-overlay" aria-hidden="true" />
              <span className="genres-name-row">
                <span className="genres-name">{genre.name}</span>
                <span className="genres-explore-label">Explore →</span>
              </span>
            </button>
          ))}
        </div>
      </main>
    </div>
  );
}
