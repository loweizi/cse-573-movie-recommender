from datetime import datetime

from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

class Watchlist(db.Model):
    """User watchlist/favorites model"""

    __tablename__ = "watchlist"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    movie_id = db.Column(db.Integer, nullable=False)  # TMDB movie ID
    movie_title = db.Column(db.String(255), nullable=False)
    movie_poster = db.Column(db.String(255))
    movie_backdrop = db.Column(db.String(255))
    added_at = db.Column(db.DateTime, default=datetime.utcnow)

    # Composite unique constraint to prevent duplicate entries
    __table_args__ = (
        db.UniqueConstraint("user_id", "movie_id", name="unique_user_movie"),
    )

    def to_dict(self):
        """Convert watchlist item to dictionary"""
        return {
            "id": self.id,
            "movie_id": self.movie_id,
            "movie_title": self.movie_title,
            "movie_poster": self.movie_poster,
            "movie_backdrop": self.movie_backdrop,
            "added_at": self.added_at.isoformat(),
        }
