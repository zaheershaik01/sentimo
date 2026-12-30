"""User storage. SQLite by default; set DATABASE_URL for Postgres (e.g. a free Neon database)."""
import os
import secrets

from sqlalchemy import Boolean, Column, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from .security import hash_password

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./sentiment.db")
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
    pool_pre_ping=True,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False)
Base = declarative_base()


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    email = Column(String(100), unique=True, nullable=False)
    password_hash = Column(String(200), nullable=False)
    role = Column(String(20), nullable=False, default="user")
    approved = Column(Boolean, nullable=False, default=False)
    mobile = Column(String(20), unique=True, nullable=False)
    address = Column(String(255), nullable=False)

    def to_dict(self):
        return {
            "id": self.id, "username": self.username, "email": self.email, "role": self.role,
            "approved": self.approved, "mobile": self.mobile, "address": self.address,
        }


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db():
    """Create tables and make sure exactly one admin account exists."""
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        if not db.query(User).filter_by(role="admin").first():
            password = os.getenv("ADMIN_PASSWORD")
            if not password:
                # No well-known default password; show a random one once in the server log
                password = secrets.token_urlsafe(12)
                print(f"[WARN] ADMIN_PASSWORD is not set. Admin password for this database: {password}", flush=True)
            db.add(User(
                username=os.getenv("ADMIN_USERNAME", "admin"),
                email=os.getenv("ADMIN_EMAIL", "admin@example.com"),
                password_hash=hash_password(password),
                role="admin", approved=True, mobile="0000000000", address="-",
            ))
            db.commit()
