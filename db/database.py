"""Database configuration and initialization."""

import logging
from typing import Optional
from sqlalchemy.ext.asyncio import create_async_engine, AsyncEngine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import text
import os
import asyncio

logger = logging.getLogger(__name__)

# Default database URL (can be overridden by environment variable)
DEFAULT_DATABASE_URL = "sqlite+aiosqlite:///./streaming_service.db"

# Redis URL (can be overridden by environment variable)
DEFAULT_REDIS_URL = "redis://localhost:6379/0"


class DatabaseConfig:
    """Database configuration manager."""
    
    def __init__(self, database_url: Optional[str] = None):
        self.database_url = database_url or os.getenv(
            "DATABASE_URL", 
            DEFAULT_DATABASE_URL
        )
        self.redis_url = os.getenv("REDIS_URL", DEFAULT_REDIS_URL)
        
        # Database engine and session factory
        self.engine: Optional[AsyncEngine] = None
        self.session_factory: Optional[sessionmaker] = None
    
    def create_engine(self) -> AsyncEngine:
        """Create async database engine."""
        if "sqlite" in self.database_url:
            # SQLite specific configuration for async
            engine = create_async_engine(
                self.database_url,
                echo=False,
                future=True
            )
        else:
            # PostgreSQL configuration
            engine = create_async_engine(
                self.database_url,
                echo=False,
                future=True,
                pool_pre_ping=True,
                pool_size=10,
                max_overflow=20,
                pool_recycle=3600
            )
        
        self.engine = engine
        return engine
    
    def create_session_factory(self) -> sessionmaker:
        """Create session factory."""
        if not self.engine:
            self.create_engine()
        
        self.session_factory = sessionmaker(
            self.engine,
            class_=AsyncSession,
            expire_on_commit=False
        )
        return self.session_factory
    
    async def get_db_session(self) -> AsyncSession:
        """Get a database session."""
        if not self.session_factory:
            self.create_session_factory()
        
        async with self.session_factory() as session:
            yield session
    
    async def close(self):
        """Close database connections."""
        if self.engine:
            await self.engine.dispose()
            logger.info("Database connections closed")
    
    async def test_connection(self) -> bool:
        """Test database connection."""
        try:
            async with self.get_db_session().__anext__() as session:
                await session.execute(text("SELECT 1"))
            logger.info("Database connection test successful")
            return True
        except Exception as e:
            logger.error(f"Database connection test failed: {e}")
            return False


# Global database configuration instance
db_config = DatabaseConfig()


async def init_db():
    """Initialize database connection and create tables if needed."""
    global db_config
    
    try:
        # Create engine and test connection
        db_config.create_engine()
        await db_config.test_connection()
        
        logger.info("Database initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise


async def create_tables():
    """Create all database tables."""
    from db.models.job import Base
    
    if not db_config.engine:
        db_config.create_engine()
    
    async with db_config.engine.begin() as conn:
        # Create all tables
        await conn.run_sync(Base.metadata.create_all)
    
    logger.info("Database tables created successfully")


async def drop_tables():
    """Drop all database tables (for testing)."""
    from db.models.job import Base
    
    if not db_config.engine:
        db_config.create_engine()
    
    async with db_config.engine.begin() as conn:
        # Drop all tables
        await conn.run_sync(Base.metadata.drop_all)
    
    logger.info("Database tables dropped")


def get_db_session():
    """Get a database session dependency for FastAPI."""
    return db_config.get_db_session()