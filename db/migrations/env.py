"""Alembic environment configuration for database migrations."""

import asyncio
from logging.config import fileConfig
from sqlalchemy import pool
from alembic import context
import os
import sys

# Add the project root to Python path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# Import our models to ensure they're registered with SQLAlchemy
from db.models.job import Base

# Alembic configuration
config = context.config

# Set database URL from environment or use default
db_url = os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./streaming_service.db")
config.set_main_option("sqlalchemy.url", db_url)

# Set up logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Add your model's MetaData object here
target_metadata = Base.metadata


def get_database_url():
    """Get database URL from configuration."""
    return config.get_main_option("sqlalchemy.url")


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well.  By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.

    """
    url = get_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection):
    """Run migrations with a connection."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        render_as_batch=True,  # For SQLite compatibility
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    # For SQLite, we need to use a regular engine, not async
    url = get_database_url()
    
    # Use synchronous engine for both SQLite and PostgreSQL
    # as Alembic works better with sync connections
    from sqlalchemy import create_engine
    
    engine = create_engine(url)
    
    with engine.connect() as connection:
        do_run_migrations(connection)
    
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()