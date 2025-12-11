"""Initialize database and create tables."""

import sys
import logging
from voice_cloning.db import init_db
from voice_cloning.config import get_config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

if __name__ == "__main__":
    config = get_config()
    print(f"Initializing database: {config.DATABASE_URL}")
    
    try:
        init_db()
        print("Database initialized successfully!")
        sys.exit(0)
    except Exception as e:
        print(f"Failed to initialize database: {e}")
        sys.exit(1)
