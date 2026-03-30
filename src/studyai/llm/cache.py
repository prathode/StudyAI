"""
Caching layer for LLM responses.
"""

import hashlib
import json
import os
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path
from typing import Any, Optional, Dict
from datetime import datetime, timedelta

from ..utils.logger import get_logger

logger = get_logger(__name__)


class CacheBackend(ABC):
    """Abstract cache backend."""

    @abstractmethod
    async def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        pass

    @abstractmethod
    async def set(self, key: str, value: Any, ttl: int = 3600) -> bool:
        """Set value in cache with TTL."""
        pass

    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete key from cache."""
        pass

    @abstractmethod
    async def clear(self) -> None:
        """Clear all cache entries."""
        pass

    @abstractmethod
    async def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        pass


class MemoryCache(CacheBackend):
    """In-memory cache backend."""

    def __init__(self, max_size: int = 1000):
        """
        Initialize memory cache.

        Args:
            max_size: Maximum number of entries
        """
        self.max_size = max_size
        self._cache: OrderedDict = OrderedDict()  # key -> (value, expiry, created)
        self.hits = 0
        self.misses = 0

    def _is_expired(self, expiry: Optional[float]) -> bool:
        """Check if entry is expired."""
        if expiry is None:
            return False
        return time.time() > expiry

    async def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        if key not in self._cache:
            self.misses += 1
            return None

        value, expiry, created = self._cache[key]

        if self._is_expired(expiry):
            del self._cache[key]
            self.misses += 1
            return None

        self.hits += 1
        return value

    async def set(self, key: str, value: Any, ttl: int = 3600) -> bool:
        """Set value in cache with TTL."""
        # If key exists, remove it to update (treat as new insertion)
        if key in self._cache:
            del self._cache[key]
        # Evict if cache is full (FIFO based on insertion order)
        if len(self._cache) >= self.max_size:
            # Remove oldest entry (first inserted)
            self._cache.popitem(last=False)

        expiry = time.time() + ttl if ttl > 0 else None
        self._cache[key] = (value, expiry, time.time())
        return True

    async def delete(self, key: str) -> bool:
        """Delete key from cache."""
        if key in self._cache:
            del self._cache[key]
            return True
        return False

    async def clear(self) -> None:
        """Clear all cache entries."""
        self._cache.clear()
        self.hits = 0
        self.misses = 0

    async def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0

        return {
            "type": "memory",
            "size": len(self._cache),
            "max_size": self.max_size,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
        }


class FileCache(CacheBackend):
    """File-based cache backend."""

    def __init__(self, cache_dir: str = "cache"):
        """
        Initialize file cache.

        Args:
            cache_dir: Directory for cache files
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _get_path(self, key: str) -> Path:
        """Get file path for cache key."""
        # Use first 2 chars of hash as subdirectory
        key_hash = hashlib.sha256(key.encode()).hexdigest()
        subdir = self.cache_dir / key_hash[:2]
        subdir.mkdir(exist_ok=True)
        return subdir / f"{key_hash[2:]}.json"

    async def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        cache_file = self._get_path(key)

        if not cache_file.exists():
            self.misses += 1
            return None

        try:
            with open(cache_file, 'r') as f:
                data = json.load(f)

            # Check expiry
            if data.get('expiry') and time.time() > data['expiry']:
                cache_file.unlink(missing_ok=True)
                self.misses += 1
                return None

            self.hits += 1
            return data['value']
        except (json.JSONDecodeError, KeyError, OSError) as e:
            logger.warning("cache_read_error", key=key, error=str(e))
            self.misses += 1
            return None

    async def set(self, key: str, value: Any, ttl: int = 3600) -> bool:
        """Set value in cache with TTL."""
        cache_file = self._get_path(key)

        try:
            data = {
                'key': key,
                'value': value,
                'created': time.time(),
                'expiry': time.time() + ttl if ttl > 0 else None,
            }

            # Atomic write: write to temp file then rename
            temp_file = cache_file.with_suffix('.tmp')
            with open(temp_file, 'w') as f:
                json.dump(data, f)
            os.replace(temp_file, cache_file)

            return True
        except OSError as e:
            logger.warning("cache_write_error", key=key, error=str(e), exc_info=True)
            return False

    async def delete(self, key: str) -> bool:
        """Delete key from cache."""
        cache_file = self._get_path(key)
        if cache_file.exists():
            cache_file.unlink()
            return True
        return False

    async def clear(self) -> None:
        """Clear all cache entries."""
        import shutil
        if self.cache_dir.exists():
            try:
                shutil.rmtree(self.cache_dir)
            except OSError as e:
                logger.warning("cache_clear_failed", error=str(e))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    async def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0

        # Count files
        file_count = sum(1 for _ in self.cache_dir.rglob("*.json"))

        return {
            "type": "file",
            "cache_dir": str(self.cache_dir),
            "size": file_count,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
        }


class RedisCache(CacheBackend):
    """Redis-based cache backend for distributed caching."""

    def __init__(self, redis_url: str = "redis://localhost:6379/0", prefix: str = "studyai:"):
        """
        Initialize Redis cache.

        Args:
            redis_url: Redis connection URL
            prefix: Key prefix
        """
        self.redis_url = redis_url
        self.prefix = prefix
        self.client = None
        self.hits = 0
        self.misses = 0
        self._connect()

    def _connect(self):
        """Connect to Redis."""
        try:
            import redis.asyncio as redis
            self.client = redis.from_url(self.redis_url)
        except ImportError:
            logger.error("redis package not installed")
            raise

    def _key(self, key: str) -> str:
        """Add prefix to key."""
        return f"{self.prefix}{key}"

    async def get(self, key: str) -> Optional[Any]:
        """Get value from cache."""
        try:
            data = await self.client.get(self._key(key))
            if data is None:
                self.misses += 1
                return None

            self.hits += 1
            return json.loads(data)
        except Exception as e:
            logger.warning("redis_get_error", key=key, error=str(e), exc_info=True)
            self.misses += 1
            return None

    async def set(self, key: str, value: Any, ttl: int = 3600) -> bool:
        """Set value in cache with TTL."""
        try:
            data = json.dumps(value)
            if ttl > 0:
                await self.client.setex(self._key(key), ttl, data)
            else:
                # No expiration
                await self.client.set(self._key(key), data)
            return True
        except Exception as e:
            logger.warning("redis_set_error", key=key, error=str(e), exc_info=True)
            return False

    async def delete(self, key: str) -> bool:
        """Delete key from cache."""
        try:
            result = await self.client.delete(self._key(key))
            return result > 0
        except Exception as e:
            logger.warning("redis_delete_error", key=key, error=str(e), exc_info=True)
            return False

    async def clear(self) -> None:
        """Clear all cache entries with our prefix."""
        try:
            pattern = f"{self.prefix}*"
            keys = []
            cursor = 0
            while True:
                cursor, partial = await self.client.scan(cursor, match=pattern)
                keys.extend(partial)
                if cursor == 0:
                    break

            if keys:
                await self.client.delete(*keys)

            self.hits = 0
            self.misses = 0
        except Exception as e:
            logger.error("redis_clear_error", error=str(e), exc_info=True)

    async def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        total = self.hits + self.misses
        hit_rate = self.hits / total if total > 0 else 0.0

        try:
            info = await self.client.info()
            memory_used = info.get('used_memory_human', 'unknown')
        except Exception as e:
            logger.warning("redis_info_failed", error=str(e), exc_info=True)
            memory_used = 'unknown'

        return {
            "type": "redis",
            "url": self.redis_url,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": hit_rate,
            "memory_used": memory_used,
        }


def create_cache(config) -> CacheBackend:
    """
    Factory function to create cache backend from config.

    Args:
        config: CacheConfig

    Returns:
        CacheBackend instance
    """
    if not config.enabled:
        # Return a no-op cache
        class NoOpCache(CacheBackend):
            async def get(self, key): return None
            async def set(self, key, value, ttl=3600): return True
            async def delete(self, key): return False
            async def clear(self): pass
            async def get_stats(self): return {"type": "noop"}

        return NoOpCache()

    cache_type = config.type.lower()

    if cache_type == "memory":
        return MemoryCache()
    elif cache_type == "file":
        return FileCache(cache_dir=config.file_cache_dir)
    elif cache_type == "redis":
        return RedisCache(redis_url=config.redis_url)
    else:
        raise ValueError(f"Unknown cache type: {cache_type}")