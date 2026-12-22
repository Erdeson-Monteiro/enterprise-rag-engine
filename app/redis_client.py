from typing import Any

from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from app.config import Settings


def build_redis_client(settings: Settings) -> Redis:
    """Build a client that fails fast: Redis only backs features that can degrade.

    RESP2 is pinned because RediSearch replies change shape under RESP3.
    """
    options: dict[str, Any] = {
        "protocol": 2,
        "socket_connect_timeout": 1,
        "socket_timeout": 2,
        "retry": Retry(NoBackoff(), 0),
    }
    if settings.redis_url is not None:
        return Redis.from_url(settings.redis_url.get_secret_value(), **options)
    password = settings.redis_password
    return Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        db=settings.redis_db,
        password=password.get_secret_value() if password is not None else None,
        **options,
    )
