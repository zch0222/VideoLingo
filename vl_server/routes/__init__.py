"""HTTP route modules for the standalone VL API."""

from .config import router as config_router
from .review import router as review_router
from .events import router as events_router
from .health import router as health_router
from .tasks import router as tasks_router
from .terms import router as terms_router
from .upload import router as upload_router

__all__ = [
    "config_router",
    "events_router",
    "health_router",
    "review_router",
    "tasks_router",
    "terms_router",
    "upload_router",
]
