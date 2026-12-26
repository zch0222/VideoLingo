"""HTTP route modules for the standalone VL API."""

from .artifacts import router as artifacts_router
from .config import router as config_router
from .events import router as events_router
from .health import router as health_router
from .history import router as history_router
from .review import router as review_router
from .tasks import router as tasks_router
from .terms import router as terms_router
from .upload import router as upload_router

__all__ = [
    "artifacts_router",
    "config_router",
    "events_router",
    "health_router",
    "history_router",
    "review_router",
    "tasks_router",
    "terms_router",
    "upload_router",
]
