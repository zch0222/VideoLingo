"""HTTP route modules for the standalone VL API."""

from .events import router as events_router
from .health import router as health_router
from .tasks import router as tasks_router
from .upload import router as upload_router

__all__ = ["events_router", "health_router", "tasks_router", "upload_router"]
