"""The independent VideoLingo HTTP service package.

The package is deliberately free of side effects: importing it must not import
any ``core.*`` module, must not read ``config.yaml`` and must not touch the
network.  All upstream coupling lives in :mod:`vl_server.compat`.
"""

API_VERSION = "1"
SERVICE_NAME = "videolingo-vl-server"
__version__ = "0.1.0"

__all__ = ["API_VERSION", "SERVICE_NAME", "__version__"]
