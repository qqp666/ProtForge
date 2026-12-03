"""FastAPI backend and compiled static frontend hosting for ProtForge Studio."""

from protforge.web.api import app, create_app

__all__ = ["app", "create_app"]
