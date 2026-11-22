"""AutoMix Studio GUI — aplicativo desktop nativo macOS (SwiftUI) + servidor FastAPI."""

from .app import launch_gui
from .server import create_app
from .state import StudioState

__all__ = ["StudioState", "create_app", "launch_gui"]
