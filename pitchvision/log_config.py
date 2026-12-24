"""Configure application logging at the CLI, API and UI entry points."""

import logging
import os


def configure_logging() -> None:
    level = os.getenv("PITCHVISION_LOG_LEVEL", "INFO").upper()
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("pitchvision").setLevel(logging.getLevelNamesMapping().get(level, logging.INFO))
