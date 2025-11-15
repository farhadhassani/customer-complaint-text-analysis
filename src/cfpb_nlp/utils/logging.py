"""Logging utilities.

Author: Farhad Hassani
"""

import logging
import sys
from pathlib import Path
from typing import Optional

from cfpb_nlp.config import RESULTS_DIR


def setup_logging(
    log_file: Optional[Path] = None,
    level: int = logging.INFO,
    format_string: Optional[str] = None,
) -> logging.Logger:
    """Set up logging with consistent format.

    Args:
        log_file: Optional path to log file. If None, uses results/pipeline.log.
        level: Logging level (default: INFO).
        format_string: Optional custom format string.

    Returns:
        Configured logger instance.
    """
    if log_file is None:
        log_file = RESULTS_DIR / "pipeline.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)

    if format_string is None:
        format_string = (
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )

    logging.basicConfig(
        level=level,
        format=format_string,
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )

    logger = logging.getLogger("cfpb_nlp")
    logger.info("Logging initialized: %s", log_file)

    return logger

