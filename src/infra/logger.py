from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
import os
import sys

from src.infra.config import get_log_dir


def get_logger(name: str = "makemerich") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Separate log file per process role to prevent Windows RotatingFileHandler WinError 32
    log_tag = os.getenv("MAKEMERICH_LOG_NAME", "").strip()
    if not log_tag:
        top = name.split(".")[0] if name else "app"
        log_tag = top if top in ("bot", "jobs", "collectors") else "app"
    log_file = get_log_dir() / f"makemerich_{log_tag}_{os.getpid()}.log"
    try:
        fh = RotatingFileHandler(
            log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8"
        )
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        pass

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.propagate = False
    return logger
