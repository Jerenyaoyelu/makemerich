from __future__ import annotations

from datetime import datetime
import logging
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

    # Date-stamped lazy file handler: avoids Windows WinError 32 rotation locks & prevents 0-byte PID spam!
    log_tag = os.getenv("MAKEMERICH_LOG_NAME", "").strip()
    if not log_tag:
        top = name.split(".")[0] if name else "app"
        log_tag = top if top in ("bot", "jobs", "collectors") else "app"
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = get_log_dir() / f"makemerich_{log_tag}_{today}.log"
    try:
        fh = logging.FileHandler(log_file, encoding="utf-8", delay=True)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    except OSError:
        pass

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.propagate = False
    return logger
