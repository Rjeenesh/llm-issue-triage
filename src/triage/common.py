"""Shared paths, configuration loading, logging and small JSON helpers."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]          # project root (folder holding run_all.bat)
CONFIG_DIR = ROOT / "config"
PROMPTS_DIR = ROOT / "prompts"
DATA_DIR = ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
EXPERIMENTS_DIR = ROOT / "experiments"
RESULTS_DIR = ROOT / "results"
RAW_RESULTS_DIR = RESULTS_DIR / "raw"
EXAMPLES_DIR = ROOT / "examples"

LABELS = ["bug", "feature", "question"]
STRATEGIES = ["zero_shot", "fixed_3shot", "retrieved_balanced", "retrieved_topk"]
STRATEGY_NAMES = {
    "zero_shot": "A zero-shot",
    "fixed_3shot": "B fixed 3-shot",
    "retrieved_balanced": "C retrieved 3-shot (one per class)",
    "retrieved_topk": "D retrieved top-3",
}


class TriageError(Exception):
    """Error with a message meant for the person running the scripts."""


def load_json(path: Path | str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path | str, obj, indent: int = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=indent, ensure_ascii=False)
        f.write("\n")


def write_text(path: Path | str, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def data_config() -> dict:
    return load_json(CONFIG_DIR / "data_config.json")


def model_config() -> dict:
    """Model settings from config/model_config.json, with optional .env overrides."""
    load_env()
    cfg = load_json(CONFIG_DIR / "model_config.json")
    if os.getenv("DEEPSEEK_MODEL", "").strip():
        cfg["model"] = os.environ["DEEPSEEK_MODEL"].strip()
    if os.getenv("DEEPSEEK_BASE_URL", "").strip():
        cfg["base_url"] = os.environ["DEEPSEEK_BASE_URL"].strip()
    return cfg


_ENV_LOADED = False


def load_env() -> None:
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:  # pragma: no cover - dependency is in requirements.txt
        pass
    _ENV_LOADED = True


def api_key() -> str:
    load_env()
    key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise TriageError(
            "DEEPSEEK_API_KEY is empty. Open the .env file in the project folder and put your "
            "DeepSeek API key after DEEPSEEK_API_KEY= (no quotes, no spaces)."
        )
    return key


def get_logger(name: str = "triage", log_file: Path | None = None) -> logging.Logger:
    """Console + optional file logger with [HH:MM:SS] timestamps. Never logs secrets."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file is not None:
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler):
                logger.removeHandler(h)
                h.close()
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def close_file_logs(logger: logging.Logger) -> None:
    for h in list(logger.handlers):
        if isinstance(h, logging.FileHandler):
            logger.removeHandler(h)
            h.close()
