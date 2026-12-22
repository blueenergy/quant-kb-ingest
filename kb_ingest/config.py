"""Runtime configuration for the KB ingest worker (environment driven)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


@dataclass(frozen=True)
class IngestSettings:
    # Mongo
    mongo_uri: str = "mongodb://127.0.0.1:27017"
    kb_db_name: str = "finance"
    research_facts_db_name: str = "quant_data"
    # WeKnora low-level API
    weknora_base_url: str = "http://127.0.0.1:18081/api/v1"
    weknora_kb_id: str = ""
    weknora_admin_email: str = ""
    weknora_admin_password: str = ""
    weknora_timeout_seconds: float = 60.0
    # Queue / worker
    worker_id: str = "wsl-gpu-1"
    poll_interval_seconds: float = 2.0
    lease_seconds: int = 600
    max_attempts: int = 3
    retry_backoff_seconds: int = 30
    upload_dir: str = "/home/shuyolin/trading/data/kb/uploads"
    processed_dir: str = "/home/shuyolin/trading/data/kb/processed"
    # Preprocess
    ocr_backend: str = "mineru"
    ocr_fallback_backend: str = "paddle"
    ocr_device: str = "cuda"
    ocr_timeout_seconds: int = 900
    mineru_command: str = "mineru -p {input} -o {output} -b pipeline -l ch -d {device}"
    min_text_chars_per_page: int = 80
    scanned_page_ratio: float = 0.6
    table_min_rows: int = 2
    table_min_cols: int = 2
    gpu_max_concurrent: int = 1
    # WeKnora parse/summary polling
    parse_timeout_seconds: int = 1800
    parse_poll_seconds: float = 5.0
    # Facts
    facts_extractor_version: str = "p1.0.0"
    facts_llm_base_url: str = ""
    facts_llm_api_key: str = ""
    facts_llm_model: str = "MiniMax-M3.1-Flash"
    facts_llm_fallback_model: str = ""
    facts_llm_timeout_seconds: float = 20.0
    facts_confidence_auto: float = 0.9
    tushare_token: str = ""

    @classmethod
    def from_env(cls) -> "IngestSettings":
        def s(name: str, default: str = "") -> str:
            value = os.getenv(name)
            return default if value is None else value.strip()

        return cls(
            mongo_uri=s("MONGO_URI", cls.mongo_uri),
            kb_db_name=s("KB_DB_NAME", s("MONGO_DB", cls.kb_db_name)),
            research_facts_db_name=s(
                "RESEARCH_FACTS_DB", cls.research_facts_db_name
            ),
            weknora_base_url=s("WEKNORA_BASE_URL", cls.weknora_base_url),
            weknora_kb_id=s("WEKNORA_KB_ID_PUBLIC", cls.weknora_kb_id),
            weknora_admin_email=s("WEKNORA_ADMIN_EMAIL", cls.weknora_admin_email),
            weknora_admin_password=s(
                "WEKNORA_ADMIN_PASSWORD", cls.weknora_admin_password
            ),
            weknora_timeout_seconds=_float(
                "KB_WEKNORA_TIMEOUT_SECONDS", cls.weknora_timeout_seconds
            ),
            worker_id=s("KB_WORKER_ID", cls.worker_id),
            poll_interval_seconds=_float(
                "KB_POLL_INTERVAL_SECONDS", cls.poll_interval_seconds
            ),
            lease_seconds=_int("KB_LEASE_SECONDS", cls.lease_seconds),
            max_attempts=_int("KB_MAX_ATTEMPTS", cls.max_attempts),
            retry_backoff_seconds=_int(
                "KB_RETRY_BACKOFF_SECONDS", cls.retry_backoff_seconds
            ),
            upload_dir=s("KB_UPLOAD_DIR", cls.upload_dir),
            processed_dir=s("KB_PROCESSED_DIR", cls.processed_dir),
            ocr_backend=s("KB_OCR_BACKEND", cls.ocr_backend).lower(),
            ocr_fallback_backend=s(
                "KB_OCR_FALLBACK_BACKEND", cls.ocr_fallback_backend
            ).lower(),
            ocr_device=s("KB_OCR_DEVICE", cls.ocr_device),
            ocr_timeout_seconds=_int(
                "KB_OCR_TIMEOUT_SECONDS", cls.ocr_timeout_seconds
            ),
            mineru_command=s("KB_MINERU_COMMAND", cls.mineru_command),
            min_text_chars_per_page=_int(
                "KB_MIN_TEXT_CHARS_PER_PAGE", cls.min_text_chars_per_page
            ),
            scanned_page_ratio=_float(
                "KB_SCANNED_PAGE_RATIO", cls.scanned_page_ratio
            ),
            table_min_rows=_int("KB_TABLE_MIN_ROWS", cls.table_min_rows),
            table_min_cols=_int("KB_TABLE_MIN_COLS", cls.table_min_cols),
            gpu_max_concurrent=_int(
                "KB_GPU_MAX_CONCURRENT", cls.gpu_max_concurrent
            ),
            parse_timeout_seconds=_int(
                "KB_PARSE_TIMEOUT_SECONDS", cls.parse_timeout_seconds
            ),
            parse_poll_seconds=_float(
                "KB_PARSE_POLL_SECONDS", cls.parse_poll_seconds
            ),
            facts_extractor_version=s(
                "KB_FACTS_EXTRACTOR_VERSION", cls.facts_extractor_version
            ),
            facts_llm_base_url=s("KB_FACTS_LLM_BASE_URL", cls.facts_llm_base_url),
            facts_llm_api_key=s("KB_FACTS_LLM_API_KEY", cls.facts_llm_api_key),
            facts_llm_model=s("KB_FACTS_LLM_MODEL", cls.facts_llm_model),
            facts_llm_fallback_model=s(
                "KB_FACTS_LLM_FALLBACK_MODEL", cls.facts_llm_fallback_model
            ),
            facts_llm_timeout_seconds=_float(
                "KB_FACTS_LLM_TIMEOUT_SECONDS", cls.facts_llm_timeout_seconds
            ),
            facts_confidence_auto=_float(
                "KB_FACTS_CONFIDENCE_AUTO", cls.facts_confidence_auto
            ),
            tushare_token=s("TUSHARE_TOKEN", cls.tushare_token),
        )

    def ensure_dirs(self) -> None:
        Path(self.upload_dir).mkdir(parents=True, exist_ok=True)
        Path(self.processed_dir).mkdir(parents=True, exist_ok=True)


def get_settings() -> IngestSettings:
    return IngestSettings.from_env()
