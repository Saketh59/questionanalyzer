"""Gunicorn production configuration for QP Analyzer."""

import os

bind = f"0.0.0.0:{os.environ.get('PORT', '10000')}"
# Single worker + threads keeps SQLite writes and ephemeral in-process FAISS index consistent
# while fitting comfortably inside Render free-tier memory limits (512 MB).
workers = int(os.environ.get("WEB_CONCURRENCY", "1"))
threads = int(os.environ.get("GUNICORN_THREADS", "4"))
timeout = int(os.environ.get("GUNICORN_TIMEOUT", "120"))
graceful_timeout = 30
keepalive = 5
accesslog = "-"
errorlog = "-"
loglevel = os.environ.get("LOG_LEVEL", "info")
