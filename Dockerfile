# DataPrep MCP as a remote server (Streamable HTTP + token auth).
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DATAPREP_ALLOWED_DIRS=/data \
    DATAPREP_REPORTS_DIR=/data/reports \
    DATAPREP_EXPORT_DIR=/data/exports

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install .

# Run as an ordinary user, not root.
RUN useradd --create-home --uid 10001 app && mkdir -p /data/reports /data/exports && chown -R app /data
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"

# 0.0.0.0 so the port is reachable from outside the container.
# The server refuses to start unless DATAPREP_AUTH_* is set.
CMD ["dataprep-mcp", "--transport", "http", "--host", "0.0.0.0", "--port", "8000"]