# Build context: the RG_Memory repo root (shares the vendored DSID-P library with the memory service).
FROM python:3.11-slim
WORKDIR /srv
COPY mcp_server/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/vendor/dsid ./dsid
COPY mcp_server/server.py .
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
# Behind Caddy: trust X-Forwarded-* so any redirect keeps https (clients drop auth on https→http).
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
