# RAG AgroCamping — one container, no network needed at run time.
FROM python:3.12-slim
WORKDIR /app
# Only the standard library and numpy are required; numpy comes from the base image's pip at build time.
# If the build host has no network, copy a wheel instead: see README, section Ograniczenia.
RUN pip install --no-cache-dir numpy==2.1.3 || echo "numpy not installed: the TF-IDF fallback still runs pure-Python scoring"
COPY rag/ ./rag/
COPY eval/ ./eval/
COPY tests/ ./tests/
COPY README.md .
# The corpus is mounted, not baked in: documents stay outside the image.
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1
ENTRYPOINT ["python", "-I", "rag/api.py"]
CMD ["/data/rag.sqlite", "--host", "0.0.0.0", "--port", "8000"]
