FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY segmentlens ./segmentlens
RUN pip install --no-cache-dir '.[api]'

RUN useradd --create-home --uid 10001 segmentlens \
    && mkdir /app/runtime \
    && chown segmentlens:segmentlens /app/runtime
USER segmentlens
ENV SEGMENTLENS_DATABASE_PATH=/app/runtime/segmentlens-history.sqlite
VOLUME ["/app/runtime"]
EXPOSE 8000
CMD ["uvicorn", "segmentlens.api:app", "--host", "0.0.0.0", "--port", "8000"]
