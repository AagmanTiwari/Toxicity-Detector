FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml .
COPY src src
RUN pip install --no-cache-dir .
COPY api api
COPY app app
COPY scripts scripts
COPY configs configs
RUN useradd --uid 10001 --create-home moderation && mkdir /app/runtime && chown -R moderation /app
USER moderation
EXPOSE 8000
CMD ["uvicorn", "api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
