FROM python:3.13-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RECON_DB=/data/recon.db

COPY pyproject.toml README.md ./
COPY recon_agent ./recon_agent
RUN pip install --no-cache-dir .

COPY data ./data
RUN useradd --create-home app && mkdir /data && chown app /data
USER app
VOLUME /data
EXPOSE 8000

# Ключ передаётся при запуске: docker run -e ANTHROPIC_API_KEY=... ; в образ он не попадает.
CMD ["uvicorn", "recon_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
