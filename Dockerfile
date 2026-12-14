FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# Set WITH_FINBERT=1 to bake in CPU torch + transformers (about 1 GB larger image).
ARG WITH_FINBERT=0
COPY requirements.txt requirements-finbert.txt ./
RUN pip install -r requirements.txt \
 && if [ "$WITH_FINBERT" = "1" ]; then \
      pip install -r requirements-finbert.txt --extra-index-url https://download.pytorch.org/whl/cpu; \
    fi

COPY finintel ./finintel
COPY dashboard ./dashboard
COPY tests ./tests

RUN useradd --create-home app && mkdir -p data reports && chown -R app /app
USER app
VOLUME ["/app/data", "/app/reports"]
EXPOSE 8501

# Default: the dashboard. Other commands: docker run ... python -m finintel run
CMD ["streamlit", "run", "dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
