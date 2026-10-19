# Alberta Wildfire Prediction - Streamlit dashboard
# Build: docker build -t wildfire-dashboard .
# Run:   docker run --rm -p 5555:5555 wildfire-dashboard   -> http://localhost:5555
#
# models/size_class_*.joblib are git-ignored: run src/model_trainer.py (from inside src/) first.
#
# Citation: parts of this Dockerfile were first drafted with Claude (Anthropic) via Claude Code
# (commit 23ae935) and then reviewed and edited by the team. Library docs used are cited inline.
# Based on Streamlit's Docker guide: https://docs.streamlit.io/deploy/tutorials/docker
# Co-authored by: Claude (Anthropic) <noreply@anthropic.com>

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Install dependencies first so code changes don't re-run pip
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

# Only what the dashboard needs: code, the trained model and the processed data
COPY src/predictor.py src/predictor.py
COPY app/dashboard.py app/common.py app/
COPY app/app_pages/ app/app_pages/
COPY models/size_class_decision_tree.joblib models/size_class_knn.joblib models/
COPY data/processed/processed_data.csv data/processed/processed_data.csv

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 5555

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5555/_stcore/health')"

CMD ["streamlit", "run", "app/dashboard.py", "--server.port=5555", "--server.address=0.0.0.0"]
