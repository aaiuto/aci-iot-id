# =============================================================================
# ACI-IoT Intrusion Detection System — Multi-stage Dockerfile
# =============================================================================
#
# Build:  docker build -t aci-iot-id .
# Run:    docker run -p 8787:8787 -v "$PWD/Datasets:/app/Datasets" aci-iot-id
#         (the dataset is supplied out of band and mounted at /app/Datasets;
#          the deployed model artifacts + KG are baked into the image)
#
# Two stages:
#   1. builder  — installs Python dependencies
#   2. runtime  — minimal image with only what's needed to serve the dashboard
#
# The GUI serves on port 8787. The KG defaults to Kuzu (embedded, no server).
# Set KG_ENGINE=neo4j to use a Neo4j server instead.
# =============================================================================

# ---------------------------------------------------------------------------
# Stage 1: Builder
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

WORKDIR /build

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc \
        g++ \
    && rm -rf /var/lib/apt/lists/*

# Copy only the dependency manifest first (caches pip install)
COPY pyproject.toml requirements.txt ./

# Install Python dependencies into a virtualenv
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2: Runtime
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# Runtime dependencies (minimal)
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Copy the virtualenv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser -d /app -s /sbin/nologin appuser
WORKDIR /app

# Copy project source (see .dockerignore: data, venvs and secrets stay local)
COPY . .

# Install the project itself so the console script and top-level modules
# (model_2, run_live_flows, ...) resolve exactly as they do in a pip install.
RUN pip install --no-deps -e .

# Create directories for runtime data (gitignored in development). The deployed
# model artifacts + KG are baked into the image under artifacts/; mount a
# Datasets/ volume at run time to supply flow captures and other local data.
RUN mkdir -p Datasets Datasets/rag_data gui/uploaded && \
    chown -R appuser:appuser /app

USER appuser

# Default port
EXPOSE 8787

# Default command: run the GUI server
CMD ["python", "-m", "gui.server", "--source", "csv", "--num-flows", "1000"]
