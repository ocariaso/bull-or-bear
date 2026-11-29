FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
ENV UV_PROJECT_ENVIRONMENT=/opt/venv PATH=/opt/venv/bin:$PATH HOME=/tmp
WORKDIR /app/training
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project
COPY . .
