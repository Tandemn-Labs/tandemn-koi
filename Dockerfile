# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:0.9.26 AS uv
FROM ghcr.io/amacneil/dbmate:2.38.1 AS dbmate
FROM python:3.12-slim

COPY --from=uv /uv /uvx /bin/
COPY --from=dbmate /usr/local/bin/dbmate /usr/local/bin/dbmate

RUN apt-get update \
    && apt-get install --no-install-recommends --yes tini \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/koi

COPY pyproject.toml uv.lock ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY src/ ./src/
COPY db/ ./db/
COPY examples/catalogs/ ./examples/catalogs/

RUN groupadd --system --gid 10001 koi \
    && useradd --system --uid 10001 --gid koi --create-home --home-dir /home/koi koi \
    && install -d --owner=koi --group=koi plans

ENV PATH="/app/koi/.venv/bin:$PATH"
ENV KOI_LOG_OUTPUT=stdout KOI_LOG_DIR=/home/koi/logs/koi

USER koi

EXPOSE 8080

ENTRYPOINT ["tini", "--", "python", "-m", "src.service"]
CMD ["--ticks", "0", "--tick-interval-sec", "300"]
