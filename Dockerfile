FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY etas ./etas
COPY data ./data
COPY input/args.json ./input/args.json
RUN pip install --no-cache-dir ".[csep]" \
    && mkdir -p /app/forecasts /app/store \
    && chmod -R a+rwX /app

ENV HOME=/tmp MPLCONFIGDIR=/tmp
ENTRYPOINT ["etas-run"]
CMD ["input/args.json"]
