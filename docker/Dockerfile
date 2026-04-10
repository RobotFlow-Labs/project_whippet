FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY ASSETS.md PRD.md NEXT_STEPS.md MODULE_TODO.md ./

RUN pip install --no-cache-dir -e .

EXPOSE 8080

CMD ["python", "-m", "anima_whippet", "backend"]
