FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY configs/ configs/
COPY src/ src/
COPY pyproject.toml Makefile ./

EXPOSE 8000

CMD ["python", "-m", "src.server.app", "--host", "0.0.0.0", "--port", "8000", "--demo", "--seed", "7", "--speedup", "30"]
