FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && useradd -m floodway
COPY app.py server.py planner_ui.py demo_ui.py historical_scenarios.py ./
COPY assets ./assets
COPY urban_flood_twin ./urban_flood_twin
COPY study/output ./study/output
USER floodway
ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "python -m uvicorn server:app --host 0.0.0.0 --port ${PORT:-8080}"]
