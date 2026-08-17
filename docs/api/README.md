# API Documentation

The Fraud Detection Platform API is built with [FastAPI](https://fastapi.tiangolo.com/)
and auto-generates OpenAPI (Swagger) documentation.

## Accessing the Docs

Once the API server is running:

- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
- **OpenAPI JSON**: [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json)

## Available Endpoints (Phase 1)

| Method | Path      | Description              |
|--------|-----------|--------------------------|
| GET    | `/health` | Service health check     |

## Planned Endpoints

| Phase | Method | Path                          | Description                       |
|-------|--------|-------------------------------|-----------------------------------|
| 9     | POST   | `/api/v1/events`              | Ingest transaction/session events |
| 9     | GET    | `/api/v1/transactions/{id}/score` | Retrieve risk score for a transaction |
| 9     | POST   | `/api/v1/score`               | Synchronous scoring endpoint      |
| 11    | GET    | `/api/v1/alerts`              | List alerts with filtering        |
| 11    | GET    | `/api/v1/alerts/{id}`         | Get alert details                 |
| 11    | POST   | `/api/v1/alerts/{id}/feedback` | Submit analyst feedback           |
| 11    | GET    | `/api/v1/investigations/{id}` | Get investigation record          |
| 11    | GET    | `/api/v1/graph/{entity_id}`   | Get entity graph neighborhood     |
