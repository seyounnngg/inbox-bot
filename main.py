"""Entry point for the DevOps Hub FastAPI preset (uvicorn main:app, port 8000)."""
from inbox.app import create_app

app = create_app()
