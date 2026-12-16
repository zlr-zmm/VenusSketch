"""Run with: python -m service"""
import uvicorn
import os

from .app import app


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.environ.get("VENUS_API_PORT", "8001")))
