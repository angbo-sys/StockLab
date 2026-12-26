"""Standalone FastAPI entry point for StockLab A-Share Short-Term Quant Terminal."""

from __future__ import annotations

from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse

from stocklab import __version__
from stocklab.api.router import router as close_lab_router
from stocklab.config import ROOT, get_config

WEB_DIR = ROOT / "web"


def create_app() -> FastAPI:
    app = FastAPI(
        title="StockLab · A股超短线量化实战终端",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
    )
    app.include_router(close_lab_router, prefix="/api/v1/close-lab", tags=["short-term-quant"])

    @app.get("/api/health", tags=["system"])
    def health():
        cfg = get_config()
        return {
            "status": "ok",
            "version": __version__,
            "hithink_configured": bool(cfg.hithink_finance_api_key),
            "llm_configured": bool(cfg.llm_api_key),
        }

    @app.get("/", include_in_schema=False)
    @app.get("/close.html", include_in_schema=False)
    def serve_terminal():
        return FileResponse(WEB_DIR / "close.html", media_type="text/html; charset=utf-8")

    @app.get("/close.js", include_in_schema=False)
    def serve_terminal_js():
        return FileResponse(WEB_DIR / "close.js", media_type="application/javascript; charset=utf-8")

    @app.get("/news.html", include_in_schema=False)
    def serve_news():
        return FileResponse(WEB_DIR / "news.html", media_type="text/html; charset=utf-8")

    return app


app = create_app()


if __name__ == "__main__":
    cfg = get_config()
    uvicorn.run("app:app", host=cfg.host, port=cfg.port, reload=False)
