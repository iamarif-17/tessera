from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import db as dbm
from .config import Settings
from .inference import load_predictor
from .routes import router
from .storage import LocalStorage, make_storage


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings
        app.state.engine = dbm.make_engine(settings.database_url)
        dbm.init_db(app.state.engine)
        app.state.sessions = dbm.make_session_factory(app.state.engine)
        app.state.storage = make_storage(settings)
        app.state.predictor = load_predictor(settings)
        yield

    app = FastAPI(title="Tessera API", version="0.1.0", lifespan=lifespan,
                  docs_url="/docs" if settings.env == "dev" else None, redoc_url=None)
    app.add_middleware(
        CORSMiddleware, allow_origins=settings.cors_list,
        allow_methods=["GET", "POST"], allow_headers=["*"],
    )
    app.include_router(router)

    # Static mounts need to exist at import time, so they are set up here, not in lifespan.
    if settings.storage_backend == "local":
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        app.mount("/uploads", StaticFiles(directory=settings.uploads_dir), name="uploads")
    if settings.catalog_images_dir and settings.catalog_images_dir.exists():
        app.mount("/catalog-images", StaticFiles(directory=settings.catalog_images_dir), name="catalog")
    return app


app = create_app()
