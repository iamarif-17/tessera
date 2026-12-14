from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    env: str = "dev"  # dev | prod
    demo_mode: bool = False
    database_url: str = "sqlite:///./tessera.db"
    artifacts_dir: Path = Path("../artifacts")
    model_name: str | None = None  # defaults to artifacts/models/best.json
    catalog_images_dir: Path | None = None

    storage_backend: str = "local"  # local | s3
    uploads_dir: Path = Path("./uploads")
    s3_bucket: str | None = None
    s3_region: str = "ap-south-1"

    cors_origins: str = "http://localhost:3000"
    admin_api_key: str | None = None
    max_upload_mb: int = 5
    review_threshold: float = 0.6
    rate_limit_per_min: int = 30
    similar_k: int = 4

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]
