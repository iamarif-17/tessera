"""Where uploaded images live. Only low-confidence uploads are stored at all."""
from __future__ import annotations

import uuid
from pathlib import Path

from .config import Settings


class LocalStorage:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, data: bytes) -> str:
        key = f"{uuid.uuid4().hex}.jpg"  # unguessable name
        (self.root / key).write_bytes(data)
        return key

    def url(self, key: str) -> str:
        return f"/uploads/{key}"


class S3Storage:
    def __init__(self, bucket: str, region: str) -> None:
        import boto3

        self.bucket = bucket
        self.client = boto3.client("s3", region_name=region)

    def save(self, data: bytes) -> str:
        key = f"uploads/{uuid.uuid4().hex}.jpg"
        self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType="image/jpeg")
        return key

    def url(self, key: str) -> str:
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=3600
        )


def make_storage(s: Settings):
    if s.storage_backend == "s3":
        if not s.s3_bucket:
            raise RuntimeError("STORAGE_BACKEND=s3 needs S3_BUCKET")
        return S3Storage(s.s3_bucket, s.s3_region)
    return LocalStorage(s.uploads_dir)
