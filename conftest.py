"""Global pytest setup for CI-safe backend tests."""
from __future__ import annotations

import os
from typing import Any

import httpx


os.environ["ENVIRONMENT"] = "test"
os.environ.setdefault("MONGODB_URL", "mongodb://localhost:27017")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")


class _ASGIClientShim:
    """Small test-only sync client that avoids Starlette TestClient portal hangs."""

    __test__ = False

    def __init__(self, app: Any, base_url: str = "http://testserver", **_: Any):
        self.app = app
        self.base_url = base_url

    def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        import asyncio

        async def _send() -> httpx.Response:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=self.app),
                base_url=self.base_url,
            ) as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(_send())

    def get(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("GET", url, **kwargs)

    def post(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("POST", url, **kwargs)

    def delete(self, url: str, **kwargs: Any) -> httpx.Response:
        return self.request("DELETE", url, **kwargs)

    def __enter__(self) -> "_ASGIClientShim":
        return self

    def __exit__(self, *_: Any) -> None:
        return None


def pytest_configure() -> None:
    import fastapi.testclient
    import starlette.testclient

    fastapi.testclient.TestClient = _ASGIClientShim
    starlette.testclient.TestClient = _ASGIClientShim
