"""API key verification middleware for Inferna."""

import os

from fastapi import Header, HTTPException


def verify_api_key(authorization: str = Header(...)) -> None:
    """Raises HTTPException(401) if the bearer token doesn't match the
    configured API key. No-op if AUTH_DISABLED=true (dev mode only)."""
    auth_disabled = os.environ.get("AUTH_DISABLED", "false").lower() == "true"
    if auth_disabled:
        return

    api_key = os.environ.get("API_KEY", "")
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid authorization header format. Expected 'Bearer <token>'.")

    token = authorization[len("Bearer "):]
    if token != api_key:
        raise HTTPException(status_code=401, detail="Invalid API key.")
