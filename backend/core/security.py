"""Security, validation, secret masking, and authentication utilities."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt

from backend.core.config import Settings, get_settings

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}
FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")
FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
ALGORITHM = "HS256"

bearer_scheme = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    """Hash a password using PBKDF2-HMAC-SHA256 with a random salt."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, salt, expected = stored_hash.split("$", 2)
        if scheme != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
        return hmac.compare_digest(dk.hex(), expected)
    except Exception:
        return False


def create_access_token(subject: str, settings: Optional[Settings] = None) -> str:
    cfg = settings or get_settings()
    expire = datetime.now(timezone.utc) + timedelta(minutes=cfg.access_token_expire_minutes)
    payload = {"sub": subject, "exp": expire}
    return jwt.encode(payload, cfg.secret_key, algorithm=ALGORITHM)


def decode_access_token(token: str, settings: Optional[Settings] = None) -> Optional[str]:
    cfg = settings or get_settings()
    try:
        payload = jwt.decode(token, cfg.secret_key, algorithms=[ALGORITHM])
        sub = payload.get("sub")
        return str(sub) if sub else None
    except JWTError:
        return None


def sanitize_filename(filename: str) -> str:
    """Strip path traversal and unsafe characters from uploaded filenames."""
    base = Path(filename).name.strip()
    cleaned = FILENAME_SAFE_RE.sub("_", base)
    return cleaned or f"dataset_{secrets.token_hex(4)}.csv"


def validate_upload_metadata(filename: str, size_bytes: int, settings: Optional[Settings] = None) -> str:
    """Validate file extension and upload size limit."""
    cfg = settings or get_settings()
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
        )
    if size_bytes <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    if size_bytes > cfg.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {cfg.max_upload_mb} MB.",
        )
    return safe_name


def sanitize_spreadsheet_cell(value: Any) -> Any:
    """Prevent CSV/Excel formula injection on exported string cells."""
    if isinstance(value, str) and value.startswith(FORMULA_PREFIXES):
        return "'" + value
    return value


def mask_secret(secret: str) -> str:
    """Return a masked preview of an API key without revealing its secret value."""
    if not secret:
        return ""
    if len(secret) <= 8:
        return "****"
    return f"{secret[:3]}...{secret[-4:]}"


def sanitize_error_message(err: Exception, settings: Optional[Settings] = None) -> str:
    """Remove any accidental API key occurrences from error messages."""
    cfg = settings or get_settings()
    msg = str(err)
    for secret in (cfg.openai_api_key, cfg.gemini_api_key, cfg.secret_key, os.getenv("OPENAI_API_KEY", ""), os.getenv("GEMINI_API_KEY", "")):
        if secret and len(secret) > 6 and secret in msg:
            msg = msg.replace(secret, "[REDACTED]")
    return msg


def get_current_workspace_owner(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer_scheme),
) -> str:
    """Resolve authenticated user or default local workspace owner when auth is optional."""
    cfg = get_settings()
    if credentials and credentials.credentials:
        sub = decode_access_token(credentials.credentials, cfg)
        if not sub:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired authentication token.",
            )
        return sub
    if cfg.auth_required:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
        )
    # Allow explicit local workspace header for multi-tenant isolation testing
    header_owner = request.headers.get("X-Workspace-User", "").strip()
    if header_owner and re.match(r"^[A-Za-z0-9_@.-]{2,64}$", header_owner):
        return header_owner
    return "local-analyst"
