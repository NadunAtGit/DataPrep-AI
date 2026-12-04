"""Authentication for the remote (HTTP) server.

The server only *verifies* tokens; it never issues them in production. Configure
one of these with environment variables:

  DATAPREP_AUTH_PUBLIC_KEY       PEM public key text (tokens signed with your own key)
  DATAPREP_AUTH_PUBLIC_KEY_FILE  path to that PEM file
  DATAPREP_AUTH_JWKS_URI         JWKS URL of an identity provider (Auth0, Keycloak, ...)

Optional:
  DATAPREP_AUTH_ISSUER           expected "iss" claim (default: dataprep-mcp)
  DATAPREP_AUTH_AUDIENCE         expected "aud" claim (default: dataprep-mcp)
  DATAPREP_AUTH_REQUIRED_SCOPES  comma-separated scopes every token must carry
"""

import os
from pathlib import Path

from fastmcp.server.auth.providers.jwt import JWTVerifier

DEFAULT_ISSUER = "dataprep-mcp"
DEFAULT_AUDIENCE = "dataprep-mcp"


class AuthConfigError(ValueError):
    """The auth environment variables are missing or contradictory."""


def _env(name: str) -> str | None:
    value = os.environ.get(name, "").strip()
    return value or None


def auth_configured() -> bool:
    return any(
        _env(name)
        for name in (
            "DATAPREP_AUTH_PUBLIC_KEY",
            "DATAPREP_AUTH_PUBLIC_KEY_FILE",
            "DATAPREP_AUTH_JWKS_URI",
        )
    )


def verifier_from_env() -> JWTVerifier | None:
    """A token verifier built from the environment, or None when auth is not configured."""
    public_key = _env("DATAPREP_AUTH_PUBLIC_KEY")
    key_file = _env("DATAPREP_AUTH_PUBLIC_KEY_FILE")
    jwks_uri = _env("DATAPREP_AUTH_JWKS_URI")

    if public_key and key_file:
        raise AuthConfigError("Set DATAPREP_AUTH_PUBLIC_KEY or _PUBLIC_KEY_FILE, not both.")
    if key_file:
        path = Path(key_file)
        if not path.is_file():
            raise AuthConfigError(f"Public key file not found: {path}")
        public_key = path.read_text(encoding="utf-8")
    if public_key and jwks_uri:
        raise AuthConfigError("Use a public key or a JWKS URI, not both.")
    if not (public_key or jwks_uri):
        return None

    scopes = [s.strip() for s in (_env("DATAPREP_AUTH_REQUIRED_SCOPES") or "").split(",")]
    return JWTVerifier(
        public_key=public_key,
        jwks_uri=jwks_uri,
        issuer=_env("DATAPREP_AUTH_ISSUER") or DEFAULT_ISSUER,
        audience=_env("DATAPREP_AUTH_AUDIENCE") or DEFAULT_AUDIENCE,
        required_scopes=[s for s in scopes if s] or None,
    )