import pytest

from dataprep_mcp.__main__ import is_loopback, main
from dataprep_mcp.auth_cli import make_token, write_keys
from dataprep_mcp.server.auth import AuthConfigError, auth_configured, verifier_from_env

AUTH_VARS = [
    "DATAPREP_AUTH_PUBLIC_KEY",
    "DATAPREP_AUTH_PUBLIC_KEY_FILE",
    "DATAPREP_AUTH_JWKS_URI",
    "DATAPREP_AUTH_ISSUER",
    "DATAPREP_AUTH_AUDIENCE",
    "DATAPREP_AUTH_REQUIRED_SCOPES",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in AUTH_VARS:
        monkeypatch.delenv(name, raising=False)


def test_no_auth_configured():
    assert not auth_configured()
    assert verifier_from_env() is None


def test_public_key_file(tmp_path, monkeypatch):
    _, public = write_keys(tmp_path)
    monkeypatch.setenv("DATAPREP_AUTH_PUBLIC_KEY_FILE", str(public))
    monkeypatch.setenv("DATAPREP_AUTH_REQUIRED_SCOPES", "datasets, admin")
    verifier = verifier_from_env()
    assert verifier is not None and auth_configured()
    assert verifier.required_scopes == ["datasets", "admin"]


async def test_token_round_trip(tmp_path, monkeypatch):
    private, public = write_keys(tmp_path)
    monkeypatch.setenv("DATAPREP_AUTH_PUBLIC_KEY_FILE", str(public))
    verifier = verifier_from_env()
    token = make_token(private, "alice", scopes=["datasets"])
    access = await verifier.verify_token(token)
    assert access is not None and access.claims["sub"] == "alice"
    # A token for another audience is refused.
    assert await verifier.verify_token(make_token(private, "alice", audience="other")) is None


def test_conflicting_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPREP_AUTH_PUBLIC_KEY", "x")
    monkeypatch.setenv("DATAPREP_AUTH_PUBLIC_KEY_FILE", str(tmp_path / "k.pem"))
    with pytest.raises(AuthConfigError, match="not both"):
        verifier_from_env()


def test_missing_key_file(tmp_path, monkeypatch):
    monkeypatch.setenv("DATAPREP_AUTH_PUBLIC_KEY_FILE", str(tmp_path / "nope.pem"))
    with pytest.raises(AuthConfigError, match="not found"):
        verifier_from_env()


def test_loopback_detection():
    assert is_loopback("127.0.0.1") and is_loopback("localhost") and is_loopback("::1")
    assert not is_loopback("0.0.0.0") and not is_loopback("example.com")


def test_http_refuses_to_start_without_auth():
    with pytest.raises(SystemExit, match="needs authentication"):
        main(["--transport", "http"])
    with pytest.raises(SystemExit, match="loopback"):
        main(["--transport", "http", "--host", "0.0.0.0", "--allow-no-auth"])