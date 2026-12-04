"""Development helper: create a signing key pair and issue tokens for testing.

    dataprep-mcp-auth keys --out keys
    dataprep-mcp-auth token --key keys/private.pem --subject alice

In production an identity provider issues tokens; the server only needs the
public key (or the provider's JWKS URL). Never commit the private key.
"""

import argparse
import sys
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastmcp.server.auth.providers.jwt import RSAKeyPair
from pydantic import SecretStr

from dataprep_mcp.server.auth import DEFAULT_AUDIENCE, DEFAULT_ISSUER


def write_keys(out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    public_pem = private.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    private_path, public_path = out / "private.pem", out / "public.pem"
    private_path.write_bytes(private_pem)
    public_path.write_bytes(public_pem)
    return private_path, public_path


def make_token(
    key_file: Path,
    subject: str,
    *,
    issuer: str = DEFAULT_ISSUER,
    audience: str = DEFAULT_AUDIENCE,
    scopes: list[str] | None = None,
    hours: float = 8,
) -> str:
    private_pem = key_file.read_bytes()
    private = serialization.load_pem_private_key(private_pem, password=None)
    public_pem = private.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    pair = RSAKeyPair(private_key=SecretStr(private_pem.decode()), public_key=public_pem.decode())
    return pair.create_token(
        subject=subject,
        issuer=issuer,
        audience=audience,
        scopes=scopes or [],
        expires_in_seconds=int(hours * 3600),
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dataprep-mcp-auth", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    keys = sub.add_parser("keys", help="create private.pem and public.pem")
    keys.add_argument("--out", type=Path, default=Path("keys"))

    token = sub.add_parser("token", help="print a signed token for a user")
    token.add_argument("--key", type=Path, default=Path("keys/private.pem"))
    token.add_argument("--subject", required=True, help="user name the server will see")
    token.add_argument("--issuer", default=DEFAULT_ISSUER)
    token.add_argument("--audience", default=DEFAULT_AUDIENCE)
    token.add_argument("--scope", action="append", default=[], help="repeatable")
    token.add_argument("--hours", type=float, default=8)

    args = parser.parse_args(argv)
    if args.command == "keys":
        private_path, public_path = write_keys(args.out)
        print(f"Wrote {private_path} (keep secret) and {public_path}", file=sys.stderr)
    else:
        print(
            make_token(
                args.key,
                args.subject,
                issuer=args.issuer,
                audience=args.audience,
                scopes=args.scope,
                hours=args.hours,
            )
        )


if __name__ == "__main__":
    main()