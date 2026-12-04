"""Start the DataPrep MCP server.

    dataprep-mcp                                   # stdio (Claude Desktop, MCP Inspector)
    dataprep-mcp --transport http --port 8000      # remote: Streamable HTTP at /mcp
"""

import argparse
import ipaddress
import logging
import sys

from dataprep_mcp.server.app import mcp
from dataprep_mcp.server.auth import AuthConfigError, verifier_from_env

log = logging.getLogger("dataprep_mcp")


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="dataprep-mcp", description="DataPrep MCP server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP only (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP only (default 8000)")
    parser.add_argument("--path", default="/mcp", help="HTTP endpoint path (default /mcp)")
    parser.add_argument(
        "--allow-no-auth",
        action="store_true",
        help="HTTP without tokens; only allowed on a loopback host such as 127.0.0.1",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,  # stdout carries the protocol in stdio mode
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)

    if args.transport == "stdio":
        mcp.run()
        return

    try:
        verifier = verifier_from_env()
    except AuthConfigError as exc:
        sys.exit(f"Auth configuration error: {exc}")

    if verifier is not None:
        mcp.auth = verifier
        log.info("Token authentication on")
    elif args.allow_no_auth and is_loopback(args.host):
        log.warning("No authentication: only programs on this computer can connect")
    elif args.allow_no_auth:
        sys.exit("--allow-no-auth only works with a loopback --host such as 127.0.0.1.")
    else:
        sys.exit(
            "HTTP needs authentication. Set DATAPREP_AUTH_PUBLIC_KEY_FILE (see "
            "`dataprep-mcp-auth keys`) or DATAPREP_AUTH_JWKS_URI, or add --allow-no-auth "
            "for local testing."
        )

    mcp.run(transport="http", host=args.host, port=args.port, path=args.path)


if __name__ == "__main__":
    main()