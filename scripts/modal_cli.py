#!/usr/bin/env python3
"""Thin Modal CLI launcher that honors SSL_CERT_FILE when grpclib runs behind a TLS proxy."""

from __future__ import annotations

import os


def main() -> None:
    ca_file = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    if ca_file and os.path.exists(ca_file):
        import certifi

        certifi.where = lambda: ca_file  # type: ignore[assignment]

    from modal.__main__ import main as modal_main

    modal_main()


if __name__ == "__main__":
    main()
