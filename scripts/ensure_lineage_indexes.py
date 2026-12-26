#!/usr/bin/env python3
"""Add the lineage payload indexes to EXISTING Skyrim memory collections.

`ensure_collections()` only indexes collections it creates, and never modifies
existing ones. This is the explicit, opt-in way to index collections that
already hold data. It only ADDS payload indexes: no points, vectors or payloads
change.

Dry run by default: reports what is missing and exits. Pass --apply to create.

    ~/mmk-venv/bin/python scripts/ensure_lineage_indexes.py            # report only
    ~/mmk-venv/bin/python scripts/ensure_lineage_indexes.py --apply    # create

Host defaults to QDRANT_HOST / QDRANT_REST_PORT (see .env.example); the API key is read from QDRANT_API_KEY (launch-progeny.sh sets it
from ~/.mmk/qdrant_api_key).

Note (Qdrant docs): indexes created after data was ingested do not give the
HNSW graph its filter-aware links until the index is rebuilt. Existing points
also do not gain a playthrough_id/chunk_id; give them the "legacy" label with a
separate, explicit migration. For a collection you are about to recreate (e.g.
the 15d migration), prefer creating it fresh: ensure_collections() then indexes
it before any data is written.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from qdrant_client import AsyncQdrantClient

from progeny.src import qdrant_client as mmk_qdrant
from shared.config import qdrant_api_key, qdrant_https


async def run(host: str, port: int, apply: bool) -> int:
    # The key (QDRANT_API_KEY, never printed) and plain-HTTP setting are the app's own: the dedicated Qdrant needs the key.
    client = AsyncQdrantClient(host=host, port=port, api_key=qdrant_api_key(), https=qdrant_https(), check_compatibility=False)
    print(f"Qdrant at {host}:{port}  ({'APPLY' if apply else 'dry run'})\n")
    try:
        existing = {c.name for c in (await client.get_collections()).collections}
    except Exception as exc:  # noqa: BLE001 - a CLI reports any connectivity failure
        print(f"Cannot reach Qdrant: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    total_missing = 0
    for collection in mmk_qdrant.PAYLOAD_INDEXES:
        if collection not in existing:
            print(f"{collection}: not found "
                  "(ensure_collections() will create it with these indexes)")
            continue
        try:
            points = (await client.get_collection(collection)).points_count
            missing = await mmk_qdrant.missing_payload_indexes(collection, client)
        except Exception as exc:  # noqa: BLE001 - a CLI reports any read failure
            print(f"{collection}: could not read ({type(exc).__name__}: {exc})", file=sys.stderr)
            return 1

        if not missing:
            print(f"{collection}: {points} points, all lineage indexes present")
            continue
        total_missing += len(missing)
        print(f"{collection}: {points} points, missing indexes: {', '.join(missing)}")
        if apply:
            created = await mmk_qdrant.ensure_payload_indexes(collection, client)
            print(f"  created: {', '.join(created) or '(none)'}")

    if total_missing and not apply:
        print("\nNothing changed. Re-run with --apply to create the missing indexes.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default=os.environ.get("QDRANT_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("QDRANT_REST_PORT", "6333")))
    parser.add_argument("--apply", action="store_true",
                        help="create the missing indexes (default: report only)")
    args = parser.parse_args()
    return asyncio.run(run(args.host, args.port, args.apply))


if __name__ == "__main__":
    sys.exit(main())
