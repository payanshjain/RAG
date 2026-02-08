from datetime import datetime, timezone
from typing import Dict, Any


def enrich_document_metadata(
    base: Dict[str, Any],
    source: str,
) -> Dict[str, Any]:
    return {
        **base,
        "source": source,
        "ingested_at": datetime.now(timezone.utc).isoformat(),  # FIX: not deprecated
    }