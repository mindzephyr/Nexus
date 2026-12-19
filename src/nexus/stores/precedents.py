"""Store 3: verdict ledger as precedent.

Only deterministic code holds a reference to this class; no agent tool reaches it. Each record's
digest is kept in the separate SQLite ledger and checked on every read, so a precedent edited or
inserted directly in Qdrant (memory poisoning) is dropped instead of reaching a prompt.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from typing import Any

from qdrant_client import models as q

from nexus.config import Settings
from nexus.memory.ledger import Ledger
from nexus.models import Playbook, Verdict
from nexus.stores.embeddings import Embedder
from nexus.stores.filings import ensure_collection, open_qdrant

COLLECTION = "verdict_precedents"
log = logging.getLogger("nexus.precedents")


def _digest(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _point_id(signal_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"nexus:{signal_id}"))


class PrecedentStore:
    def __init__(self, settings: Settings, embedder: Embedder, ledger: Ledger) -> None:
        self.embedder, self.ledger = embedder, ledger
        self.client = open_qdrant(settings, "qdrant_precedents")
        ensure_collection(self.client, COLLECTION, {
            "playbook": q.PayloadSchemaType.KEYWORD, "verdict": q.PayloadSchemaType.KEYWORD,
            "outcome_realized": q.PayloadSchemaType.BOOL,
        }, remote=bool(settings.qdrant_url))

    def close(self) -> None:
        self.client.close()

    def record(
        self, signal_id: str, *, playbook: Playbook, setup: str, ticker: str, verdict: Verdict,
        reasoning: str, decided_on: str,
    ) -> None:
        payload = {
            "signal_id": signal_id, "playbook": str(playbook), "setup": setup, "ticker": ticker,
            "verdict": str(verdict), "reasoning": reasoning, "decided_on": decided_on,
            "outcome_realized": False, "pnl_5d": None,
        }
        self.client.upsert(COLLECTION, [q.PointStruct(
            id=_point_id(signal_id), vector=self.embedder.documents([f"{setup} {reasoning}"])[0], payload=payload
        )])
        self.ledger.set_precedent_digest(signal_id, _digest(payload))

    def backfill(self, signal_id: str, pnl_5d: float) -> bool:
        points = self.client.retrieve(COLLECTION, [_point_id(signal_id)])
        if not points or not self._trusted(points[0].payload or {}):
            return False
        payload = {**(points[0].payload or {}), "outcome_realized": True, "pnl_5d": round(pnl_5d, 5)}
        self.client.set_payload(COLLECTION, payload, points=[_point_id(signal_id)])
        self.ledger.set_precedent_digest(signal_id, _digest(payload))
        return True

    def losing_precedents(self, playbook: Playbook, query: str, limit: int = 3) -> list[dict[str, Any]]:
        hits = self.client.query_points(
            COLLECTION, query=self.embedder.query(query), limit=limit,
            query_filter=q.Filter(must=[
                q.FieldCondition(key="playbook", match=q.MatchValue(value=str(playbook))),
                q.FieldCondition(key="outcome_realized", match=q.MatchValue(value=True)),
                q.FieldCondition(key="pnl_5d", range=q.Range(lt=0)),
            ]),
        ).points
        return [h.payload for h in hits if h.payload and self._trusted(h.payload)]

    def _trusted(self, payload: dict[str, Any]) -> bool:
        ok = self.ledger.precedent_digest(str(payload.get("signal_id"))) == _digest(payload)
        if not ok:
            log.warning("dropping precedent %s: digest mismatch", payload.get("signal_id"))
        return ok
