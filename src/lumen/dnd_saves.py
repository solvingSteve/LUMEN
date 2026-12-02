"""Persistent server-side save slots for LUMEN D&D 5e (2024) SRD 5.2.1 campaigns."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
from typing import Any

SAVE_SCHEMA_VERSION = "1.0"
DEFAULT_SAVES_DIR = Path(__file__).resolve().parent.parent.parent / "saves" / "dnd"
_SAVE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$")
MAX_SAVE_BYTES = 10 * 1024 * 1024


def resolve_saves_dir(saves_dir: Path | str | None = None) -> Path:
    """Resolve and ensure the D&D saved games directory exists."""
    env_dir = os.environ.get("LUMEN_DND_SAVES_DIR")
    raw = saves_dir if saves_dir is not None else (env_dir or DEFAULT_SAVES_DIR)
    path = Path(raw)
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def validate_save_id(save_id: str) -> str:
    """Validate that a save_id is safe for single-file storage under saves_dir."""
    sid = (save_id or "").strip()
    if not _SAVE_ID_RE.match(sid):
        raise ValueError(f"Invalid save_id: {save_id!r}")
    return sid


def _safe_save_path(saves_dir: Path, save_id: str) -> Path:
    sid = validate_save_id(save_id)
    base = saves_dir.resolve()
    target = (base / f"{sid}.json").resolve()
    if target.parent != base:
        raise ValueError(f"Unsafe save_id path: {save_id!r}")
    return target


def generate_save_id(slot_name: str) -> str:
    """Generate a URL-safe unique save_id from a human slot name."""
    slug = re.sub(r"[^a-z0-9_-]+", "_", (slot_name or "").strip().lower()).strip("_-")
    slug = slug[:36] or "campaign"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    return f"{slug}_{stamp}_{secrets.token_hex(2)}"


def _validate_campaign(campaign: Any) -> dict[str, Any]:
    if not isinstance(campaign, dict) or not isinstance(campaign.get("party"), list):
        raise ValueError("Campaign payload must be a JSON object containing a 'party' list.")
    return campaign


def _extract_metadata(
    save_id: str,
    slot_name: str,
    notes: str,
    saved_at: str,
    campaign: dict[str, Any],
    file_size_bytes: int = 0,
) -> dict[str, Any]:
    camp = _validate_campaign(campaign)
    party_summary = [
        {
            "name": str(h.get("name") or "Hero"),
            "className": str(h.get("className") or ""),
            "level": int(h.get("level") or 1),
            "hp": int(h.get("hp") if h.get("hp") is not None else 0),
            "maxHp": int(h.get("maxHp") if h.get("maxHp") is not None else 0),
        }
        for h in camp.get("party", [])
        if isinstance(h, dict)
    ]

    turns = camp.get("turns") if isinstance(camp.get("turns"), list) else []
    last_action = ""
    if turns and isinstance(turns[-1], dict):
        raw_last = str(turns[-1].get("action") or turns[-1].get("dmText") or "").strip()
        last_action = raw_last[:140]

    combatants = camp.get("combatants") if isinstance(camp.get("combatants"), list) else []

    return {
        "save_id": save_id,
        "slot_name": slot_name,
        "notes": notes,
        "saved_at": saved_at,
        "schema_version": SAVE_SCHEMA_VERSION,
        "campaign_id": str(camp.get("id") or ""),
        "campaign_title": str(camp.get("title") or "Untitled Campaign"),
        "setting": str(camp.get("setting") or ""),
        "round": int(camp.get("round") or 1),
        "turn_count": len(turns),
        "combatant_count": len(combatants),
        "party_summary": party_summary,
        "last_action": last_action,
        "file_size_bytes": int(file_size_bytes),
    }


def _normalize_loaded_payload(
    raw_obj: Any,
    fallback_save_id: str,
    file_size_bytes: int,
    fallback_mtime: float,
) -> dict[str, Any]:
    if not isinstance(raw_obj, dict):
        raise ValueError("Save file must contain a JSON object.")

    # Legacy raw campaign JSON fallback
    if "campaign" not in raw_obj and isinstance(raw_obj.get("party"), list):
        campaign = raw_obj
        saved_at = (
            datetime.fromtimestamp(fallback_mtime, tz=timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z")
        )
        title = str(campaign.get("title") or "Imported Campaign")
        rnd = int(campaign.get("round") or 1)
        meta = _extract_metadata(
            fallback_save_id,
            f"{title} — Round {rnd}",
            "",
            saved_at,
            campaign,
            file_size_bytes=file_size_bytes,
        )
        return {
            "schema_version": SAVE_SCHEMA_VERSION,
            "meta": meta,
            "campaign": campaign,
            "dice_history": [],
        }

    campaign = _validate_campaign(raw_obj.get("campaign"))
    raw_meta = raw_obj.get("meta") if isinstance(raw_obj.get("meta"), dict) else {}
    saved_at = str(
        raw_meta.get("saved_at")
        or datetime.fromtimestamp(fallback_mtime, tz=timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )
    title = str(campaign.get("title") or "D&D Campaign")
    rnd = int(campaign.get("round") or 1)
    slot_name = str(raw_meta.get("slot_name") or f"{title} — Round {rnd}").strip()
    notes = str(raw_meta.get("notes") or "").strip()
    meta = _extract_metadata(
        fallback_save_id,
        slot_name,
        notes,
        saved_at,
        campaign,
        file_size_bytes=file_size_bytes,
    )
    dice_history = raw_obj.get("dice_history") if isinstance(raw_obj.get("dice_history"), list) else []
    return {
        "schema_version": str(raw_obj.get("schema_version") or SAVE_SCHEMA_VERSION),
        "meta": meta,
        "campaign": campaign,
        "dice_history": dice_history,
    }


def list_saved_games(saves_dir: Path | str | None = None) -> list[dict[str, Any]]:
    """Return metadata for all saved games sorted newest-first."""
    base = resolve_saves_dir(saves_dir)
    entries: list[tuple[str, float, dict[str, Any]]] = []
    for path in base.glob("*.json"):
        if not path.is_file():
            continue
        try:
            sid = validate_save_id(path.stem)
            stat = path.stat()
            raw_obj = json.loads(path.read_text(encoding="utf-8"))
            normalized = _normalize_loaded_payload(
                raw_obj,
                fallback_save_id=sid,
                file_size_bytes=stat.st_size,
                fallback_mtime=stat.st_mtime,
            )
            meta = normalized["meta"]
            entries.append((str(meta.get("saved_at") or ""), float(stat.st_mtime), meta))
        except Exception:
            continue

    entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in entries]


def save_game(
    campaign: dict[str, Any],
    *,
    slot_name: str = "",
    notes: str = "",
    save_id: str | None = None,
    dice_history: list[dict[str, Any]] | None = None,
    saves_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Atomically save a D&D campaign state to disk and return its metadata."""
    camp = _validate_campaign(campaign)
    base = resolve_saves_dir(saves_dir)

    if save_id is not None:
        sid = validate_save_id(str(save_id))
    else:
        sid = generate_save_id(slot_name or str(camp.get("title") or "save"))

    target = _safe_save_path(base, sid)
    slot_label = (slot_name or "").strip() or f"{camp.get('title') or 'D&D Campaign'} — Round {camp.get('round') or 1}"
    saved_at = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    meta = _extract_metadata(sid, slot_label, (notes or "").strip(), saved_at, camp)

    payload = {
        "schema_version": SAVE_SCHEMA_VERSION,
        "meta": meta,
        "campaign": camp,
        "dice_history": list(dice_history or []),
    }
    raw_bytes = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
    if len(raw_bytes) > MAX_SAVE_BYTES:
        raise ValueError(f"Save payload exceeds MAX_SAVE_BYTES ({MAX_SAVE_BYTES} bytes).")

    tmp_path = base / f".{sid}.{secrets.token_hex(4)}.tmp"
    try:
        tmp_path.write_bytes(raw_bytes)
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    meta["file_size_bytes"] = target.stat().st_size
    return meta


def load_saved_game(save_id: str, *, saves_dir: Path | str | None = None) -> dict[str, Any]:
    """Load a full saved campaign bundle by save_id."""
    base = resolve_saves_dir(saves_dir)
    target = _safe_save_path(base, save_id)
    if not target.is_file():
        raise FileNotFoundError(f"Saved game not found: {save_id}")

    stat = target.stat()
    raw_obj = json.loads(target.read_text(encoding="utf-8"))
    return _normalize_loaded_payload(
        raw_obj,
        fallback_save_id=validate_save_id(save_id),
        file_size_bytes=stat.st_size,
        fallback_mtime=stat.st_mtime,
    )


def delete_saved_game(save_id: str, *, saves_dir: Path | str | None = None) -> dict[str, Any]:
    """Delete a saved game JSON file by save_id."""
    base = resolve_saves_dir(saves_dir)
    sid = validate_save_id(save_id)
    target = _safe_save_path(base, sid)
    if not target.is_file():
        raise FileNotFoundError(f"Saved game not found: {save_id}")
    target.unlink()
    return {"deleted": True, "save_id": sid}
