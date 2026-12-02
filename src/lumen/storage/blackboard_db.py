"""DuckDB / In-Memory Tensor Cache (`BlackboardDB`).

Implements PRD Section 2 & Section 9:
- Uses the 64GB system memory pool with DuckDB to store synthetic lesson trajectories,
  AMC verification metrics (entropy, absorption probability, ZPD filter status), and
  Grade checkpoints.
- Maintains an in-memory tensor cache mapping trajectory IDs to pre-computed
  EmbeddingGemma 2 unpooled token matrices `H` ([1, L, 768]) and pooled step tensors
  so PoU Probe training executes directly over hot tensors in < 3 seconds.
- Manages the Sleeping PoU Archive on disk (`models/pou_probes/`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
import torch

try:
    import duckdb
    HAS_DUCKDB = True
except ImportError:
    duckdb = None  # type: ignore[assignment]
    HAS_DUCKDB = False

try:
    from lumen.config import find_models_dir
    DEFAULT_SLEEPING_POU_DIR = find_models_dir() / "pou_probes"
except ImportError:
    DEFAULT_SLEEPING_POU_DIR = Path("models/pou_probes")


class BlackboardDB:
    """In-Memory DuckDB Trajectory Cache & Tensor Blackboard."""

    def __init__(
        self,
        db_path: str = ":memory:",
        sleeping_pou_dir: str | Path | None = None,
    ) -> None:
        if not HAS_DUCKDB:
            raise ImportError(
                "duckdb is required to use BlackboardDB. "
                "Install it with `pip install duckdb` or `pip install -e \".[full]\"`."
            )
        self.db_path = db_path
        self.conn = duckdb.connect(database=self.db_path)
        self.sleeping_pou_dir = Path(sleeping_pou_dir) if sleeping_pou_dir else DEFAULT_SLEEPING_POU_DIR
        self.sleeping_pou_dir.mkdir(parents=True, exist_ok=True)

        # In-memory tensor store keyed by trajectory_id
        self.tensor_cache: dict[int, dict[str, torch.Tensor]] = {}
        self._next_id: int = 1
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trajectories (
                trajectory_id INTEGER PRIMARY KEY,
                pou_id VARCHAR NOT NULL,
                pou_target VARCHAR NOT NULL,
                grade INTEGER NOT NULL,
                is_valid_invariant BOOLEAN NOT NULL,
                steps_json VARCHAR NOT NULL,
                entropy_bits DOUBLE,
                target_absorption_prob DOUBLE,
                dominant_sink VARCHAR,
                passed_amc BOOLEAN,
                created_at DOUBLE
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pou_checkpoints (
                pou_id VARCHAR PRIMARY KEY,
                num_parameters INTEGER,
                epochs INTEGER,
                train_time_sec DOUBLE,
                final_loss DOUBLE,
                pos_mean_score DOUBLE,
                neg_mean_score DOUBLE,
                separation_accuracy DOUBLE,
                weights_path VARCHAR,
                updated_at DOUBLE
            );
            """
        )

    def store_trajectory(
        self,
        pou_id: str,
        pou_target: str,
        grade: int,
        is_valid_invariant: bool,
        steps: list[str],
        unpooled_hidden: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        pooled_steps: torch.Tensor | None = None,
        entropy_bits: float = 0.0,
        target_absorption_prob: float = 1.0,
        dominant_sink: str = "",
        passed_amc: bool = True,
    ) -> int:
        """Insert a synthetic lesson trajectory into DuckDB and cache its pre-computed tensors."""
        tid = self._next_id
        self._next_id += 1

        self.conn.execute(
            """
            INSERT INTO trajectories (
                trajectory_id, pou_id, pou_target, grade, is_valid_invariant,
                steps_json, entropy_bits, target_absorption_prob, dominant_sink,
                passed_amc, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            [
                tid,
                pou_id,
                pou_target,
                int(grade),
                bool(is_valid_invariant),
                json.dumps(steps),
                float(entropy_bits),
                float(target_absorption_prob),
                str(dominant_sink),
                bool(passed_amc),
                time.time(),
            ],
        )

        if unpooled_hidden is not None:
            self.tensor_cache[tid] = {
                "unpooled_hidden": unpooled_hidden.detach(),
                "attention_mask": attention_mask.detach() if attention_mask is not None else None,
                "pooled_steps": pooled_steps.detach() if pooled_steps is not None else None,
            }
        return tid

    def get_verified_tensors_for_pou(
        self,
        pou_id: str,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Retrieve cached (pos_hidden, pos_mask, neg_hidden, neg_mask) for a given PoU ID."""
        rows = self.conn.execute(
            """
            SELECT trajectory_id, is_valid_invariant
            FROM trajectories
            WHERE pou_id = ? AND passed_amc = TRUE
            ORDER BY trajectory_id ASC;
            """,
            [pou_id],
        ).fetchall()

        pos_h, pos_m, neg_h, neg_m = [], [], [], []
        for tid, is_valid in rows:
            cached = self.tensor_cache.get(tid)
            if cached is None or cached.get("unpooled_hidden") is None:
                continue
            h = cached["unpooled_hidden"]
            m = cached["attention_mask"]
            if m is None:
                m = torch.ones(h.shape[:-1], dtype=torch.bool, device=h.device)
            if is_valid:
                pos_h.append(h)
                pos_m.append(m)
            else:
                neg_h.append(h)
                neg_m.append(m)

        return pos_h, pos_m, neg_h, neg_m

    def record_pou_checkpoint(
        self,
        pou_id: str,
        num_parameters: int,
        epochs: int,
        train_time_sec: float,
        final_loss: float,
        pos_mean_score: float,
        neg_mean_score: float,
        separation_accuracy: float,
        probe_module: torch.nn.Module | None = None,
    ) -> Path:
        """Record trained PoU probe metrics in DuckDB and archive weights to disk."""
        weights_path = self.sleeping_pou_dir / f"{pou_id}.pt"
        if probe_module is not None:
            torch.save(probe_module.state_dict(), weights_path)

        self.conn.execute(
            """
            INSERT OR REPLACE INTO pou_checkpoints (
                pou_id, num_parameters, epochs, train_time_sec, final_loss,
                pos_mean_score, neg_mean_score, separation_accuracy, weights_path, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            [
                pou_id,
                int(num_parameters),
                int(epochs),
                float(train_time_sec),
                float(final_loss),
                float(pos_mean_score),
                float(neg_mean_score),
                float(separation_accuracy),
                str(weights_path),
                time.time(),
            ],
        )
        return weights_path

    def summary_stats(self) -> dict[str, Any]:
        total_traj = self.conn.execute("SELECT COUNT(*) FROM trajectories;").fetchone()[0]
        verified_traj = self.conn.execute(
            "SELECT COUNT(*) FROM trajectories WHERE passed_amc = TRUE;"
        ).fetchone()[0]
        checkpoints = self.conn.execute(
            "SELECT pou_id, train_time_sec, separation_accuracy FROM pou_checkpoints ORDER BY pou_id;"
        ).fetchall()
        return {
            "total_trajectories": total_traj,
            "verified_trajectories": verified_traj,
            "cached_tensors_in_ram": len(self.tensor_cache),
            "checkpoints": [
                {"pou_id": r[0], "train_time_sec": r[1], "separation_accuracy": r[2]}
                for r in checkpoints
            ],
        }
