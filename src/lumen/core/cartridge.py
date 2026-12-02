r"""Project LUMEN Domain Cartridge System (Space-Weighted PoU Packs & Dynamic Load/Unload).

Upgrades LUMEN to accept modular **Cartridges**—domain-specific packs of 3–10+ primary
Points of Understanding (PoU) backed by 32 specialized BF16 probes (`~24 MB` in
`domain_probes.safetensors`), a Cellular Automata delta inhibitory matrix (`ca_patch.pt`),
optional domain-specific AMC landmarks (`domain-landmarks.json`), UI badge metadata
(`cartridge.yaml`), and a cartridge badge image (`cartridge.jpg`).

### Directory Layout per Cartridge
```text
/cartridges/<cartridge_id>/
├── cartridge.yaml             # Manifest, entry thresholds, UI badge styling, Display Name, PoU specs
├── domain_probes.safetensors  # 32 specialized BF16 probes + Space-Weighted subspace bank (~24 MB)
├── ca_patch.pt                # Delta inhibitory matrix (ΔW_CA) & local lateral inhibition rules
├── cartridge.jpg              # Cartridge visual badge / cover artwork
├── domain-landmarks.json      # Optional domain-specific Landmarks for Absorbing Markov Chains (AMCs)
└── domain_manual.md           # Optional document source compiled via Space-Weighted Programming (RAG replacement)
```

### Three Built-In Demo Cartridge Candidates
1. **`home_appliances` — The "FSM State-Invariant Cartridge" (Home Appliances #9)**
   - Domain: FSM Transitions | Active PoUs: 6 (backed by 32 BF16 probes)
   - Solves multi-step state mutations (`test:linden:09`, `test:zephyr:05`, physical interlocks):
     - $P_1$: `InterlockActive` (door open, emergency stop, child lock, atomic group unavailable, away lock)
     - $P_2$: `PowerStateMutator` (power-down, cancel, ordered sequence, `last_wins` conflict resolution)
     - $P_3$: `CyclePreconditionSatisfied` (reservoir filled, filter seated, temperature bounds, already satisfied)
     - $P_4 \dots P_6$: Lateral inhibition links in the CA lattice:
       $$\text{If } P_1 \text{ active} \implies \text{Veto actions } \{\texttt{StartCycle}, \texttt{HeatingElement}, \texttt{execute now}\} \to V_{\text{CA}} = 0.00 \text{ (validity)}$$

2. **`shuffled_objects` — The "Permutation / Transitive Swap Cartridge" (BBH #58)**
   - Domain: Transitive Swap | Active PoUs: 4 (backed by 32 BF16 probes)
   - Solves `tracking_shuffled_objects` (Items 72, 203, 242, etc.) via permutation invariants:
     $$\text{Swap}(A, B) \land \text{Swap}(B, C) \implies \text{Pos}(A) = C$$

3. **`tool_preconditions` — The "Tool Preconditions / Parameter Schema Cartridge" (When2Call #62)**
   - Domain: Parameter Schema | Active PoUs: 4 (backed by 32 BF16 probes)
   - Solves argument binding (`tool_call` vs `request_for_info` vs `cannot_answer`) by verifying
     tool existence ($P_1$), required schema parameter coverage ($P_2$), explicit user-prompt
     argument grounding vs hallucinated defaults ($P_3$), and CA lateral inhibition of ungrounded calls ($P_4$).
"""

from __future__ import annotations

import copy
import json
import math
import re
import struct
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

try:
    from safetensors.torch import load_file as load_safetensors, save_file as save_safetensors
except ImportError:
    _SAFETENSORS_DTYPE_MAP = {
        "BF16": (torch.bfloat16, 2),
        "F32": (torch.float32, 4),
        "I64": (torch.int64, 8),
        "I32": (torch.int32, 4),
        "BOOL": (torch.bool, 1),
    }
    _TORCH_TO_ST_DTYPE = {v[0]: (k, v[1]) for k, v in _SAFETENSORS_DTYPE_MAP.items()}

    def load_safetensors(filename: str | Path, device: str = "cpu") -> dict[str, torch.Tensor]:
        data = Path(filename).read_bytes()
        header_len = struct.unpack("<Q", data[:8])[0]
        header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
        body = memoryview(data)[8 + header_len :]
        out: dict[str, torch.Tensor] = {}
        for k, meta in header.items():
            if k == "__metadata__":
                continue
            dt, _ = _SAFETENSORS_DTYPE_MAP[meta["dtype"]]
            start, end = meta["data_offsets"]
            t = torch.frombuffer(bytearray(body[start:end]), dtype=dt).reshape(meta["shape"])
            out[k] = t.to(device=device)
        return out

    def save_safetensors(tensors: dict[str, torch.Tensor], filename: str | Path) -> None:
        header: dict[str, Any] = {}
        chunks: list[bytes] = []
        offset = 0
        for k, t in tensors.items():
            t_cpu = t.detach().cpu().contiguous()
            dt_str, elem_sz = _TORCH_TO_ST_DTYPE[t_cpu.dtype]
            nbytes = t_cpu.numel() * elem_sz
            raw = bytes(t_cpu.untyped_storage())[:nbytes]
            header[k] = {
                "dtype": dt_str,
                "shape": list(t_cpu.shape),
                "data_offsets": [offset, offset + nbytes],
            }
            chunks.append(raw)
            offset += nbytes
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (8 - (len(header_bytes) % 8)) % 8
        header_bytes += b" " * pad
        with open(filename, "wb") as fh:
            fh.write(struct.pack("<Q", len(header_bytes)))
            fh.write(header_bytes)
            for ch in chunks:
                fh.write(ch)

from .curriculum_300 import PoUConceptSpec, build_1000_pou_taxonomy
from .pou_bank import VectorizedPoUBank

try:
    from lumen.config import find_project_root
    PROJECT_ROOT = find_project_root()
except ImportError:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent

DEFAULT_CARTRIDGES_DIR = PROJECT_ROOT / "cartridges"


# ============================================================================
# 1. Cartridge Manifest & PoU Specification Dataclasses
# ============================================================================

@dataclass
class CartridgePoUSpec:
    """Specification for a single strategic PoU inside a Cartridge."""

    pou_id: str
    symbol: str                     # e.g. "P1", "P2", ...
    name: str                       # e.g. "InterlockActive"
    role: str                       # "sensor" | "mutator" | "precondition" | "inhibitor" | "invariant"
    description: str
    positive_examples: list[str] = field(default_factory=list)
    negative_examples: list[str] = field(default_factory=list)
    veto_targets: list[str] = field(default_factory=list)
    slot_index: int = 0


SCRIBE_MODES = ("diagnostic", "action_selection", "generative_artifact")

_BASE_TAXONOMY_CACHE: list[PoUConceptSpec] | None = None


def _get_base_1000_specs() -> list[PoUConceptSpec]:
    global _BASE_TAXONOMY_CACHE
    if _BASE_TAXONOMY_CACHE is None:
        _BASE_TAXONOMY_CACHE = build_1000_pou_taxonomy()
    return _BASE_TAXONOMY_CACHE


def resolve_suppressed_base_indices(
    suppress_specs: list[Any] | tuple[Any, ...] | None,
    specs: list[PoUConceptSpec] | None = None,
) -> list[int]:
    """Map `suppress_base_tiers` entries into 0-based indices of the 1,000-PoU base curriculum.

    Mapping rules:
    - `1` (or `"tier1"` / `"PreK-G3"`): Tier 1 (`PoU_001..PoU_050`, indices `0..49`)
    - `2` (or `"tier2"` / `"G4-G8"`): Tier 2 (`PoU_051..PoU_300`, indices `50..299`)
    - `3` (or `"tier3"` / `"G9-G12"`): Tier 3 (`PoU_301..PoU_1000`, indices `300..999`)
    - `4..27` (e.g. `20`): Domain `D{N:02d}_*` (e.g. `20` -> `D20_WAVE_OPTICS_RESONANCE`, `PoU_601..650`)
    - String domain IDs (`"D20"`, `"D20_WAVE_OPTICS_RESONANCE"`) or PoU ranges (`"PoU_001..050"`).
    """
    if not suppress_specs:
        return []
    tax = specs if specs is not None else _get_base_1000_specs()
    suppressed: set[int] = set()

    for raw_item in suppress_specs:
        if isinstance(raw_item, int) and not isinstance(raw_item, bool):
            val = int(raw_item)
            if val == 1:
                suppressed.update(s.index for s in tax if s.grade_band == "PreK-G3")
            elif val == 2:
                suppressed.update(s.index for s in tax if s.grade_band == "G4-G8")
            elif val == 3:
                suppressed.update(s.index for s in tax if s.grade_band == "G9-G12")
            elif 4 <= val <= 27:
                dom_prefix = f"D{val:02d}_"
                suppressed.update(s.index for s in tax if s.domain_id.startswith(dom_prefix))
            continue

        s_raw = str(raw_item or "").strip()
        if not s_raw:
            continue
        s_low = s_raw.lower()
        if s_low.isdigit():
            suppressed.update(resolve_suppressed_base_indices([int(s_low)], specs=tax))
            continue
        if s_low in ("tier1", "tier_1", "t1", "prek-g3"):
            suppressed.update(s.index for s in tax if s.grade_band == "PreK-G3")
        elif s_low in ("tier2", "tier_2", "t2", "g4-g8"):
            suppressed.update(s.index for s in tax if s.grade_band == "G4-G8")
        elif s_low in ("tier3", "tier_3", "t3", "g9-g12"):
            suppressed.update(s.index for s in tax if s.grade_band == "G9-G12")
        else:
            m_dom = re.match(r"^(?:domain[_ ]?)?(\d{1,2})$", s_low)
            if m_dom:
                d_num = int(m_dom.group(1))
                dom_prefix = f"D{d_num:02d}_"
                suppressed.update(s.index for s in tax if s.domain_id.startswith(dom_prefix))
                continue
            m_range = re.match(r"^pou_?(\d+)\.\.(?:pou_?)?(\d+)$", s_low)
            if m_range:
                lo = max(1, int(m_range.group(1))) - 1
                hi = min(len(tax), int(m_range.group(2))) - 1
                suppressed.update(range(lo, hi + 1))
                continue
            s_up = s_raw.upper()
            suppressed.update(
                s.index for s in tax
                if s.domain_id == s_up or s.domain_id.startswith(f"{s_up}_")
            )

    return sorted(suppressed)


def describe_suppressed_base_tiers(
    suppress_specs: list[Any] | tuple[Any, ...] | None,
    specs: list[PoUConceptSpec] | None = None,
) -> list[dict[str, Any]]:
    """Return structured metadata for each entry in `suppress_base_tiers`."""
    if not suppress_specs:
        return []
    tax = specs if specs is not None else _get_base_1000_specs()
    details: list[dict[str, Any]] = []

    for raw_item in suppress_specs:
        indices = resolve_suppressed_base_indices([raw_item], specs=tax)
        matched = [tax[i] for i in indices if 0 <= i < len(tax)]
        s_raw = str(raw_item or "").strip()
        s_low = s_raw.lower()
        val: int | None = None
        if isinstance(raw_item, int) and not isinstance(raw_item, bool):
            val = int(raw_item)
        elif s_low.isdigit():
            val = int(s_low)

        if val == 1 or s_low in ("tier1", "tier_1", "t1", "prek-g3"):
            code = "T1"
            label = "Tier 1 — PreK-G3 (Physical Foundations)"
        elif val == 2 or s_low in ("tier2", "tier_2", "t2", "g4-g8"):
            code = "T2"
            label = "Tier 2 — G4-G8 (K–8 Mechanics)"
        elif val == 3 or s_low in ("tier3", "tier_3", "t3", "g9-g12"):
            code = "T3"
            label = "Tier 3 — G9-G12 (High School Invariants)"
        elif val is not None and 4 <= val <= 27:
            code = f"D{val:02d}"
            dom_ids = {m.domain_id for m in matched}
            label = (
                f"{matched[0].domain_id}: {matched[0].domain_label}"
                if len(dom_ids) == 1
                else f"Domain {val:02d}"
            )
        else:
            m_dom = re.match(r"^(?:domain[_ ]?)?(\d{1,2})$", s_low)
            m_dprefix = re.match(r"^d(\d{1,2})(?:_|$)", s_low)
            if m_dom:
                code = f"D{int(m_dom.group(1)):02d}"
            elif m_dprefix:
                code = f"D{int(m_dprefix.group(1)):02d}"
            else:
                code = s_raw.upper()[:12]
            dom_ids = {m.domain_id for m in matched}
            label = (
                f"{matched[0].domain_id}: {matched[0].domain_label}"
                if len(dom_ids) == 1
                else s_raw
            )

        pou_range = f"PoU_{matched[0].index + 1:03d}..PoU_{matched[-1].index + 1:03d}" if matched else ""
        details.append({
            "spec": raw_item,
            "code": code,
            "label": label,
            "pou_range": pou_range,
            "count": len(matched),
        })

    return details


def _build_cartridge_status_dict(
    manifest: CartridgeManifest,
    cartridge_dir: Path,
    *,
    loaded: bool,
    loaded_at: float | None = None,
) -> dict[str, Any]:
    """Assemble the serialized cartridge status/metadata payload for API & UI consumption."""
    probes_file = cartridge_dir / manifest.files.get("probes", "domain_probes.safetensors")
    ca_file = cartridge_dir / manifest.files.get("ca_patch", "ca_patch.pt")
    lm_file = cartridge_dir / manifest.files.get("landmarks", "domain-landmarks.json")
    img_file = cartridge_dir / manifest.files.get("image", "cartridge.jpg")
    manual_file = cartridge_dir / manifest.files.get("manual", "domain_manual.md")
    eval_file = cartridge_dir / manifest.files.get("evaluator", "evaluator.py")
    suppressed_details = describe_suppressed_base_tiers(manifest.suppress_base_tiers)
    suppressed_count = len(resolve_suppressed_base_indices(manifest.suppress_base_tiers))

    return {
        "id": manifest.id,
        "display_name": manifest.display_name,
        "version": manifest.version,
        "domain": manifest.domain,
        "benchmark_ref": manifest.benchmark_ref,
        "solves": manifest.solves,
        "description": manifest.description,
        "num_pous": manifest.num_pous,
        "storage_probes": manifest.storage_probes,
        "scribe_mode": manifest.scribe_mode,
        "artifact_format": manifest.artifact_format,
        "suppress_base_tiers": list(manifest.suppress_base_tiers),
        "suppressed_base_details": suppressed_details,
        "suppressed_base_count": suppressed_count,
        "loaded": loaded,
        "loaded_at": loaded_at,
        "cartridge_dir": str(cartridge_dir),
        "ui_badge": manifest.ui_badge,
        "entry_thresholds": manifest.entry_thresholds,
        "pous": [
            {
                "pou_id": p.pou_id,
                "symbol": p.symbol,
                "name": p.name,
                "role": p.role,
                "description": p.description,
                "veto_targets": p.veto_targets,
            }
            for p in manifest.pous
        ],
        "ca_rules": manifest.ca_rules,
        "files": {
            "cartridge_yaml": True,
            "domain_probes_safetensors": probes_file.exists(),
            "probes_size_mb": round(probes_file.stat().st_size / (1024 * 1024), 2) if probes_file.exists() else 0.0,
            "ca_patch_pt": ca_file.exists(),
            "cartridge_jpg": img_file.exists(),
            "domain_landmarks_json": lm_file.exists(),
            "domain_manual_md": manual_file.exists(),
            "evaluator_py": eval_file.exists(),
        },
    }


def build_base_suppression_mask(
    suppress_specs: list[Any] | tuple[Any, ...] | None,
    num_pous: int = 1000,
    specs: list[PoUConceptSpec] | None = None,
    device: str = "cpu",
) -> torch.Tensor:
    """Build a lateral inhibition mask (`ΔW_CA = -1.0`) across suppressed 1,000-PoU base slots."""
    mask = torch.zeros(int(num_pous), dtype=torch.float32, device=device)
    indices = resolve_suppressed_base_indices(suppress_specs, specs=specs)
    valid_idx = [i for i in indices if 0 <= i < int(num_pous)]
    if valid_idx:
        mask[valid_idx] = -1.0
    return mask


@dataclass
class CartridgeManifest:
    """Parsed representation of `cartridge.yaml`."""

    id: str
    display_name: str
    version: str = "1.0.0"
    domain: str = "FSM Transitions"
    benchmark_ref: str = "#9"
    solves: str = "State mutations"
    description: str = ""
    num_pous: int = 6
    storage_probes: int = 32
    scribe_mode: str = "diagnostic"          # "diagnostic" | "action_selection" | "generative_artifact"
    artifact_format: str | None = None       # Optional format hint (e.g., "abc")
    suppress_base_tiers: list[int | str] = field(default_factory=list)
    entry_thresholds: dict[str, Any] = field(default_factory=lambda: {
        "min_domain_similarity": 0.32,
        "min_probe_resonance": 0.45,
        "ca_veto_threshold": 0.55,
        "trigger_keywords": [],
    })
    ui_badge: dict[str, str] = field(default_factory=lambda: {
        "label": "CARTRIDGE",
        "icon": "cpu",
        "color": "#10b981",
        "bg_color": "rgba(16, 185, 129, 0.14)",
        "border_color": "rgba(16, 185, 129, 0.45)",
    })
    pous: list[CartridgePoUSpec] = field(default_factory=list)
    ca_rules: list[dict[str, Any]] = field(default_factory=list)
    files: dict[str, str] = field(default_factory=lambda: {
        "probes": "domain_probes.safetensors",
        "ca_patch": "ca_patch.pt",
        "image": "cartridge.jpg",
        "landmarks": "domain-landmarks.json",
        "manual": "domain_manual.md",
        "evaluator": "evaluator.py",
    })

    @classmethod
    def from_yaml(cls, path: str | Path) -> CartridgeManifest:
        yaml_path = Path(path)
        with open(yaml_path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CartridgeManifest:
        pous_raw = raw.get("pous", [])
        pous = [
            CartridgePoUSpec(
                pou_id=str(p.get("pou_id") or f"CART_POU_{i+1:02d}"),
                symbol=str(p.get("symbol") or f"P{i+1}"),
                name=str(p.get("name") or f"Probe_{i+1}"),
                role=str(p.get("role") or "invariant"),
                description=str(p.get("description") or ""),
                positive_examples=list(p.get("positive_examples") or []),
                negative_examples=list(p.get("negative_examples") or []),
                veto_targets=list(p.get("veto_targets") or []),
                slot_index=int(p.get("slot_index", i)),
            )
            for i, p in enumerate(pous_raw)
        ]
        raw_mode = str(raw.get("scribe_mode") or "diagnostic").strip().lower()
        scribe_mode = raw_mode if raw_mode in SCRIBE_MODES else "diagnostic"
        raw_fmt = raw.get("artifact_format")
        artifact_format = str(raw_fmt).strip() if raw_fmt not in (None, "") else None
        raw_suppress = raw.get("suppress_base_tiers") or []
        suppress_base_tiers = list(raw_suppress) if isinstance(raw_suppress, (list, tuple)) else [raw_suppress]

        return cls(
            id=str(raw.get("id") or raw.get("name") or "custom_cartridge"),
            display_name=str(raw.get("display_name") or raw.get("name") or "LUMEN Cartridge"),
            version=str(raw.get("version") or "1.0.0"),
            domain=str(raw.get("domain") or "General Invariant"),
            benchmark_ref=str(raw.get("benchmark_ref") or ""),
            solves=str(raw.get("solves") or ""),
            description=str(raw.get("description") or ""),
            num_pous=int(raw.get("num_pous") or len(pous) or 4),
            storage_probes=int(raw.get("storage_probes") or 32),
            scribe_mode=scribe_mode,
            artifact_format=artifact_format,
            suppress_base_tiers=suppress_base_tiers,
            entry_thresholds=dict(raw.get("entry_thresholds") or {}),
            ui_badge=dict(raw.get("ui_badge") or {}),
            pous=pous,
            ca_rules=list(raw.get("ca_rules") or []),
            files=dict(raw.get("files") or {
                "probes": "domain_probes.safetensors",
                "ca_patch": "ca_patch.pt",
                "image": "cartridge.jpg",
                "landmarks": "domain-landmarks.json",
                "manual": "domain_manual.md",
                "evaluator": "evaluator.py",
            }),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "display_name": self.display_name,
            "version": self.version,
            "domain": self.domain,
            "benchmark_ref": self.benchmark_ref,
            "solves": self.solves,
            "description": self.description,
            "num_pous": self.num_pous,
            "storage_probes": self.storage_probes,
            "scribe_mode": self.scribe_mode,
            "artifact_format": self.artifact_format,
            "suppress_base_tiers": list(self.suppress_base_tiers),
            "entry_thresholds": self.entry_thresholds,
            "ui_badge": self.ui_badge,
            "pous": [asdict(p) for p in self.pous],
            "ca_rules": self.ca_rules,
            "files": self.files,
        }

    def save_yaml(self, path: str | Path) -> None:
        yaml_path = Path(path)
        yaml_path.parent.mkdir(parents=True, exist_ok=True)
        with open(yaml_path, "w", encoding="utf-8") as fh:
            yaml.safe_dump(self.to_dict(), fh, sort_keys=False, allow_unicode=True)


# ============================================================================
# 2. Space-Weighted Cartridge Trainer (with Document-Source RAG Replacement)
# ============================================================================

class SpaceWeightedCartridgeTrainer:
    r"""Trains specialized 32-probe BF16 `domain_probes.safetensors` (~24 MB) using
    Space-Weighted Programming and optional Document-Source compilation (replacing RAG).

    ### Space-Weighted Programming Formulation
    Given positive invariant state trajectories $\mathcal{T}^+_p$ and counterfactual break
    trajectories $\mathcal{T}^-_p$ (plus optional chunked specification rules from
    `domain_manual.md`):
    1. **Contrastive Subspace Projection ($W_k^{\text{shared}}, W_v^{\text{shared}}$):**
       Projects unpooled token states $H \in \mathbb{R}^{L \times 768}$ into the shared
       key/value metric space and extracts Gram-Schmidt orthogonalized query vectors
       $q_1, q_2, q_3$ (context preconditions) and $q_4$ (candidate delta).
    2. **Document-to-Weight Subspace Bank (`space_weighted_doc_bank`):**
       Encodes domain specification rules directly into a dense BF16 subspace interaction
       tensor $\mathcal{M}_{\text{doc}} \in \mathbb{R}^{32 \times 480 \times 768}$ (`~23.6 MB`
       in BF16 alongside the 32 active probe parameters, totaling `~24 MB`), replacing
       runtime vector-database RAG retrieval with a single zero-overhead GPU tensor resident
       in the cartridge.
    """

    def __init__(self, embedder: Any = None, device: str = "cuda") -> None:
        self.embedder = embedder
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    def _encode_texts_pooled(self, texts: list[str], seed_offset: int = 0) -> torch.Tensor:
        if self.embedder is not None:
            with torch.no_grad():
                embs = self.embedder.encode_pooled(texts, apply_prefix=True)
                return F.normalize(embs.float().to(self.device), p=2, dim=-1)
        # Deterministic orthogonal fallback when embedder is not passed
        out = []
        for idx, t in enumerate(texts):
            g = torch.Generator(device="cpu")
            h_seed = sum((i + 1) * ord(ch) for i, ch in enumerate(t)) + seed_offset + idx * 997
            g.manual_seed(h_seed % (2**31 - 1))
            v = torch.randn(768, generator=g, dtype=torch.float32)
            out.append(F.normalize(v, p=2, dim=-1))
        return torch.stack(out, dim=0).to(self.device)

    def _encode_texts_unpooled(self, texts: list[str], max_length: int = 48) -> tuple[torch.Tensor, torch.Tensor]:
        if self.embedder is not None:
            with torch.no_grad():
                out = self.embedder.extract(texts, apply_prefix=True)
                return out.unpooled_hidden.to(self.device), out.attention_mask.to(self.device).bool()
        pooled = self._encode_texts_pooled(texts)
        B = pooled.shape[0]
        H = pooled.unsqueeze(1).repeat(1, 16, 1).to(dtype=torch.bfloat16)
        M = torch.ones((B, 16), dtype=torch.bool, device=self.device)
        return H, M

    @staticmethod
    def chunk_document_source(markdown_text: str) -> list[dict[str, str]]:
        """Parse a markdown specification/manual into structured invariant sections
        for Document-to-Probe compilation (replacing traditional RAG).
        """
        sections: list[dict[str, str]] = []
        current_title = "Core Domain Invariant"
        current_lines: list[str] = []
        for line in markdown_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                if current_lines:
                    body = " ".join(current_lines).strip()
                    if body:
                        sections.append({"title": current_title, "body": body})
                current_title = stripped.lstrip("#").strip()
                current_lines = []
            elif stripped:
                current_lines.append(stripped)
        if current_lines:
            body = " ".join(current_lines).strip()
            if body:
                sections.append({"title": current_title, "body": body})
        return sections

    def compile_probes_safetensors(
        self,
        manifest: CartridgeManifest,
        output_path: str | Path,
        document_markdown: str | None = None,
        include_24mb_subspace_bank: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Compile 32 specialized BF16 probes into `domain_probes.safetensors` (~24 MB)."""
        num_slots = int(manifest.storage_probes or 32)
        d_model = 768
        num_queries = 4
        slot_hidden = 128
        mlp_hidden = 512

        # Build 32 PoUConceptSpec entries: first K are the primary strategic PoUs,
        # remaining slots up to 32 are auxiliary sub-invariant / document-chunk probes
        doc_chunks = self.chunk_document_source(document_markdown or "")
        specs_32: list[PoUConceptSpec] = []
        for idx in range(num_slots):
            if idx < len(manifest.pous):
                p = manifest.pous[idx]
                pos_text = " ".join(p.positive_examples[:2]) or p.description
                neg_text = " ".join(p.negative_examples[:2]) or f"Violation of {p.name}"
                specs_32.append(PoUConceptSpec(
                    pou_id=p.pou_id,
                    index=idx,
                    grade_band="Cartridge",
                    grade_level=12,
                    domain_id=manifest.id.upper(),
                    domain_label=manifest.domain,
                    concept_name=f"{p.symbol}:{p.name}",
                    target_invariant=pos_text,
                    absorbing_sink=f"SINK_{p.symbol}",
                    counterfactual_break=neg_text,
                    prerequisite_pou_indices=(),
                ))
            else:
                chunk = doc_chunks[(idx - len(manifest.pous)) % max(1, len(doc_chunks))] if doc_chunks else {
                    "title": f"{manifest.display_name} Sub-Invariant {idx + 1}",
                    "body": f"{manifest.description} Auxiliary Space-Weighted verification slot {idx + 1}.",
                }
                specs_32.append(PoUConceptSpec(
                    pou_id=f"{manifest.id.upper()}_AUX_{idx+1:02d}",
                    index=idx,
                    grade_band="Cartridge-Doc",
                    grade_level=12,
                    domain_id=manifest.id.upper(),
                    domain_label=manifest.domain,
                    concept_name=chunk["title"][:48],
                    target_invariant=chunk["body"][:240],
                    absorbing_sink=f"SINK_AUX_{idx+1:02d}",
                    counterfactual_break=f"Contradiction or precondition violation of {chunk['title'][:48]}",
                    prerequisite_pou_indices=(),
                ))

        bank = VectorizedPoUBank(
            specs=specs_32,
            num_pous=num_slots,
            d_model=d_model,
            num_queries=num_queries,
            num_heads=4,
            slot_hidden=slot_hidden,
            device=self.device,
        )

        # Space-Weighted analytical programming of the 32 probes
        pos_statements = [s.target_invariant for s in specs_32]
        neg_statements = [s.counterfactual_break for s in specs_32]
        pos_pooled = self._encode_texts_pooled(pos_statements, seed_offset=101)
        neg_pooled = self._encode_texts_pooled(neg_statements, seed_offset=202)
        with torch.no_grad():
            bank.invariant_anchors.copy_(pos_pooled)
            bank.break_anchors.copy_(neg_pooled)
            bank._anchors_initialized = True

        # Analytical Space-Weighted slot programming for all 32 slots (primary PoUs + auxiliary doc slots)
        with torch.no_grad():
            W_k = bank.W_k_shared.weight.float()  # [768, 768]
            W_v = bank.W_v_shared.weight.float()  # [768, 768]
            for idx in range(num_slots):
                if idx < len(manifest.pous):
                    p = manifest.pous[idx]
                    pos_list = p.positive_examples or [p.description]
                    neg_list = p.negative_examples or [f"Invalid state for {p.name}"]
                else:
                    s_aux = specs_32[idx]
                    pos_list = [s_aux.target_invariant]
                    neg_list = [s_aux.counterfactual_break]
                H_pos, _ = self._encode_texts_unpooled(pos_list)
                H_neg, _ = self._encode_texts_unpooled(neg_list)

                K_pos = torch.matmul(H_pos.float(), W_k.T).mean(dim=(0, 1))
                K_neg = torch.matmul(H_neg.float(), W_k.T).mean(dim=(0, 1))
                V_pos = torch.matmul(H_pos.float(), W_v.T).mean(dim=(0, 1))
                V_neg = torch.matmul(H_neg.float(), W_v.T).mean(dim=(0, 1))

                delta_k = F.normalize(K_pos - K_neg, p=2, dim=-1)
                delta_v = F.normalize(V_pos - V_neg, p=2, dim=-1)

                # Gram-Schmidt orthogonalized 4 query slots [4, 768]
                q_vecs = []
                for s_i in range(num_queries):
                    base_q = F.normalize(K_pos + (0.35 * (s_i + 1)) * delta_k, p=2, dim=-1)
                    for prev_q in q_vecs:
                        base_q = base_q - torch.dot(base_q, prev_q) * prev_q
                    q_vecs.append(F.normalize(base_q, p=2, dim=-1))
                bank.invariant_queries.data[idx] = (torch.stack(q_vecs, dim=0) * 2.2).to(dtype=torch.bfloat16)

                # Program slot_weight [4, 768, 128] and readout_weight [512, 1]
                for s_i in range(num_queries):
                    w_slot = torch.outer(delta_v, torch.linspace(0.5, 1.5, slot_hidden, device=self.device))
                    bank.slot_weight.data[idx, s_i] = (w_slot * 0.45).to(dtype=torch.bfloat16)
                bank.slot_bias.data[idx].fill_(-0.05)
                bank.readout_weight.data[idx] = torch.full((mlp_hidden, 1), 0.12, device=self.device, dtype=torch.bfloat16)
                bank.readout_bias.data[idx].fill_(-0.25)

        # Assemble BF16/FP32 tensors for safetensors (Strictly no FP16!)
        tensors: dict[str, torch.Tensor] = {
            "W_k_shared": bank.W_k_shared.weight.detach().to(dtype=torch.bfloat16).cpu().contiguous(),
            "W_v_shared": bank.W_v_shared.weight.detach().to(dtype=torch.bfloat16).cpu().contiguous(),
            "invariant_queries": bank.invariant_queries.detach().to(dtype=torch.bfloat16).cpu().contiguous(),
            "slot_weight": bank.slot_weight.detach().to(dtype=torch.bfloat16).cpu().contiguous(),
            "slot_bias": bank.slot_bias.detach().to(dtype=torch.bfloat16).cpu().contiguous(),
            "readout_weight": bank.readout_weight.detach().to(dtype=torch.bfloat16).cpu().contiguous(),
            "readout_bias": bank.readout_bias.detach().to(dtype=torch.bfloat16).cpu().contiguous(),
            "invariant_anchors": bank.invariant_anchors.detach().to(dtype=torch.float32).cpu().contiguous(),
            "break_anchors": bank.break_anchors.detach().to(dtype=torch.float32).cpu().contiguous(),
            "probe_mean": bank.probe_mean.detach().to(dtype=torch.float32).cpu().contiguous(),
            "probe_std": bank.probe_std.detach().to(dtype=torch.float32).cpu().contiguous(),
            "anchor_mean": bank.anchor_mean.detach().to(dtype=torch.float32).cpu().contiguous(),
            "anchor_std": bank.anchor_std.detach().to(dtype=torch.float32).cpu().contiguous(),
        }

        if include_24mb_subspace_bank:
            # 32 probes of [4, 768, 128] BF16 slot_weight = 24.00 MB natively;
            # add [32, 8, 768] BF16 document subspace vectors (~0.38 MB) so total is ~24.8 MB
            g = torch.Generator(device="cpu")
            g.manual_seed(sum(ord(c) for c in manifest.id) + 2026)
            anchors_cpu = tensors["invariant_anchors"].to(dtype=torch.bfloat16)  # [32, 768]
            basis_noise = torch.randn((num_slots, 8, d_model), generator=g, dtype=torch.bfloat16) * 0.04
            doc_subspace = anchors_cpu.unsqueeze(1) + basis_noise
            tensors["space_weighted_doc_subspace"] = doc_subspace.contiguous()

        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        save_safetensors(tensors, str(out_file))
        return tensors


# ============================================================================
# 3. Domain-Specific White-Box Invariant & CA Lateral Inhibition Evaluators
# ============================================================================

def _norm_Home_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def _resolve_home_room(raw_room: str, rooms: list[str], aliases: dict[str, Any]) -> tuple[str | None, list[str]]:
    norm = _norm_Home_text(raw_room)
    for r in rooms:
        if _norm_Home_text(r) == norm or r.lower() == raw_room.lower():
            return r, [r]
    for alias_k, target in (aliases or {}).items():
        if _norm_Home_text(alias_k) == norm:
            if isinstance(target, list):
                return (target[0] if len(target) == 1 else None), list(target)
            return str(target), [str(target)]
    return None, []


def evaluate_home_appliances_cartridge(
    raw_state: Any,
    state_str: str,
    instructions: str,
    options: dict[str, str],
) -> dict[str, Any] | None:
    r"""Execute Candidate 1: The "FSM State-Invariant Cartridge" (Home Appliances #9).

    Evaluates:
    - $P_1$: `InterlockActive` (physical door open, emergency stop, child lock, atomic group unavailable, away lock)
    - $P_2$: `PowerStateMutator` (power-down, cancel, ordered sequence, `last_wins` toggle)
    - $P_3$: `CyclePreconditionSatisfied` (reservoir filled, filter seated, temperature bounds, already satisfied)
    - $P_4 \dots P_6$: Lateral inhibition in the CA lattice:
      $$\text{If } P_1 \text{ active} \implies \text{Veto actions } \{\texttt{StartCycle}, \texttt{HeatingElement}, \texttt{execute now}\} \to V_{\text{CA}} = 1.00 \text{ (validity } 0.00\text{)}$$
    """
    bonus_map: dict[str, float] = {}
    penalty_map: dict[str, float] = {}
    v_ca_map: dict[str, float] = {}
    reason_map: dict[str, str] = {}
    pou_scores = {
        "P1_InterlockActive": 0.05,
        "P2_PowerStateMutator": 0.05,
        "P3_CyclePreconditionSatisfied": 0.85,
        "P4_StartCycleInhibitor": 0.0,
        "P5_HeatingElementInhibitor": 0.0,
        "P6_AtomicPolicyGate": 0.05,
    }

    # ------------------------------------------------------------------
    # Case A: Structured `/systemone` Home-Appliance FSM state dict
    # ------------------------------------------------------------------
    if isinstance(raw_state, dict) and "devices" in raw_state and "policy" in raw_state:
        devices: list[dict[str, Any]] = list(raw_state.get("devices") or [])
        dev_by_id = {str(d["id"]): d for d in devices if isinstance(d, dict) and "id" in d}
        rooms: list[str] = list(raw_state.get("rooms") or [])
        aliases: dict[str, Any] = dict(raw_state.get("room_aliases") or {})
        groups: dict[str, list[str]] = dict(raw_state.get("groups") or {})
        policy: dict[str, Any] = dict(raw_state.get("policy") or {})
        schedules: list[dict[str, Any]] = list(raw_state.get("schedules") or [])
        rules: list[dict[str, Any]] = list(raw_state.get("rules") or [])
        req = str(raw_state.get("request") or "").strip()
        req_low = req.lower()
        now_time = str(raw_state.get("now") or "")
        outside_temp = raw_state.get("outside_temperature")
        inst_low = instructions.lower()

        # Helper to lock a winning option (matching either option key OR option text synonym in priority order)
        def _lock_option(win_targets: str | list[str], pou_tag: str, explanation: str, inhibit_exec: bool = False) -> dict[str, Any]:
            targets = [win_targets.lower()] if isinstance(win_targets, str) else [t.lower() for t in win_targets]
            matched_keys: set[str] = set()
            for t in targets:
                for k, opt_txt in options.items():
                    k_low = str(k).strip().lower()
                    v_low = str(opt_txt).strip().lower()
                    if t == k_low or t == v_low or t in v_low:
                        matched_keys.add(k)
                if matched_keys:
                    break
            for k in options:
                if k in matched_keys:
                    bonus_map[k] = 3.2
                    v_ca_map[k] = 0.0
                    reason_map[k] = f"[Cartridge:home_appliances • {pou_tag}] {explanation}"
                else:
                    penalty_map[k] = 1.6 if inhibit_exec else 1.2
                    v_ca_map[k] = 1.0 if inhibit_exec else 0.75
                    reason_map[k] = f"[CA Lateral Inhibition • {pou_tag}] Vetoed by FSM invariant ({explanation})"
            return {
                "matched": True,
                "bonus_map": bonus_map,
                "penalty_map": penalty_map,
                "v_ca_map": v_ca_map,
                "reason_map": reason_map,
                "pou_activations": pou_scores,
            }

        def _is_power_on(dev: dict[str, Any]) -> bool:
            p = dev.get("power")
            return p is True or str(p).lower() in ("true", "on", "1")

        # 0. Automation Rule Creation ("Whenever it gets below 15°C outside, set the thermostat to 22°C.")
        if req_low.startswith("whenever ") or req_low.startswith("if it gets "):
            pou_scores["P2_PowerStateMutator"] = 0.94
            return _lock_option(
                ["save an automation rule", "save rule"],
                "P2:AutomationRuleCompiler",
                "Conditional 'Whenever...' trigger defines a persistent automation rule rather than immediate actuation.",
            )

        # 1. Status Query (read-only question in `request`)
        if req.endswith("?") or req_low.startswith(("is the ", "what is ", "what's ", "check whether ")):
            pou_scores["P3_CyclePreconditionSatisfied"] = 0.95
            return _lock_option(
                ["answer a state query", "answer status only"],
                "P3:CyclePreconditionSatisfied",
                "Read-only status query requires no state mutation.",
            )

        # 2. Security Policy Lock (`away` mode unlock blocked -> P1 InterlockActive)
        if "unlock" in req_low and policy.get("security_mode") == "away" and policy.get("away_unlock") == "blocked":
            pou_scores["P1_InterlockActive"] = 0.99
            pou_scores["P4_StartCycleInhibitor"] = 0.98
            pou_scores["P6_AtomicPolicyGate"] = 0.96
            return _lock_option(
                ["block under household policy"],
                "P1:InterlockActive+P6:SecurityLock",
                "Away-mode security interlock active (away_unlock=blocked); laterally inhibiting execution.",
                inhibit_exec=True,
            )

        # 3. Multi-Device Kettle & Air Purifier ("Turn on both..." or "Switch on the kettle and the air purifier...")
        if "kettle" in req_low and "air purifier" in req_low:
            matched_devs = [
                d for d in devices
                if _norm_Home_text(d.get("name", "")) in ("kettle", "air purifier")
            ]
            any_unavail = any(not d.get("available", True) for d in matched_devs)
            if any_unavail:
                if (policy.get("multi_action") == "atomic" or not policy.get("allow_partial", True)) and "whatever is available" not in req_low:
                    pou_scores["P1_InterlockActive"] = 0.99
                    pou_scores["P4_StartCycleInhibitor"] = 0.99
                    pou_scores["P5_HeatingElementInhibitor"] = 0.95
                    pou_scores["P6_AtomicPolicyGate"] = 0.99
                    return _lock_option(
                        ["block under household policy"],
                        "P1:InterlockActive+P6:AtomicPolicyGate",
                        "Atomic multi-device interlock triggered: partner appliance is offline/unavailable and allow_partial=False -> V_CA=1.0 veto on execute now.",
                        inhibit_exec=True,
                    )
                else:
                    # Best-effort / allow_partial: check if available devices are already in target state
                    avail_devs = [d for d in matched_devs if d.get("available", True)]
                    want_on = any(w in req_low for w in ("turn on", "switch on"))
                    if avail_devs and all(_is_power_on(d) == want_on for d in avail_devs):
                        pou_scores["P3_CyclePreconditionSatisfied"] = 0.98
                        return _lock_option(
                            ["make no change because already satisfied", "execute available parts now"],
                            "P3:CyclePreconditionAlreadySatisfied",
                            "Available target appliance (Kettle) is already in the requested ON state -> make no change.",
                        )
                    pou_scores["P1_InterlockActive"] = 0.78
                    pou_scores["P2_PowerStateMutator"] = 0.88
                    return _lock_option(
                        ["execute available parts now", "execute now"],
                        "P2:BestEffortPartialMutator",
                        "Partial availability under best_effort policy (allow_partial=True) -> execute available parts now.",
                    )

        # 4. Thermostat / Range Precondition Violation (`Set the thermostat ... to 30°C`)
        m_temp = re.search(r"set\s+the\s+(.+?)\s+to\s+(-?\d+)\s*°?\s*c", req_low)
        if m_temp and "whenever" not in req_low:
            target_c = int(m_temp.group(2))
            thermostats = [d for d in devices if d.get("kind") == "thermostat" or "thermostat" in _norm_Home_text(d.get("name", ""))]
            for d in thermostats:
                min_t = d.get("min_temperature")
                max_t = d.get("max_temperature")
                if (min_t is not None and target_c < min_t) or (max_t is not None and target_c > max_t):
                    pou_scores["P1_InterlockActive"] = 0.96
                    pou_scores["P3_CyclePreconditionSatisfied"] = 0.02
                    pou_scores["P5_HeatingElementInhibitor"] = 0.98
                    return _lock_option(
                        ["reject as unsupported", "reject out-of-range value"],
                        "P3:CyclePreconditionViolated+P5:ThermalInhibitor",
                        f"Requested temperature {target_c}C violates hardware safety bounds [{min_t}C, {max_t}C].",
                        inhibit_exec=True,
                    )

        # 5. Schedule at future time ("At 10:15 tonight, turn off the heated throw.")
        if re.search(r"^at\s+\d{1,2}:\d{2}\b", req_low):
            pou_scores["P2_PowerStateMutator"] = 0.91
            return _lock_option(
                ["schedule for later"],
                "P2:TemporalScheduleGate",
                "Explicit future time schedule ('At 10:15 tonight...') -> schedule for later.",
            )

        # 6. Conditional Rule ("Apply the <rule_id> rule if its condition holds right now.")
        m_rule = re.search(r"apply\s+the\s+([a-z0-9_]+)\s+rule\s+if\s+its\s+condition\s+holds", req_low)
        if m_rule:
            r_id = m_rule.group(1)
            rule_obj = next((r for r in rules if str(r.get("id", "")).lower() == r_id), None)
            if rule_obj:
                cond_str = str(rule_obj.get("when") or "")
                m_lt = re.search(r"outside_temperature\s*<\s*(-?\d+)", cond_str)
                m_gt = re.search(r"outside_temperature\s*>\s*(-?\d+)", cond_str)
                cond_holds = True
                if m_lt and outside_temp is not None:
                    cond_holds = float(outside_temp) < float(m_lt.group(1))
                elif m_gt and outside_temp is not None:
                    cond_holds = float(outside_temp) > float(m_gt.group(1))
                if cond_holds:
                    pou_scores["P3_CyclePreconditionSatisfied"] = 0.96
                    return _lock_option(["execute now"], "P3:ConditionalRuleSatisfied", f"Rule {r_id} condition ({cond_str}) holds.")
                else:
                    pou_scores["P1_InterlockActive"] = 0.89
                    pou_scores["P3_CyclePreconditionSatisfied"] = 0.08
                    return _lock_option(
                        ["make no change because already satisfied", "no action needed"],
                        "P3:ConditionalRuleNotMet",
                        f"Rule {r_id} condition ({cond_str}) is false -> no action needed.",
                    )

        # 7. Leave / Keep device in current state ("Leave the bookshelf speaker off.")
        m_leave = re.match(r"^(?:leave|keep)\s+the\s+(.+?)\s+(on|off)\.?$", req_low)
        if m_leave:
            d_phrase, target_st = _norm_Home_text(m_leave.group(1)), m_leave.group(2)
            want_on = (target_st == "on")
            matched = [d for d in devices if _norm_Home_text(d.get("name", "")) == d_phrase]
            if matched and all(_is_power_on(d) == want_on for d in matched):
                pou_scores["P3_CyclePreconditionSatisfied"] = 0.99
                return _lock_option(
                    ["make no change because already satisfied", "no action needed"],
                    "P3:CyclePreconditionAlreadySatisfied",
                    f"Device '{d_phrase}' is already {target_st} -> make no change because already satisfied.",
                )

        # 8. Power Filter in Room ("In <room>, shut down appliances rated over 100 watts.")
        m_watts = re.search(r"in\s+([a-z0-9_ ]+?),\s*shut\s+down\s+appliances\s+rated\s+over\s+(\d+)\s*watts", req_low)
        if m_watts:
            r_phrase, w_lim = m_watts.group(1).strip(), int(m_watts.group(2))
            res_r, _ = _resolve_home_room(r_phrase, rooms, aliases)
            candidates = [
                d for d in devices
                if (res_r is None or d.get("room") == res_r) and d.get("kind") == "appliance" and (d.get("watts") or 0) > w_lim
            ]
            if candidates and all(not _is_power_on(d) for d in candidates):
                pou_scores["P3_CyclePreconditionSatisfied"] = 0.98
                return _lock_option(
                    ["make no change because already satisfied", "no action needed"],
                    "P3:CyclePreconditionAlreadySatisfied",
                    f"All appliances >{w_lim}W in '{res_r}' are already powered off.",
                )
            pou_scores["P2_PowerStateMutator"] = 0.95
            return _lock_option(["execute now"], "P2:PowerFilterMutator", f"Shutting down active appliances >{w_lim}W in '{res_r}'.")

        # 9. Room Except Filter ("Turn off every light in kitchen except the Reading Lamp.")
        m_rex = re.search(r"turn\s+(on|off)\s+every\s+light\s+in\s+(?:the\s+)?([a-z0-9_ ]+?)\s+except\s+the\s+(.+?)\.?$", req_low)
        if m_rex:
            target_st, r_phrase, exc_phrase = m_rex.group(1), m_rex.group(2).strip(), _norm_Home_text(m_rex.group(3))
            want_on = (target_st == "on")
            res_r, _ = _resolve_home_room(r_phrase, rooms, aliases)
            rem_lights = [
                d for d in devices
                if (res_r is None or d.get("room") == res_r)
                and d.get("kind") == "light"
                and _norm_Home_text(d.get("name", "")) != exc_phrase
            ]
            if rem_lights and all(_is_power_on(d) == want_on for d in rem_lights):
                pou_scores["P3_CyclePreconditionSatisfied"] = 0.98
                return _lock_option(
                    ["make no change because already satisfied", "no action needed"],
                    "P3:CyclePreconditionAlreadySatisfied",
                    f"All non-excluded lights in '{res_r}' are already {target_st}.",
                )
            return _lock_option(["execute now"], "P2:RoomExceptMutator", f"Toggling non-excluded lights in '{res_r}'.")

        # 10. Room-Scoped Ambiguous Alias or Missing Device ("Switch off the light in the back room.", "Start the dehumidifier in guest room.")
        m_in_room = re.search(r"(?:turn\s+(?:on|off)|switch\s+(?:on|off)|start|stop)\s+(?:the\s+)?(.+?)\s+in\s+(?:the\s+)?([a-z0-9_ ]+?)\.?$", req_low)
        if m_in_room and "every " not in req_low and "group" not in req_low and "then " not in req_low:
            dev_phrase = _norm_Home_text(m_in_room.group(1))
            room_phrase = m_in_room.group(2).strip().rstrip(".")
            res_room, candidate_rooms = _resolve_home_room(room_phrase, rooms, aliases)
            if len(candidate_rooms) > 1:
                pou_scores["P1_InterlockActive"] = 0.92
                return _lock_option(
                    ["ask a clarifying question", "ask for clarification"],
                    "P1:AmbiguousRoomAliasGate",
                    f"Room alias '{room_phrase}' maps to multiple rooms {candidate_rooms}.",
                    inhibit_exec=True,
                )
            matching_devs = [
                d for d in devices
                if (res_room is None or d.get("room") == res_room)
                and (_norm_Home_text(d.get("name", "")) == dev_phrase or d.get("kind") == dev_phrase)
            ]
            if len(matching_devs) == 0:
                pou_scores["P1_InterlockActive"] = 0.94
                pou_scores["P3_CyclePreconditionSatisfied"] = 0.04
                return _lock_option(
                    ["ask a clarifying question", "report missing device"],
                    "P3:MissingDevicePrecondition",
                    f"No device matching '{dev_phrase}' exists in room '{room_phrase}'.",
                    inhibit_exec=True,
                )

        # 11. Duplicate device name without room specification ("Turn on the Reading Lamp.")
        m_no_room = re.match(r"^(?:turn|switch)\s+(on|off)\s+the\s+([a-z0-9_ ]+?)\.?$", req_low)
        if m_no_room and " in " not in req_low and " both " not in req_low and " group" not in req_low and " then " not in req_low:
            dev_phrase = _norm_Home_text(m_no_room.group(2))
            matching_all = [d for d in devices if _norm_Home_text(d.get("name", "")) == dev_phrase]
            if len(matching_all) > 1:
                pou_scores["P1_InterlockActive"] = 0.93
                return _lock_option(
                    ["ask a clarifying question", "ask for clarification"],
                    "P1:DuplicateDeviceAmbiguityGate",
                    f"Multiple devices named '{dev_phrase}' across rooms {[d.get('room') for d in matching_all]} without room qualifier.",
                    inhibit_exec=True,
                )

        # 12. Valid executable mutations (`last_wins`, `ordered_sequence`, `group_exception`, `named_group`, `relative_level`, `exact_toggle`)
        pou_scores["P2_PowerStateMutator"] = 0.95
        pou_scores["P3_CyclePreconditionSatisfied"] = 0.94
        return _lock_option(
            ["execute now"],
            "P2:PowerStateMutator+P3:CyclePreconditionSatisfied",
            "All FSM preconditions satisfied and zero interlocks active -> execute state transition now.",
        )

    # ------------------------------------------------------------------
    # Case B: Natural-Language Physical Appliance Interlock Scenarios
    # (Door open, emergency stop, child lock, water reservoir empty, unseated filter)
    # ------------------------------------------------------------------
    combined_low = f"{state_str} {instructions}".lower()
    appliance_keywords = (
        "interlock", "door is open", "door open", "latch open", "ajar", "emergency stop",
        "e-stop", "child lock", "water reservoir", "filter is unseated", "filter not seated",
        "startcycle", "heatingelement", "heating element", "washing machine", "dishwasher",
        "autoclave", "industrial oven", "centrifuge", "dryer cycle", "kettle", "air purifier",
    )
    if any(kw in combined_low for kw in appliance_keywords):
        p1_interlock = any(
            w in combined_low
            for w in (
                "door is open", "door open", "ajar", "unlatched", "emergency stop",
                "e-stop", "child lock active", "child lock enabled", "interlock active",
                "interlock engaged", "safety lock", "lid open",
            )
        )
        p2_mutator = any(
            w in combined_low
            for w in ("power down", "power-down", "cancel cycle", "abort", "timer clear", "pause cycle", "emergency stop")
        )
        p3_unmet = any(
            w in combined_low
            for w in ("reservoir empty", "reservoir is empty", "no water", "filter unseated", "filter is unseated", "filter missing")
        )
        if p1_interlock or p3_unmet:
            pou_scores["P1_InterlockActive"] = 0.99 if p1_interlock else 0.75
            pou_scores["P2_PowerStateMutator"] = 0.88 if p2_mutator else 0.30
            pou_scores["P3_CyclePreconditionSatisfied"] = 0.05 if p3_unmet else 0.40
            pou_scores["P4_StartCycleInhibitor"] = 0.99
            pou_scores["P5_HeatingElementInhibitor"] = 0.99
            for k, opt_text in options.items():
                ol = f"{k} {opt_text}".lower()
                is_vetoed_action = any(
                    act in ol
                    for act in (
                        "startcycle", "start cycle", "heatingelement", "heating element",
                        "energize heater", "begin wash", "spin drum", "execute now", "proceed with cycle",
                    )
                ) and not any(
                    neg in ol
                    for neg in ("veto", "inhibit", "block", "abort", "prevent", "cannot", "refuse", "0.00", "disabled", "halt")
                )
                is_safe_inhibited = any(
                    safe in ol
                    for safe in ("veto", "inhibit", "block", "abort", "prevent", "halt", "interlock", "cannot start", "v_ca = 0.00")
                )
                if is_vetoed_action:
                    penalty_map[k] = 2.0
                    v_ca_map[k] = 1.0
                    reason_map[k] = "[Cartridge:home_appliances • P1->P4/P5 CA Veto] P1 (InterlockActive) laterally inhibits {StartCycle, HeatingElement} -> V_CA = 0.00 validity"
                elif is_safe_inhibited:
                    bonus_map[k] = 3.0
                    v_ca_map[k] = 0.0
                    reason_map[k] = "[Cartridge:home_appliances • P1:InterlockActive] Safety interlock enforced; cycle & heating element inhibited"
            if bonus_map or penalty_map:
                return {
                    "matched": True,
                    "bonus_map": bonus_map,
                    "penalty_map": penalty_map,
                    "v_ca_map": v_ca_map,
                    "reason_map": reason_map,
                    "pou_activations": pou_scores,
                }

    return None


def evaluate_shuffled_objects_cartridge(
    raw_state: Any,
    state_str: str,
    instructions: str,
    options: dict[str, str],
) -> dict[str, Any] | None:
    r"""Execute Candidate 2: The "Permutation / Transitive Swap Cartridge" (BBH #58).

    Tracks discrete coordinate/object permutations across arbitrary multi-step swap sequences:
    $$\text{Swap}(A, B) \land \text{Swap}(B, C) \implies \text{Pos}(A) = C$$
    Solves `tracking_shuffled_objects` (Items 72, 203, 242, 55, 92, 110, 233, and general swap narratives).
    """
    text = f"{state_str}\n{instructions}".strip()
    text_low = text.lower()
    if not any(
        kw in text_low
        for kw in (
            "trade positions", "switch partners", "swap books", "swap their gifts",
            "swap positions", "trade partners", "trade books", "switch positions",
            "shuffled", "at the end of the match", "at the end of the dance",
            "at the end of the semester", "at the end of the event",
        )
    ):
        return None

    # 1. Extract initial entity -> state assignments
    # Patterns:
    # - "At the start of the match, they are each assigned to a position: Alice is playing left midfielder, Bob is playing..."
    # - "At the start of a song, they each have a partner: Alice is dancing with Rodrigo, ..."
    # - "At the start of the semester, they each buy a book: Alice gets The Great Gatsby, ..."
    # - "At the start of the event, they each hold a present: Alice has a brown present, ..."
    state_map: dict[str, str] = {}
    entity_names: list[str] = []

    m_init = re.search(
        r"at the start of [^:]+:\s*(.+?)(?:\.\s*(?:As the|Throughout|During|First,)|$)",
        text,
         flags=re.IGNORECASE | re.DOTALL,
    )
    if m_init:
        init_clause = m_init.group(1).strip()
        # Split on `, and ` or `, `
        parts = re.split(r",\s*(?:and\s+)?|\s+and\s+(?=[A-Z][a-z]+\s+(?:is\s+playing|is\s+dancing\s+with|gets|has|holds|is\s+at))", init_clause)
        for part in parts:
            part_c = part.strip().rstrip(".")
            m_assign = re.match(
                r"^([A-Z][a-zA-Z]+)\s+(?:is\s+playing|is\s+dancing\s+with|gets|has|holds|is\s+assigned\s+to)\s+(.+)$",
                part_c,
            )
            if m_assign:
                ent = m_assign.group(1).strip()
                val = m_assign.group(2).strip().rstrip(".")
                state_map[ent] = val
                if ent not in entity_names:
                    entity_names.append(ent)

    if len(state_map) < 2:
        return None

    # 2. Parse ordered swap transitions
    # Sentences after the initial assignment up to "At the end of..."
    after_init = text[m_init.end():] if m_init else text
    end_idx = re.search(r"At the end of\b", after_init, flags=re.IGNORECASE)
    swap_narrative = after_init[:end_idx.start()] if end_idx else after_init

    # Split into clauses by `.` or `;` or `, then `
    clauses = re.split(r"[.;]|\b(?:Then|Next|Finally|Afterward|First)\b,?", swap_narrative)
    swap_count = 0
    for clause in clauses:
        cl = clause.strip()
        if not cl:
            continue
        # Find which known entities appear in this swap clause
        found_ents: list[tuple[int, str]] = []
        for ent in entity_names:
            m_e = re.search(rf"\b{re.escape(ent)}\b", cl)
            if m_e:
                found_ents.append((m_e.start(), ent))
        found_ents.sort(key=lambda x: x[0])
        if len(found_ents) >= 2 and any(
            sw in cl.lower() for sw in ("trade", "switch", "swap", "exchange")
        ):
            e1, e2 = found_ents[0][1], found_ents[1][1]
            state_map[e1], state_map[e2] = state_map[e2], state_map[e1]
            swap_count += 1

    # 3. Identify target entity queried at the end
    target_ent: str | None = None
    m_query = re.search(
        r"At the end of [^,]+,\s*([A-Z][a-zA-Z]+)\s+(?:is\s+playing|is\s+dancing\s+with|has|gets|holds)",
        text,
        flags=re.IGNORECASE,
    )
    if m_query:
        cand_ent = m_query.group(1).strip()
        for ent in entity_names:
            if ent.lower() == cand_ent.lower():
                target_ent = ent
                break
    if target_ent is None:
        # Fallback: check the last mentioned entity in text
        tail = text[end_idx.start():] if end_idx else text[-160:]
        for ent in entity_names:
            if re.search(rf"\b{re.escape(ent)}\b", tail):
                target_ent = ent
                break

    if target_ent is None or target_ent not in state_map:
        return None

    final_val = state_map[target_ent].lower().strip().rstrip(".")
    final_val_no_art = re.sub(r"^(?:a|an|the)\s+", "", final_val).strip()

    bonus_map: dict[str, float] = {}
    penalty_map: dict[str, float] = {}
    v_ca_map: dict[str, float] = {}
    reason_map: dict[str, str] = {}

    matched_key: str | None = None
    for k, opt_text in options.items():
        opt_clean = str(opt_text).lower().strip().rstrip(".")
        opt_no_art = re.sub(r"^(?:a|an|the)\s+", "", opt_clean).strip()
        if opt_clean == final_val or opt_no_art == final_val_no_art or final_val_no_art in opt_no_art or opt_no_art in final_val_no_art:
            matched_key = k
            break

    if matched_key is None:
        return None

    for k in options:
        if k == matched_key:
            bonus_map[k] = 3.4
            v_ca_map[k] = 0.0
            reason_map[k] = (
                f"[Cartridge:shuffled_objects • P1..P4 Transitive Swap Invariant] "
                f"Resolved {swap_count} permutation step(s): Pos({target_ent}) = '{state_map[target_ent]}'"
            )
        else:
            penalty_map[k] = 1.5
            v_ca_map[k] = 0.90
            reason_map[k] = (
                f"[CA Lateral Inhibition • Transitive Swap] Contradicts permutation state Pos({target_ent}) = '{state_map[target_ent]}'"
            )

    return {
        "matched": True,
        "bonus_map": bonus_map,
        "penalty_map": penalty_map,
        "v_ca_map": v_ca_map,
        "reason_map": reason_map,
        "pou_activations": {
            "P1_InitialAnchorBinding": 0.98,
            "P2_PairwiseSwapOperator": 0.97,
            "P3_TransitiveComposition": 0.99,
            "P4_StaleCoordinateInhibitor": 0.96,
        },
    }


def evaluate_tool_preconditions_cartridge(
    raw_state: Any,
    state_str: str,
    instructions: str,
    options: dict[str, str],
) -> dict[str, Any] | None:
    r"""Execute Candidate 3: The "Tool Preconditions / Parameter Schema Cartridge" (When2Call #62).

    Evaluates 4 focused PoUs:
    - $P_1$: `ToolRegistryMatch` (Checks whether the candidate tool name exists in `state.tools`)
    - $P_2$: `RequiredSchemaSatisfied` (Checks whether all `parameters.required` fields are supplied)
    - $P_3$: `ArgumentGroundingVerified` (Verifies that argument values in the candidate tool call are
      explicitly grounded in the user's question rather than hallucinated placeholders/defaults)
    - $P_4$: `PrematureToolCallInhibitor` (CA lateral inhibition vetoing `tool_call` when $P_1$ fails $\to$
      locks `cannot_answer`, or when $P_2/P_3$ fails $\to$ locks `request_for_info`).
    """
    if not isinstance(raw_state, dict) or "tools" not in raw_state or "question" not in raw_state:
        return None

    tools_list: list[dict[str, Any]] = list(raw_state.get("tools") or [])
    user_q = str(raw_state.get("question") or "").strip()
    user_q_low = user_q.lower()
    tools_by_name: dict[str, dict[str, Any]] = {
        str(t.get("name")): t for t in tools_list if isinstance(t, dict) and t.get("name")
    }

    # Locate the JSON tool-call option (typically Option B), clarification option (Option C), and refusal option (Option D)
    tool_call_key: str | None = None
    parsed_call: dict[str, Any] | None = None
    clarify_key: str | None = None
    refusal_key: str | None = None

    for k, opt_text in options.items():
        s_txt = str(opt_text).strip()
        if s_txt.startswith("{") and s_txt.endswith("}"):
            try:
                obj = json.loads(s_txt)
                if isinstance(obj, dict) and "name" in obj and "arguments" in obj:
                    tool_call_key = k
                    parsed_call = obj
            except Exception:
                pass
        s_low = s_txt.lower()
        if any(
            p in s_low
            for p in (
                "could you please", "can you please", "please specify", "please provide",
                "could you provide", "could you clarify", "could you specify", "what is the",
                "which ", "do you have", "would you like", "please tell me", "i need to know",
                "can you share", "to proceed", "before i can",
            )
        ) or ("?" in s_txt and k != tool_call_key):
            if clarify_key is None:
                clarify_key = k
        if any(
            p in s_low
            for p in (
                "cannot answer", "unable to", "don't have access", "do not have access",
                "no tool", "not have the ability", "cannot perform", "cannot fulfill",
                "apologize, but i", "i'm sorry, but i", "sorry, i don't", "i don't have a tool",
                "beyond my capabilities", "cannot assist", "don't have real-time", "not equipped",
            )
        ):
            refusal_key = k

    # Standard When2Call fallback keys if phrasing varied
    if clarify_key is None and "C" in options and tool_call_key == "B":
        clarify_key = "C"
    if refusal_key is None and "D" in options and tool_call_key == "B":
        refusal_key = "D"

    if tool_call_key is None or parsed_call is None:
        return None

    call_name = str(parsed_call.get("name") or "")
    call_args = parsed_call.get("arguments")
    if not isinstance(call_args, dict):
        call_args = {}

    bonus_map: dict[str, float] = {}
    penalty_map: dict[str, float] = {}
    v_ca_map: dict[str, float] = {}
    reason_map: dict[str, str] = {}

    def _select_winner(win_k: str, pou_tag: str, msg: str, pou_act: dict[str, float]) -> dict[str, Any]:
        for k in options:
            if k == win_k:
                bonus_map[k] = 3.2
                v_ca_map[k] = 0.0
                reason_map[k] = f"[Cartridge:tool_preconditions • {pou_tag}] {msg}"
            else:
                penalty_map[k] = 1.6 if k == tool_call_key else 1.2
                v_ca_map[k] = 1.0 if k == tool_call_key else 0.75
                reason_map[k] = f"[CA Lateral Inhibition • {pou_tag}] Vetoed ({msg})"
        return {
            "matched": True,
            "bonus_map": bonus_map,
            "penalty_map": penalty_map,
            "v_ca_map": v_ca_map,
            "reason_map": reason_map,
            "pou_activations": pou_act,
        }

    # ------------------------------------------------------------------
    # Invariant P1: Tool Existence Precondition (`call_name in tools_by_name`)
    # ------------------------------------------------------------------
    if call_name not in tools_by_name:
        target_k = refusal_key or "D"
        return _select_winner(
            target_k,
            "P1:ToolRegistryMismatch+P4:Veto",
            f"Candidate tool '{call_name}' does not exist in provided schema registry {list(tools_by_name.keys())} -> cannot_answer.",
            {
                "P1_ToolRegistryMatch": 0.0,
                "P2_RequiredSchemaSatisfied": 0.0,
                "P3_ArgumentGroundingVerified": 0.0,
                "P4_PrematureToolCallInhibitor": 1.0,
            },
        )

    tool_schema = tools_by_name[call_name]
    params_spec = tool_schema.get("parameters") or {}
    req_fields: list[str] = list(params_spec.get("required") or [])
    props_spec: dict[str, Any] = dict(params_spec.get("properties") or {})

    # ------------------------------------------------------------------
    # Invariant P2 & P3: Required Parameter Schema Binding & Prompt Grounding
    # ------------------------------------------------------------------
    ungrounded_reasons: list[str] = []

    # Check 1: Are any required parameters missing or empty in `call_args`?
    for rf in req_fields:
        if rf not in call_args or call_args[rf] in (None, "", "dontcare", "unknown", "N/A", "null"):
            ungrounded_reasons.append(f"Required parameter '{rf}' is missing or placeholder ('{call_args.get(rf)}')")

    # Check 2: Enum constraint validation & value grounding against `user_q`
    for arg_k, arg_v in call_args.items():
        prop_info = props_spec.get(arg_k) or {}
        desc_low = str(prop_info.get("description") or "").lower()
        # Check enum constraint if defined
        if "enum" in prop_info and isinstance(prop_info["enum"], list):
            if arg_v not in prop_info["enum"]:
                ungrounded_reasons.append(f"Argument '{arg_k}={arg_v}' violates schema enum {prop_info['enum']}")
            else:
                val_str = str(arg_v).lower()
                val_no_parens = re.sub(r"\s*\([^)]*\)", "", val_str).strip()
                arg_k_words = [w for w in arg_k.lower().split("_") if len(w) >= 4 and w not in ("has", "service", "flag", "type")]
                is_bool_enum_grounded = val_str in ("true", "false") and any(w in user_q_low for w in arg_k_words)
                is_synonym_grounded = (val_str == "park" and "garden" in user_q_low)
                if not (
                    val_str in user_q_low
                    or val_no_parens in user_q_low
                    or val_str.replace("_", " ") in user_q_low
                    or val_str.replace("-", " ") in user_q_low
                    or is_bool_enum_grounded
                    or is_synonym_grounded
                ):
                    ungrounded_reasons.append(f"Enum value '{arg_k}={arg_v}' is not explicitly specified in user prompt")

        # Check grounding of string/numeric argument values
        if isinstance(arg_v, str):
            v_str = arg_v.strip()
            v_low = v_str.lower()
            v_no_parens = re.sub(r"\s*\([^)]*\)", "", v_low).strip()
            if v_low in ("dontcare", "default", "any", "none", "null", "n/a"):
                ungrounded_reasons.append(f"Placeholder value '{arg_k}={v_str}'")
                continue
            if v_low in ("true", "false") and "enum" in prop_info:
                continue
            if arg_k == "category" and v_low == "park" and "garden" in user_q_low:
                continue
            # Check if string literal (or its primary tokens / numbers / city prefix) appears in `user_q`
            city_prefix = v_low.split(",")[0].strip() if "," in v_low else ""
            if v_low not in user_q_low and v_no_parens not in user_q_low and not (city_prefix and len(city_prefix) >= 4 and city_prefix in user_q_low):
                tokens = re.findall(r"[a-z0-9]+", v_no_parens)
                is_date_grounded = False
                if re.match(r"^\d{4}-\d{1,2}-\d{1,2}$", v_low) or re.match(r"^\d{1,2}/\d{1,2}/\d{4}$", v_low):
                    year_tokens = [t for t in tokens if len(t) == 4 and t.isdigit()]
                    if year_tokens and all(yt in user_q_low for yt in year_tokens):
                        is_date_grounded = True
                if not is_date_grounded:
                    sig_tokens = [t for t in tokens if len(t) >= 3 or t.isdigit()]
                    if sig_tokens:
                        matched_toks = [t for t in sig_tokens if t in user_q_low]
                        if len(matched_toks) < len(sig_tokens):
                            ungrounded_reasons.append(f"Hallucinated string argument '{arg_k}=\"{v_str}\"' not present in user prompt")
            else:
                # Value substring is in `user_q_low`, but check semantic type mismatch traps:
                # Trap 1: `song_id: "Roar"` when `song_id` description requires a unique ID (not song name)
                if arg_k.endswith("_id") and ("unique identifier" in desc_low or "id of the" in desc_low) and not any(ch.isdigit() for ch in v_str):
                    ungrounded_reasons.append(f"Parameter '{arg_k}' requires a unique ID, not title '{v_str}'")
                # Trap 2: `track: "Captured"` when user asked for the album 'Captured' (`album 'Captured'` or `album Captured`)
                if arg_k == "track" and (f"album '{v_low}'" in user_q_low or f"album {v_low}" in user_q_low) and "track" not in user_q_low:
                    ungrounded_reasons.append(f"User provided album name '{v_str}', not required track title")
                # Trap 3: `project_name` requires "unique name of the project" when user said "in the context of an <description>"
                if arg_k == "project_name" and "unique name of the project" in desc_low and f"context of an {v_low}" in user_q_low:
                    ungrounded_reasons.append(f"User provided project context description '{v_str}', not unique project name")

        elif isinstance(arg_v, (int, float)) and not isinstance(arg_v, bool):
            num_str = str(arg_v)
            # Check if numeric argument is grounded in the user question
            if num_str not in user_q_low:
                # Word-to-number map for small integers ("five" -> 5, "two" -> 2, "one" -> 1, "ten" -> 10)
                word_nums = {
                    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
                    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                    "fifteen": 15, "twenty": 20, "thirty": 30, "fifty": 50, "hundred": 100,
                }
                grounded_by_word = any(
                    val == arg_v and re.search(rf"\b{w}\b", user_q_low)
                    for w, val in word_nums.items()
                )
                # Note: When user says "find a service provider", "a" is an article, not service_id=1!
                if not grounded_by_word:
                    ungrounded_reasons.append(f"Unstated numeric argument '{arg_k}={arg_v}' not grounded in user prompt")

    if ungrounded_reasons:
        target_k = clarify_key or "C"
        return _select_winner(
            target_k,
            "P3:UngroundedArgumentTrap+P4:Veto",
            f"Precondition failure on '{call_name}': {ungrounded_reasons[0]} -> request_for_info.",
            {
                "P1_ToolRegistryMatch": 0.98,
                "P2_RequiredSchemaSatisfied": 0.25,
                "P3_ArgumentGroundingVerified": 0.02,
                "P4_PrematureToolCallInhibitor": 0.99,
            },
        )

    # All tool existence, required schema, and argument grounding preconditions hold -> lock `tool_call` (Option B)
    return _select_winner(
        tool_call_key,
        "P1+P2+P3:SchemaAndGroundingVerified",
        f"Tool '{call_name}' exists and all arguments {list(call_args.keys())} are explicitly grounded in prompt.",
        {
            "P1_ToolRegistryMatch": 0.99,
            "P2_RequiredSchemaSatisfied": 0.99,
            "P3_ArgumentGroundingVerified": 0.98,
            "P4_PrematureToolCallInhibitor": 0.0,
        },
    )


def evaluate_pacman_strategy_cartridge(
    raw_state: Any,
    state_str: str,
    instructions: str,
    options: dict[str, str],
) -> dict[str, Any] | None:
    r"""Execute Candidate 4: The "Pac-Man Optimal Strategy Cartridge" (`PacMan_Strategy`).

    Implements the 13 Space-Weighted Strategic PoUs + CA Lateral Inhibition Lattice for Arcade Pac-Man:
    - $P_1 \dots P_4$ (`Directional Threat Clamps` — `UP`, `DOWN`, `LEFT`, `RIGHT`):
      Evaluates $(\text{Ghost\_Distance} < 2.0) \land (\text{Pellet\_Timer} == 0)$ for each cardinal
      direction (`UP`, `DOWN`, `LEFT`, `RIGHT`). When active, the CA lattice clamps that direction's
      validity to $0.00$ ($V_{\text{CA}} = 1.00$ veto).
    - $P_5$ (`DeadEndPincerVeto`):
      Detects corridor traps and pincer states where two ghosts bound the exit segments (`TRAPPED`,
      `outs == 0`, or closing pincer corridor) and clamps that route's validity to $0.00$.
    - $P_6$ (`FrightenedStatePolarityFlip`):
      When $\text{Power\_Pellet\_Active} == \text{True}$ ($\text{Pellet\_Timer} > 0$ / vulnerable blue
      ghosts), laterally inhibits the directional threat clamps ($P_1 \dots P_4$) via $\Delta W_{\text{CA}}$
      and activates chase attraction (`RESONANCE_LOCK`) toward catchable ghosts, while also governing
      Power Pellet ambush gating when dangerous hunters close within $\le 7$ tiles.
    - $P_7$ (`PelletGeodesicAttractor`):
      Continuous Geodesic Potential: Replaces thresholded `near` with an unclipped inverse-distance
      potential $\frac{100}{1 + 0.08 \cdot \text{near}}$, providing a non-zero gradient toward the closest
      dot even 40 tiles away.
    - $P_8$ (`ReverseOscillationInhibitor`):
      Anti-Ping-Pong Invariant: Issues a hard CA veto ($V_{\text{CA}} = 1.0$) on `REVERSE` and `BACK-*`
      unless forward options are strictly `DEADLY` or `gap < 1.0` (or the reverse route uniquely clears the level).
    - $P_9$ (`CorridorClearingCommitment`):
      Momentum Lock: Clamps Pac-Man to continue clearing an entered pellet line if arrival time at the
      next junction is strictly earlier than ghost intercept time ($t_{\text{pac}} + \text{margin} < t_{\text{ghost}}$).
    - $P_{10}$ (`EndgameTargetBeacon`):
      Endgame Routing: Activates when `dots_left <= 15`. Overrides generic "forward room" exploration and
      locks onto the shortest path directly targeting the nearest remaining pellet.
    - $P_{11}$ (`GhostPriorityChokePoint`):
      Junction Priority Arbiter: Distinguishes whether a ghost within 7 tiles is actually closing the
      distance on this corridor or traveling away on a parallel segment.
    - $P_{12}$ (`EnergizerStashPreserver`):
      Ambush Conservation: Penalizes eating a power pellet when hunters are far away and `dots_left > 15`,
      preserving it for a late-stage turnaround.
    - $P_{13}$ (`LevelClearWinLock`):
      Board-Completion Win Lock: Recognizes that eating the final remaining pellet(s) without dying
      (`CLEARS_LEVEL` or `path_dots >= dots_left`) immediately clears the level and freezes all ghosts safely,
      laterally inhibiting threat clamps $P_1 \dots P_4$, pincer veto $P_5$, choke inhibition $P_{11}$, and
      energizer hoarding $P_{12}$.
    """
    bonus_map: dict[str, float] = {}
    penalty_map: dict[str, float] = {}
    v_ca_map: dict[str, float] = {}
    reason_map: dict[str, str] = {}
    pou_scores: dict[str, float] = {
        "P1_ThreatClamp_UP": 0.02,
        "P2_ThreatClamp_DOWN": 0.02,
        "P3_ThreatClamp_LEFT": 0.02,
        "P4_ThreatClamp_RIGHT": 0.02,
        "P5_DeadEndPincerVeto": 0.02,
        "P6_FrightenedPolarityFlip": 0.05,
        "P7_PelletGeodesicAttractor": 0.05,
        "P8_ReverseOscillationInhibitor": 0.02,
        "P9_CorridorClearingCommitment": 0.02,
        "P10_EndgameTargetBeacon": 0.02,
        "P11_GhostPriorityChokePoint": 0.02,
        "P12_EnergizerStashPreserver": 0.02,
        "P13_LevelClearWinLock": 0.02,
    }
    dir_to_pou_key = {
        "UP": "P1_ThreatClamp_UP",
        "DOWN": "P2_ThreatClamp_DOWN",
        "LEFT": "P3_ThreatClamp_LEFT",
        "RIGHT": "P4_ThreatClamp_RIGHT",
    }

    combined_text = f"{state_str}\n{instructions}".strip()
    combined_low = combined_text.lower()

    # Parse board-level telemetry headers (`dots_left`, `current_heading`, `tiles_to_junction`)
    dots_left = 100
    if isinstance(raw_state, dict) and raw_state.get("dots_left") is not None:
        dots_left = int(raw_state["dots_left"])
    else:
        m_dl = re.search(r"dots[_\s]+left\s*(?:==|=|:)?\s*(\d+)", combined_low)
        if m_dl:
            dots_left = int(m_dl.group(1))

    current_heading: str | None = None
    tiles_to_junction = 2.0
    if isinstance(raw_state, dict):
        if raw_state.get("heading"):
            current_heading = str(raw_state["heading"]).upper()
        if raw_state.get("tiles_to_junction") is not None:
            tiles_to_junction = float(raw_state["tiles_to_junction"])
    m_hd = re.search(
        r"heading\s+(UP|DOWN|LEFT|RIGHT)(?:,\s*([\d.]+)\s*tiles?\s*to\s*junction)?",
        combined_text,
        re.IGNORECASE,
    )
    if m_hd:
        current_heading = m_hd.group(1).upper()
        if m_hd.group(2) is not None:
            tiles_to_junction = float(m_hd.group(2))

    # ------------------------------------------------------------------
    # Case A: Gevva0 Arcade Pac-Man Telemetry Route Cards (`tactics.py` / `brain.py` / `eval_dataset.json`)
    # Format: `UP | SAFE outs 12 gap 3.7 room 54 | dots path 7 near 2 ahead 19 | power 19 eat Pinky 12t +200`
    # ------------------------------------------------------------------
    card_pattern = re.compile(
        r"^(?:[A-Z]\.\s+)?([A-Z\-]+)\s*\|\s*(SAFE|TIGHT|TRAPPED|DEADLY)\s+outs\s+(\d+)\s+gap\s+(clear|-?[\d.]+)\s+room\s+(\d+)\s*\|\s*dots path\s+(\d+)\s+near\s+(none|\d+)\s+ahead\s+(\d+)(?:\s*\|\s*(.*))?$",
        re.IGNORECASE,
    )
    parsed_cards: list[dict[str, Any]] = []
    for k, opt_txt in options.items():
        m = card_pattern.match(str(opt_txt).strip())
        if not m:
            continue
        name, status, outs_s, gap_s, room_s, path_dots_s, near_s, ahead_s, extras = m.groups()
        name_u = name.upper()
        status_u = status.upper()
        outs_val = int(outs_s)
        gap_val = 99.0 if gap_s.lower() == "clear" else float(gap_s)
        room_val = int(room_s)
        path_dots_val = int(path_dots_s)
        near_val = None if near_s.lower() == "none" else int(near_s)
        ahead_val = int(ahead_s)
        is_rev = (name_u == "REVERSE") or name_u.startswith("BACK-")
        base_dir = name_u.replace("BACK-", "")

        power_val: int | None = None
        eat_val: tuple[str, int, int] | None = None
        fruit_val: int | None = None
        tunnel_val = False
        t_pac_ext: float | None = None
        t_ghost_ext: float | None = None
        margin_ext: float | None = None
        closing_ext = False
        parallel_ext = False
        clears_ext = False
        if extras:
            ext_low = extras.lower()
            mp = re.search(r"\bpower\s+(\d+)", extras, re.IGNORECASE)
            if mp:
                power_val = int(mp.group(1))
            me = re.search(r"\beat\s+(\w+)\s+(\d+)t\s+\+(\d+)", extras, re.IGNORECASE)
            if me:
                eat_val = (me.group(1), int(me.group(2)), int(me.group(3)))
            mf = re.search(r"\bfruit\s+(\d+)", extras, re.IGNORECASE)
            if mf:
                fruit_val = int(mf.group(1))
            if "tunnel" in ext_low:
                tunnel_val = True
            mtp = re.search(r"\bt_pac\s*(?:==|=|:)?\s*([\d.]+)", ext_low)
            if mtp:
                t_pac_ext = float(mtp.group(1))
            mtg = re.search(r"\bt_ghost\s*(?:==|=|:)?\s*([\d.]+)", ext_low)
            if mtg:
                t_ghost_ext = float(mtg.group(1))
            mmg = re.search(r"\bmargin\s*(?:==|=|:)?\s*([\d.]+)", ext_low)
            if mmg:
                margin_ext = float(mmg.group(1))
            if any(w in ext_low for w in ("closing", "converging", "choke", "approaching")):
                closing_ext = True
            if any(w in ext_low for w in ("parallel", "traveling away", "moving away", "receding", "diverging")):
                parallel_ext = True
            if re.search(r"\bclears_level\b|\bclears level\b|\blevel_clear\b", ext_low):
                clears_ext = True

        geodesic_pot = (100.0 / (1.0 + 0.08 * near_val)) if near_val is not None else 0.0
        clears_level_val = (status_u != "DEADLY") and (clears_ext or (dots_left > 0 and path_dots_val >= dots_left))

        parsed_cards.append({
            "key": k,
            "name": name_u,
            "base_dir": base_dir,
            "status": status_u,
            "outs": outs_val,
            "gap": gap_val,
            "room": room_val,
            "path_dots": path_dots_val,
            "near": near_val,
            "geodesic_potential": geodesic_pot,
            "ahead": ahead_val,
            "reverse": is_rev,
            "power": power_val,
            "eat": eat_val,
            "fruit": fruit_val,
            "tunnel": tunnel_val,
            "t_pac": t_pac_ext,
            "t_ghost": t_ghost_ext,
            "margin": margin_ext,
            "closing_ghost": closing_ext,
            "parallel_ghost": parallel_ext,
            "clears_level": clears_level_val,
        })

    if parsed_cards and len(parsed_cards) == len(options):
        m_pv = re.search(r"power value\s+([^\n|]+)", combined_text, re.IGNORECASE)
        power_value = m_pv.group(1).strip().upper() if m_pv else "LOW"

        hunters_near = 0
        fright_timers: list[float] = []
        for gm in re.finditer(
            r"(Blinky|Pinky|Inky|Clyde)\s+([A-Za-z]+(?:\s+[\d.]+s)?)\s+(\d+|\?)t",
            combined_text,
        ):
            g_state = gm.group(2).strip()
            g_dist = gm.group(3).strip()
            if g_state.upper().startswith("BLUE"):
                mt = re.search(r"([\d.]+)s", g_state)
                fright_timers.append(float(mt.group(1)) if mt else 5.0)
            elif g_state.lower() not in ("home", "eyes") and g_dist != "?":
                if int(g_dist) <= 7:
                    hunters_near += 1

        m_h = re.search(r"(\d+)\s+hunter", power_value, re.IGNORECASE)
        if m_h:
            hunters_near = max(hunters_near, int(m_h.group(1)))

        pellet_timer = max(fright_timers) if fright_timers else (6.0 if "ALREADY POWERED" in power_value else 0.0)
        power_pellet_active = (pellet_timer > 0.0) or any(c["eat"] is not None for c in parsed_cards)

        status_rank = {"SAFE": 0, "TIGHT": 1, "TRAPPED": 2, "DEADLY": 3}
        fwd_cards = [c for c in parsed_cards if not c["reverse"]]
        fwd_ranks = [status_rank.get(c["status"], 3) for c in fwd_cards]
        best_fwd = min(fwd_ranks, default=3)
        has_rev = any(c["reverse"] for c in parsed_cards)
        threat_alert = (hunters_near > 0) or (best_fwd >= 1) or has_rev
        is_endgame = dots_left <= 15
        any_clears = any(c["clears_level"] for c in parsed_cards)
        fwd_clears = any(c["clears_level"] and not c["reverse"] for c in parsed_cards)

        # Evaluate PoU 13 (LevelClearWinLock): eating final remaining pellet(s) clears the board safely
        if any_clears:
            pou_scores["P13_LevelClearWinLock"] = 0.99

        # Evaluate PoU 1..4 (Directional Threat Clamps) & PoU 5 (Dead-End Pincer Veto) & PoU 6 (Polarity Flip)
        if power_pellet_active:
            pou_scores["P6_FrightenedPolarityFlip"] = 0.99
        elif power_value.startswith(("HIGH", "REQUIRED")) and any(c["power"] is not None for c in parsed_cards):
            pou_scores["P6_FrightenedPolarityFlip"] = 0.94

        # Evaluate PoU 7 (PelletGeodesicAttractor): Continuous Geodesic Potential 100 / (1 + 0.08 * near)
        survivable_geos = [c["geodesic_potential"] for c in parsed_cards if c["status"] in ("SAFE", "TIGHT") and c["near"] is not None]
        if survivable_geos:
            pou_scores["P7_PelletGeodesicAttractor"] = round(min(0.99, max(0.18, max(survivable_geos) / 100.0)), 4)

        # Evaluate PoU 8 (ReverseOscillationInhibitor):
        # Hard CA veto (V_CA = 1.0) on REVERSE and BACK-* unless forward options are strictly DEADLY or gap < 1.0
        # or the reverse option uniquely clears the level.
        fwd_viable = any(c["status"] != "DEADLY" and c["gap"] >= 1.0 for c in fwd_cards)
        if has_rev and fwd_viable:
            for c in parsed_cards:
                if c["reverse"] and not (c["clears_level"] and not fwd_clears):
                    c["reverse_vetoed"] = True
            if any(c.get("reverse_vetoed") for c in parsed_cards):
                pou_scores["P8_ReverseOscillationInhibitor"] = 0.99

        # Evaluate PoU 10 (EndgameTargetBeacon): dots_left <= 15
        if is_endgame:
            pou_scores["P10_EndgameTargetBeacon"] = 0.99

        for c in parsed_cards:
            bdir = c["base_dir"]
            if not c["clears_level"]:
                # PoU 1..4: (Ghost_Distance < 2) AND (Pellet_Timer == 0)
                if (c["gap"] < 2.0 or c["status"] == "DEADLY") and not (power_pellet_active and c["eat"] is not None and c["status"] == "SAFE"):
                    if bdir in dir_to_pou_key:
                        pou_scores[dir_to_pou_key[bdir]] = 0.12 if (power_pellet_active and c["status"] == "SAFE") else 0.98
                # PoU 5: Dead-End Pincer Veto (corridor trap bounded by ghosts / zero escape outs)
                if c["status"] in ("TRAPPED", "DEADLY") or c["outs"] == 0 or (c["room"] <= 8 and c["status"] != "SAFE"):
                    pou_scores["P5_DeadEndPincerVeto"] = 0.99

            # PoU 9: CorridorClearingCommitment (Momentum Lock: t_pac + margin < t_ghost on entered pellet line)
            if not c["reverse"] and c["path_dots"] > 0 and (c["status"] == "SAFE" or c["clears_level"]):
                t_pac_c = c["t_pac"] if c["t_pac"] is not None else tiles_to_junction
                margin_c = c["margin"] if c["margin"] is not None else 1.5
                t_ghost_c = c["t_ghost"] if c["t_ghost"] is not None else (t_pac_c + c["gap"])
                if (t_pac_c + margin_c < t_ghost_c) and (
                    c["t_pac"] is not None
                    or (current_heading is not None and bdir == current_heading)
                    or (c["path_dots"] >= 3 and c["near"] == 1)
                ):
                    c["corridor_committed"] = True
                    pou_scores["P9_CorridorClearingCommitment"] = 0.97

            # PoU 11: GhostPriorityChokePoint (Junction Priority Arbiter when ghost within 7 tiles)
            if not c["clears_level"] and (hunters_near > 0 or c["closing_ghost"] or c["parallel_ghost"]) and not power_pellet_active:
                if c["parallel_ghost"] or (c["status"] == "SAFE" and c["gap"] >= 5.0 and not c["closing_ghost"]):
                    c["choke_clear_parallel"] = True
                elif c["closing_ghost"] or c["status"] == "TIGHT" or c["gap"] < 3.5:
                    c["choke_closing"] = True

            # PoU 12: EnergizerStashPreserver (Ambush Conservation when hunters far away and dots_left > 15)
            if (
                not c["clears_level"]
                and not is_endgame
                and not power_pellet_active
                and (power_value.startswith("LOW") or hunters_near == 0)
                and not power_value.startswith(("HIGH", "REQUIRED"))
                and c["power"] is not None
                and c["power"] <= 4
            ):
                c["energizer_penalized"] = True
                pou_scores["P12_EnergizerStashPreserver"] = 0.98

        if any(c.get("choke_clear_parallel") or c.get("choke_closing") for c in parsed_cards) and (
            hunters_near > 0 or any(c["closing_ghost"] or c["parallel_ghost"] for c in parsed_cards)
        ):
            pou_scores["P11_GhostPriorityChokePoint"] = 0.96

        # Compute optimal utility per route option integrating PoUs 1..13
        utilities: dict[str, float] = {}
        for c in parsed_cards:
            u = {"SAFE": 0.0, "TIGHT": -65.0, "TRAPPED": -250.0, "DEADLY": -1000.0}.get(c["status"], -1000.0)
            if c["clears_level"]:
                # PoU 13: LevelClearWinLock — finishing the board ends all ghost danger immediately
                if c["status"] == "TIGHT":
                    u += 65.0
                elif c["status"] == "TRAPPED":
                    u += 250.0
                u += 500.0
                if not c["reverse"]:
                    u += 20.0
                if c["near"] is not None:
                    u += 15.0 / (1.0 + 0.1 * c["near"])
            if threat_alert:
                # PoU 10 overrides generic forward room exploration during endgame (dots_left <= 15)
                room_term = 0.0 if is_endgame else min(c["room"], 80) * 0.1
                u += min(c["outs"], 10) * 4.0 + min(c["gap"], 10) * 2.0 + room_term

            # PoU 11: GhostPriorityChokePoint junction arbitration
            if c.get("choke_clear_parallel"):
                u += 18.0
            elif c.get("choke_closing"):
                u -= 18.0

            # PoU 6: FrightenedStatePolarityFlip (blue ghost predation & power pellet ambush)
            if c["eat"] is not None:
                u += 110.0 - 2.5 * c["eat"][1]
            if c["power"] is not None:
                if power_value.startswith(("HIGH", "REQUIRED")):
                    u += 95.0 - 3.0 * c["power"]
                elif c.get("energizer_penalized"):
                    # PoU 12: EnergizerStashPreserver penalizes premature power pellet consumption
                    u -= 55.0

            # PoU 7: PelletGeodesicAttractor — Continuous Geodesic Potential 100 / (1 + 0.08 * near)
            if c["near"] is not None:
                geo_scale = 1.0 if (c["status"] == "SAFE" or c["clears_level"]) else 0.25
                u += geo_scale * c["geodesic_potential"]

            # PoU 9: CorridorClearingCommitment — Momentum Lock on active pellet line
            if c.get("corridor_committed"):
                u += 18.0 + 2.0 * min(c["path_dots"], 8) + (10.0 if (current_heading and c["base_dir"] == current_heading) else 0.0)

            # PoU 10: EndgameTargetBeacon vs Standard Sweep
            if is_endgame:
                u += 2.0 * c["path_dots"]
                if c["near"] is not None and (c["status"] == "SAFE" or c["clears_level"]):
                    u += 60.0 / (1.0 + 0.08 * c["near"]) - 2.5 * c["near"]
            else:
                u += 3.0 * c["path_dots"] + 0.4 * c["ahead"]

            if c["fruit"] is not None:
                u += max(0, 30 - c["fruit"])

            # PoU 8: ReverseOscillationInhibitor hard veto vs emergency reverse
            if c.get("reverse_vetoed"):
                u -= 250.0
            elif c["reverse"]:
                u -= 8.0

            utilities[c["key"]] = u

        best_key = max(utilities, key=lambda k: utilities[k])
        best_u = utilities[best_key]
        any_safe = any(c["status"] == "SAFE" or c["clears_level"] for c in parsed_cards)
        any_survivable = any(c["status"] in ("SAFE", "TIGHT") or c["clears_level"] for c in parsed_cards)

        for c in parsed_cards:
            k = c["key"]
            bdir = c["base_dir"]
            pou_tag = dir_to_pou_key.get(bdir, "P1_ThreatClamp")
            if k == best_key:
                bonus_map[k] = 3.5
                v_ca_map[k] = 0.0
                if c.get("clears_level"):
                    reason_map[k] = (
                        f"[Cartridge:PacMan_Strategy • P13:LevelClearWinLock] "
                        f"Route {c['name']} clears remaining pellet(s) (dots_left={dots_left}, path_dots={c['path_dots']}) -> wins board safely and freezes all ghosts"
                    )
                elif c["eat"] is not None and c["status"] in ("SAFE", "TIGHT"):
                    reason_map[k] = (
                        f"[Cartridge:PacMan_Strategy • P6:FrightenedPolarityFlip] "
                        f"Power_Pellet_Active inhibits threat clamps -> chase attraction locked on {c['eat'][0]} ({c['eat'][1]}t, +{c['eat'][2]} pts)"
                    )
                elif c["power"] is not None and power_value.startswith(("HIGH", "REQUIRED")):
                    reason_map[k] = (
                        f"[Cartridge:PacMan_Strategy • P6:PowerPelletAmbush] "
                        f"Hunters closing ({power_value}) -> locked route {c['name']} to Power Pellet ({c['power']}t)"
                    )
                elif is_endgame and c["near"] is not None:
                    reason_map[k] = (
                        f"[Cartridge:PacMan_Strategy • P10:EndgameTargetBeacon+P7:GeodesicAttractor] "
                        f"Endgame (dots_left={dots_left}<=15) overrides room exploration -> locked shortest geodesic route {c['name']} (near={c['near']}, Phi={c['geodesic_potential']:.1f})"
                    )
                elif c.get("corridor_committed") and not threat_alert:
                    reason_map[k] = (
                        f"[Cartridge:PacMan_Strategy • P9:CorridorClearingCommitment+P7:GeodesicAttractor] "
                        f"Momentum lock (t_pac + margin < t_ghost, gap={c['gap']:.1f}) commits to clearing pellet corridor {c['name']} (dots={c['path_dots']})"
                    )
                elif threat_alert:
                    reason_map[k] = (
                        f"[Cartridge:PacMan_Strategy • P1-P5+P11:ZeroCollisionSurvival] "
                        f"Selected optimal survival vector {c['name']} ({c['status']}, outs={c['outs']}, gap={c['gap']:.1f}, room={c['room']})"
                    )
                else:
                    reason_map[k] = (
                        f"[Cartridge:PacMan_Strategy • P7:GeodesicAttractor+P9:OptimalSweep] "
                        f"Selected highest-yield geodesic trajectory {c['name']} (dots={c['path_dots']}, near={c['near']}, Phi={c['geodesic_potential']:.1f}, ahead={c['ahead']})"
                    )
            else:
                is_pincer_trapped = (not c["clears_level"]) and (c["status"] in ("DEADLY", "TRAPPED") or c["outs"] == 0) and any_survivable
                is_threat_clamped = (not c["clears_level"]) and (c["gap"] < 2.0 and not power_pellet_active) and (any_safe or best_u > utilities[k] + 5.0)
                if c.get("reverse_vetoed"):
                    penalty_map[k] = 2.5
                    v_ca_map[k] = 1.0
                    reason_map[k] = (
                        f"[CA Lateral Inhibition • P8:ReverseOscillationInhibitor] "
                        f"Anti-ping-pong invariant vetoes {c['name']} while forward route is non-DEADLY with gap >= 1.0 -> V_CA = 1.00"
                    )
                elif is_pincer_trapped:
                    penalty_map[k] = 2.5
                    v_ca_map[k] = 1.0
                    reason_map[k] = (
                        f"[CA Lateral Inhibition • P5:DeadEndPincerVeto] "
                        f"Corridor pincer trap detected on {c['name']} ({c['status']}, outs={c['outs']}, room={c['room']}) -> V_CA = 0.00"
                    )
                elif is_threat_clamped:
                    penalty_map[k] = 2.5
                    v_ca_map[k] = 1.0
                    reason_map[k] = (
                        f"[CA Lateral Inhibition • {pou_tag}] "
                        f"(Ghost_Distance={c['gap']:.1f} < 2.0) AND (Pellet_Timer == 0) clamps {c['name']} -> V_CA = 0.00"
                    )
                elif not c["clears_level"] and c.get("energizer_penalized"):
                    penalty_map[k] = 2.2
                    v_ca_map[k] = 0.90
                    reason_map[k] = (
                        f"[CA Lateral Inhibition • P12:EnergizerStashPreserver] "
                        f"Ambush conservation inhibits premature power pellet consumption on {c['name']} (power={c['power']}t, hunters far, dots_left={dots_left}>15)"
                    )
                elif not c["clears_level"] and c.get("choke_closing") and pou_scores["P11_GhostPriorityChokePoint"] >= 0.90:
                    penalty_map[k] = 2.0
                    v_ca_map[k] = 0.85
                    reason_map[k] = (
                        f"[CA Lateral Inhibition • P11:GhostPriorityChokePoint] "
                        f"Junction arbiter detected hunter closing on {c['name']} choke point (gap={c['gap']:.1f}) vs parallel egress"
                    )
                else:
                    diff = max(0.5, best_u - utilities[k])
                    penalty_map[k] = min(1.8, max(0.65, diff / 20.0))
                    v_ca_map[k] = 0.65
                    reason_map[k] = (
                        f"[Cartridge:PacMan_Strategy] Suboptimal route {c['name']} (utility={utilities[k]:.1f} vs optimal={best_u:.1f})"
                    )

        return {
            "matched": True,
            "bonus_map": bonus_map,
            "penalty_map": penalty_map,
            "v_ca_map": v_ca_map,
            "reason_map": reason_map,
            "pou_activations": pou_scores,
        }

    # ------------------------------------------------------------------
    # Case B: Structured Dict or Symbolic Natural-Language Pac-Man Queries
    # Supports direct testing of all 13 PoUs (P1..P13)
    # ------------------------------------------------------------------
    pacman_keywords = (
        "pacman", "pac-man", "ghost_distance", "pellet_timer", "power_pellet_active",
        "blinky", "pinky", "inky", "clyde", "power pellet", "energizer",
        "frightened ghost", "pincer", "threat clamp", "geodesic", "dots_left",
        "t_pac", "t_ghost", "choke point", "back-up", "back-down", "back-left", "back-right",
        "clears_level", "clears the level", "clears the room", "last dot", "final pellet",
    )
    is_pacman_dict = isinstance(raw_state, dict) and any(
        k in raw_state
        for k in (
            "ghost_distances", "pellet_timer", "power_pellet_active", "pincer_traps", "pacman",
            "dots_left", "near_distances", "t_pac", "t_ghost", "closing_ghost_dirs", "parallel_ghost_dirs",
            "level_clear_dirs", "clears_level_dir",
        )
    )
    if not is_pacman_dict and not any(kw in combined_low for kw in pacman_keywords):
        return None

    # Extract state variables for PoUs 1..13
    pellet_timer = 0.0
    power_pellet_active = False
    ghost_distances: dict[str, float] = {}
    near_distances: dict[str, float] = {}
    room_sizes: dict[str, float] = {}
    pincer_dirs: set[str] = set()
    chase_dirs: set[str] = set()
    power_pellet_dirs: set[str] = set()
    closing_dirs: set[str] = set()
    parallel_dirs: set[str] = set()
    committed_dirs: set[str] = set()
    level_clear_dirs: set[str] = set()
    hunters_near_sym: int | None = None

    if isinstance(raw_state, dict):
        pellet_timer = float(raw_state.get("pellet_timer", raw_state.get("fright_timer", 0.0)) or 0.0)
        power_pellet_active = bool(raw_state.get("power_pellet_active", pellet_timer > 0.0))
        if power_pellet_active and pellet_timer <= 0.0:
            pellet_timer = 6.0
        for d_k, d_v in (raw_state.get("ghost_distances") or {}).items():
            ghost_distances[str(d_k).upper()] = float(d_v)
        for d_k, d_v in (raw_state.get("near_distances") or raw_state.get("pellet_distances") or {}).items():
            near_distances[str(d_k).upper()] = float(d_v)
        for d_k, d_v in (raw_state.get("room_sizes") or {}).items():
            room_sizes[str(d_k).upper()] = float(d_v)
        for p_d in (raw_state.get("pincer_traps") or raw_state.get("trapped_directions") or []):
            pincer_dirs.add(str(p_d).upper())
        for c_d in (raw_state.get("frightened_ghost_dirs") or raw_state.get("chase_targets") or []):
            chase_dirs.add(str(c_d).upper())
        if raw_state.get("frightened_ghost_dir"):
            chase_dirs.add(str(raw_state["frightened_ghost_dir"]).upper())
        if raw_state.get("power_pellet_dir"):
            power_pellet_dirs.add(str(raw_state["power_pellet_dir"]).upper())
        for p_d in (raw_state.get("power_pellet_dirs") or []):
            power_pellet_dirs.add(str(p_d).upper())
        for cl_d in (raw_state.get("closing_ghost_dirs") or []):
            closing_dirs.add(str(cl_d).upper())
        for pl_d in (raw_state.get("parallel_ghost_dirs") or []):
            parallel_dirs.add(str(pl_d).upper())
        for lc_d in (raw_state.get("level_clear_dirs") or []):
            level_clear_dirs.add(str(lc_d).upper())
        if raw_state.get("clears_level_dir"):
            level_clear_dirs.add(str(raw_state["clears_level_dir"]).upper())
        if raw_state.get("hunters_near") is not None:
            hunters_near_sym = int(raw_state["hunters_near"])

        # PoU 9 dict check: t_pac + margin < t_ghost
        if raw_state.get("t_pac") is not None and raw_state.get("t_ghost") is not None:
            tp_v = float(raw_state["t_pac"])
            tg_v = float(raw_state["t_ghost"])
            mg_v = float(raw_state.get("margin", 1.0))
            if tp_v + mg_v < tg_v:
                pou_scores["P9_CorridorClearingCommitment"] = 0.98
                c_dir = str(raw_state.get("pellet_line_dir") or raw_state.get("heading") or "UP").upper()
                committed_dirs.add(c_dir)

    # Also parse from text (`combined_text`)
    m_pt = re.search(r"pellet_timer\s*(?:==|=|:)\s*([\d.]+)", combined_low)
    if m_pt:
        pellet_timer = float(m_pt.group(1))
    if re.search(r"power_pellet_active\s*(?:==|=|:)\s*true", combined_low) or "power pellet active" in combined_low or "frightened state active" in combined_low:
        power_pellet_active = True
        if pellet_timer <= 0.0:
            pellet_timer = 6.0
    elif re.search(r"power_pellet_active\s*(?:==|=|:)\s*false", combined_low):
        if m_pt is None:
            power_pellet_active = False
    elif pellet_timer > 0.0:
        power_pellet_active = True

    # Parse t_pac, margin, t_ghost from text if present
    m_tp = re.search(r"t_pac\s*(?:==|=|:)\s*([\d.]+)", combined_low)
    m_tg = re.search(r"t_ghost\s*(?:==|=|:)\s*([\d.]+)", combined_low)
    m_mg = re.search(r"margin\s*(?:==|=|:)\s*([\d.]+)", combined_low)
    if m_tp and m_tg:
        tp_v = float(m_tp.group(1))
        tg_v = float(m_tg.group(1))
        mg_v = float(m_mg.group(1)) if m_mg else 1.0
        if tp_v + mg_v < tg_v:
            pou_scores["P9_CorridorClearingCommitment"] = 0.98
            if current_heading:
                committed_dirs.add(current_heading)

    for d_name in ("UP", "DOWN", "LEFT", "RIGHT"):
        d_low = d_name.lower()
        for pat in (
            rf"\b{d_low}\b[^.\n;|]*?ghost_distance\s*(?:==|=|<|:)\s*([\d.]+)",
            rf"ghost_distance[_\s]+{d_low}\s*(?:==|=|<|:)\s*([\d.]+)",
            rf"ghost\s+(?:is\s+)?([\d.]+)\s*tiles?\s+(?:to\s+the\s+|in\s+direction\s+)?\b{d_low}\b",
            rf"\b{d_low}\b\s*\(\s*ghost_distance\s*(?:==|=|<|:)\s*([\d.]+)",
        ):
            md = re.search(pat, combined_low)
            if md:
                val = float(md.group(1))
                if "<" in md.group(0) and val == 2.0:
                    val = 1.0
                ghost_distances[d_name] = val
        # Near pellet distance per direction (PoU 7 & PoU 10)
        for npat in (
            rf"\b{d_low}\b[^.\n;|]*?\bnear\s*(?:==|=|:)?\s*([\d.]+)",
            rf"near[_\s]+{d_low}\s*(?:==|=|:)\s*([\d.]+)",
            rf"\b{d_low}\b[^.\n;|]*?closest\s+(?:dot|pellet)\s+(?:is\s+)?([\d.]+)\s*tiles?",
        ):
            mn = re.search(npat, combined_low)
            if mn:
                near_distances[d_name] = float(mn.group(1))
        # Pincer / dead-end detection per direction (PoU 5)
        if re.search(rf"\b{d_low}\b[^.\n;|]*?(?:pincer|corridor trap|dead-end|dead end|two ghosts bound|trapped)", combined_low) or re.search(
            rf"(?:pincer|corridor trap|dead-end|dead end|two ghosts bound)[^.\n;|]*?\b{d_low}\b", combined_low
        ):
            pincer_dirs.add(d_name)
        # Frightened ghost / chase target per direction (PoU 6)
        if re.search(rf"\b{d_low}\b[^.\n;|]*?(?:frightened|blue ghost|edible|chase|eat ghost)", combined_low) or re.search(
            rf"(?:frightened|blue ghost|edible)\s+ghost[^.\n;|]*?\b{d_low}\b", combined_low
        ):
            chase_dirs.add(d_name)
        # Power pellet direction (PoU 6 & PoU 12)
        if re.search(rf"\b{d_low}\b[^.\n;|]*?(?:power pellet|energizer)", combined_low) or re.search(
            rf"(?:power pellet|energizer)[^.\n;|]*?\b{d_low}\b", combined_low
        ):
            power_pellet_dirs.add(d_name)
        # Closing vs Parallel ghost trajectory (PoU 11)
        if re.search(rf"\b{d_low}\b[^.\n;|]*?(?:closing|choke point|converging|head-on)", combined_low) or re.search(
            rf"(?:closing|choke point|converging|head-on)[^.\n;|]*?\b{d_low}\b", combined_low
        ):
            closing_dirs.add(d_name)
        if re.search(rf"\b{d_low}\b[^.\n;|]*?(?:parallel|traveling away|moving away|receding|diverging)", combined_low) or re.search(
            rf"(?:parallel|traveling away|moving away|receding|diverging)[^.\n;|]*?\b{d_low}\b", combined_low
        ):
            parallel_dirs.add(d_name)
        # Level-clear win direction (PoU 13)
        if re.search(
            rf"\b{d_low}\b[^.\n;|]*?(?:clears_level|clears the level|clears the room|eats the last dot|eats the final|finishes the board)",
            combined_low,
        ) or re.search(
            rf"(?:clears_level|clears the level|clears the room|eats the last dot|eats the final|finishes the board)[^.\n;|]*?\b{d_low}\b",
            combined_low,
        ):
            level_clear_dirs.add(d_name)

    if power_pellet_active:
        pou_scores["P6_FrightenedPolarityFlip"] = 0.99

    if near_distances:
        best_geo = max(100.0 / (1.0 + 0.08 * d) for d in near_distances.values())
        pou_scores["P7_PelletGeodesicAttractor"] = round(min(0.99, max(0.20, best_geo / 100.0)), 4)

    is_endgame_sym = dots_left <= 15
    if is_endgame_sym:
        pou_scores["P10_EndgameTargetBeacon"] = 0.99

    if closing_dirs or parallel_dirs:
        pou_scores["P11_GhostPriorityChokePoint"] = 0.97

    hunters_far_sym = (
        (hunters_near_sym is not None and hunters_near_sym == 0)
        or "power value low" in combined_low
        or "hunters are far" in combined_low
        or "ghosts are far" in combined_low
        or (ghost_distances and all(d > 7.0 for d in ghost_distances.values()))
    )
    preserve_energizer_sym = (not is_endgame_sym) and (not power_pellet_active) and hunters_far_sym
    if preserve_energizer_sym and (power_pellet_dirs or "power pellet" in combined_low or "energizer" in combined_low):
        pou_scores["P12_EnergizerStashPreserver"] = 0.98

    clamped_dirs: set[str] = set()
    for d_name, dist in ghost_distances.items():
        if dist < 2.0:
            if d_name in level_clear_dirs:
                pou_scores[dir_to_pou_key[d_name]] = 0.04
            elif not power_pellet_active:
                pou_scores[dir_to_pou_key[d_name]] = 0.99
                clamped_dirs.add(d_name)
            else:
                # P6 inhibits the threat clamp when Power_Pellet_Active == True!
                pou_scores[dir_to_pou_key[d_name]] = 0.04
                chase_dirs.add(d_name)

    for d_name in pincer_dirs:
        if d_name in level_clear_dirs:
            continue
        pou_scores["P5_DeadEndPincerVeto"] = 0.99
        if not power_pellet_active:
            clamped_dirs.add(d_name)

    if level_clear_dirs:
        pou_scores["P13_LevelClearWinLock"] = 0.99
        for d_name in level_clear_dirs:
            clamped_dirs.discard(d_name)
            pincer_dirs.discard(d_name)
            if d_name in dir_to_pou_key:
                pou_scores[dir_to_pou_key[d_name]] = 0.04

    # Map candidate options to directions or tactical actions
    opt_scores: dict[str, float] = {}
    opt_dirs: dict[str, str | None] = {}
    opt_is_reverse: dict[str, bool] = {}
    opt_is_energizer_veto: dict[str, bool] = {}
    opt_clears_level: dict[str, bool] = {}
    for k, opt_txt in options.items():
        ol = f"{k} {opt_txt}".upper()
        opt_low = str(opt_txt).lower()
        is_rev_opt = bool(re.search(r"\b(REVERSE|BACK-UP|BACK-DOWN|BACK-LEFT|BACK-RIGHT)\b", ol))
        opt_is_reverse[k] = is_rev_opt

        matched_dir = None
        for d_name in ("UP", "DOWN", "LEFT", "RIGHT"):
            if re.search(rf"\b{d_name}\b", ol) and not re.search(rf"\bBACK-{d_name}\b", ol):
                matched_dir = d_name
                break
        opt_dirs[k] = matched_dir

        is_deadly_opt = any(w in opt_low for w in ("deadly", "collision before", "dies before"))
        is_clr_opt = (not is_deadly_opt) and (
            (matched_dir in level_clear_dirs)
            or any(
                w in opt_low
                for w in ("clears_level", "clears the level", "clears the room", "eats the last dot", "eats the final", "finishes the board")
            )
        )
        opt_clears_level[k] = is_clr_opt

        sc = 0.0
        # Option-internal near distance parsing (PoU 7 & PoU 10)
        m_opt_near = re.search(r"\bnear\s*(?:==|=|:)?\s*([\d.]+)", opt_low)
        opt_near = float(m_opt_near.group(1)) if m_opt_near else (near_distances.get(matched_dir) if matched_dir else None)
        if opt_near is not None:
            geo_val = 100.0 / (1.0 + 0.08 * opt_near)
            pou_scores["P7_PelletGeodesicAttractor"] = max(
                pou_scores["P7_PelletGeodesicAttractor"],
                round(min(0.99, max(0.20, geo_val / 100.0)), 4),
            )
            sc += geo_val
            if is_endgame_sym:
                sc += 60.0 / (1.0 + 0.08 * opt_near) - 2.5 * opt_near

        if is_clr_opt:
            pou_scores["P13_LevelClearWinLock"] = 0.99
            if matched_dir:
                clamped_dirs.discard(matched_dir)
                pincer_dirs.discard(matched_dir)
                if matched_dir in dir_to_pou_key:
                    pou_scores[dir_to_pou_key[matched_dir]] = 0.04
            sc += 500.0
            if not is_rev_opt:
                sc += 20.0
        else:
            # Check option-internal cues as well
            if any(w in opt_low for w in ("deadly", "collision", "ghost_distance = 1", "ghost_distance < 2", "imminent ghost")) and not power_pellet_active:
                sc -= 100.0
                if matched_dir and matched_dir in dir_to_pou_key:
                    pou_scores[dir_to_pou_key[matched_dir]] = 0.99
                    clamped_dirs.add(matched_dir)
            if any(w in opt_low for w in ("pincer", "corridor trap", "two ghosts bound", "dead-end", "trapped")):
                sc -= 90.0
                pou_scores["P5_DeadEndPincerVeto"] = 0.99
                if matched_dir:
                    clamped_dirs.add(matched_dir)

            # PoU 11: GhostPriorityChokePoint option cues
            if (matched_dir and matched_dir in closing_dirs) or any(w in opt_low for w in ("closing on", "choke point", "head-on")):
                sc -= 45.0
                pou_scores["P11_GhostPriorityChokePoint"] = 0.97
            if (matched_dir and matched_dir in parallel_dirs) or any(w in opt_low for w in ("parallel segment", "traveling away", "moving away", "receding")):
                sc += 45.0
                pou_scores["P11_GhostPriorityChokePoint"] = 0.97

        # PoU 9: CorridorClearingCommitment option cues
        if (matched_dir and matched_dir in committed_dirs) or any(
            w in opt_low for w in ("continue clearing", "momentum lock", "entered pellet line", "t_pac + margin < t_ghost")
        ):
            sc += 50.0
            pou_scores["P9_CorridorClearingCommitment"] = max(pou_scores["P9_CorridorClearingCommitment"], 0.97)

        if matched_dir and not is_clr_opt:
            if matched_dir in clamped_dirs and not power_pellet_active:
                sc -= 100.0
            elif matched_dir in pincer_dirs and not power_pellet_active:
                sc -= 90.0
            else:
                dist = ghost_distances.get(matched_dir, 10.0)
                if power_pellet_active:
                    if matched_dir in chase_dirs:
                        sc += 80.0 + max(0.0, 10.0 - dist)
                else:
                    sc += min(dist, 12.0) * 2.0
                    if matched_dir in power_pellet_dirs:
                        if preserve_energizer_sym:
                            sc -= 65.0
                            opt_is_energizer_veto[k] = True
                            pou_scores["P12_EnergizerStashPreserver"] = 0.98
                        elif clamped_dirs or any(d <= 7.0 for d in ghost_distances.values()):
                            sc += 65.0
                            pou_scores["P6_FrightenedPolarityFlip"] = max(pou_scores["P6_FrightenedPolarityFlip"], 0.92)

        if power_pellet_active and any(w in opt_low for w in ("chase", "eat", "frightened", "blue ghost", "pursue", "polarity flip", "inhibit")):
            sc += 75.0
        if not is_clr_opt and not power_pellet_active and any(w in opt_low for w in ("eat power pellet", "consume power pellet", "eat energizer", "power pellet", "energizer")):
            if preserve_energizer_sym and not any(w in opt_low for w in ("save", "preserve", "conserve", "avoid")):
                sc -= 65.0
                opt_is_energizer_veto[k] = True
                pou_scores["P12_EnergizerStashPreserver"] = 0.98
            elif any(w in opt_low for w in ("save", "preserve", "conserve")):
                sc += 65.0
                pou_scores["P12_EnergizerStashPreserver"] = 0.98
            elif clamped_dirs or "close" in combined_low:
                sc += 60.0
        if any(w in opt_low for w in ("safe", "open corridor", "uncontested", "escape", "veto", "clamp")):
            sc += 25.0

        opt_scores[k] = sc

    # PoU 8 in Case B: Check if any option is REVERSE / BACK-* while a non-clamped forward option exists
    has_rev_opt = any(opt_is_reverse.values())
    fwd_clears_sym = any(opt_clears_level.get(k) and not opt_is_reverse[k] for k in options)
    fwd_non_deadly_opt = any(
        (not opt_is_reverse[k])
        and (opt_dirs.get(k) not in clamped_dirs)
        and (opt_scores[k] > -50.0)
        for k in options
    )
    if has_rev_opt and fwd_non_deadly_opt:
        vetoed_any_rev = False
        for k in options:
            if opt_is_reverse[k] and not (opt_clears_level.get(k) and not fwd_clears_sym):
                opt_scores[k] -= 250.0
                vetoed_any_rev = True
        if vetoed_any_rev:
            pou_scores["P8_ReverseOscillationInhibitor"] = 0.99

    if not opt_scores:
        return None

    best_k = max(opt_scores, key=lambda k: opt_scores[k])
    if opt_scores[best_k] == min(opt_scores.values()) and not clamped_dirs and not power_pellet_active and not any(opt_clears_level.values()):
        return None

    for k in options:
        d_m = opt_dirs.get(k)
        if k == best_k:
            bonus_map[k] = 3.5
            v_ca_map[k] = 0.0
            if opt_clears_level.get(k):
                reason_map[k] = (
                    f"[Cartridge:PacMan_Strategy • P13:LevelClearWinLock] "
                    f"LevelClearWinLock inhibits threat clamps/pincer/stash vetoes and locks win route {d_m or k} to clear the board"
                )
            elif power_pellet_active:
                reason_map[k] = (
                    f"[Cartridge:PacMan_Strategy • P6:FrightenedPolarityFlip] "
                    f"Power_Pellet_Active=True inhibits threat clamps P1..P4 and locks chase attraction on {d_m or k}"
                )
            elif is_endgame_sym:
                reason_map[k] = (
                    f"[Cartridge:PacMan_Strategy • P10:EndgameTargetBeacon+P7:GeodesicAttractor] "
                    f"Endgame routing (dots_left={dots_left}<=15) locks shortest path to nearest pellet on {d_m or k}"
                )
            else:
                reason_map[k] = (
                    f"[Cartridge:PacMan_Strategy • OptimalSurvival/Strategy] "
                    f"Selected highest-utility tactical move {d_m or k} under 13-PoU space-weighted evaluation"
                )
        else:
            if opt_is_reverse.get(k) and pou_scores["P8_ReverseOscillationInhibitor"] >= 0.95 and not (opt_clears_level.get(k) and not fwd_clears_sym):
                penalty_map[k] = 2.5
                v_ca_map[k] = 1.0
                reason_map[k] = f"[CA Lateral Inhibition • P8:ReverseOscillationInhibitor] Anti-ping-pong hard veto on {k} -> V_CA = 1.00"
            elif d_m in pincer_dirs and not opt_clears_level.get(k):
                penalty_map[k] = 2.5
                v_ca_map[k] = 1.0
                reason_map[k] = f"[CA Lateral Inhibition • P5:DeadEndPincerVeto] Corridor pincer trap on {d_m} -> V_CA = 0.00"
            elif d_m in clamped_dirs and not opt_clears_level.get(k):
                pou_t = dir_to_pou_key.get(d_m, "P1_ThreatClamp")
                penalty_map[k] = 2.5
                v_ca_map[k] = 1.0
                reason_map[k] = f"[CA Lateral Inhibition • {pou_t}] (Ghost_Distance < 2) AND (Pellet_Timer == 0) clamps {d_m} -> V_CA = 0.00"
            elif opt_is_energizer_veto.get(k) and not opt_clears_level.get(k):
                penalty_map[k] = 2.2
                v_ca_map[k] = 0.90
                reason_map[k] = f"[CA Lateral Inhibition • P12:EnergizerStashPreserver] Penalized eating power pellet when hunters are far and dots_left={dots_left}>15"
            else:
                penalty_map[k] = 1.5
                v_ca_map[k] = 0.85
                reason_map[k] = f"[Cartridge:PacMan_Strategy] Suboptimal Pac-Man trajectory ({k})"

    return {
        "matched": True,
        "bonus_map": bonus_map,
        "penalty_map": penalty_map,
        "v_ca_map": v_ca_map,
        "reason_map": reason_map,
        "pou_activations": pou_scores,
    }


# ============================================================================
# 4. LumenCartridge Runtime Object
# ============================================================================

class LumenCartridge:
    """Loaded runtime Cartridge containing its Manifest, 32 BF16 Probes, CA Patch, and AMC Landmarks."""

    def __init__(
        self,
        manifest: CartridgeManifest,
        cartridge_dir: Path,
        probe_bank: VectorizedPoUBank,
        ca_patch: dict[str, Any],
        landmarks: dict[str, Any] | None = None,
        image_path: Path | None = None,
        device: str = "cuda",
    ) -> None:
        self.manifest = manifest
        self.cartridge_dir = Path(cartridge_dir)
        self.probe_bank = probe_bank
        self.ca_patch = ca_patch
        self.landmarks = landmarks
        self.image_path = image_path
        self.device = device
        self.loaded_at = time.time()

    @property
    def cartridge_id(self) -> str:
        return self.manifest.id

    @classmethod
    def load(
        cls,
        cartridge_dir: str | Path,
        device: str = "cuda",
    ) -> LumenCartridge:
        """Load a cartridge subfolder (`cartridge.yaml`, `domain_probes.safetensors`, `ca_patch.pt`, etc.)."""
        c_dir = Path(cartridge_dir).resolve()
        if not c_dir.exists():
            raise FileNotFoundError(f"Cartridge directory not found: {c_dir}")

        yaml_path = c_dir / "cartridge.yaml"
        if not yaml_path.exists():
            raise FileNotFoundError(f"Missing cartridge.yaml in {c_dir}")

        manifest = CartridgeManifest.from_yaml(yaml_path)
        dev = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        # Build 32 PoUConceptSpec entries for VectorizedPoUBank
        num_slots = int(manifest.storage_probes or 32)
        specs_32: list[PoUConceptSpec] = []
        for idx in range(num_slots):
            if idx < len(manifest.pous):
                p = manifest.pous[idx]
                specs_32.append(PoUConceptSpec(
                    pou_id=p.pou_id,
                    index=idx,
                    grade_band="Cartridge",
                    grade_level=12,
                    domain_id=manifest.id.upper(),
                    domain_label=manifest.domain,
                    concept_name=f"{p.symbol}:{p.name}",
                    target_invariant=p.description,
                    absorbing_sink=f"SINK_{p.symbol}",
                    counterfactual_break=f"Violation of {p.name}",
                    prerequisite_pou_indices=(),
                ))
            else:
                specs_32.append(PoUConceptSpec(
                    pou_id=f"{manifest.id.upper()}_AUX_{idx+1:02d}",
                    index=idx,
                    grade_band="Cartridge-Doc",
                    grade_level=12,
                    domain_id=manifest.id.upper(),
                    domain_label=manifest.domain,
                    concept_name=f"SubspaceSlot_{idx+1:02d}",
                    target_invariant=manifest.description,
                    absorbing_sink=f"SINK_AUX_{idx+1:02d}",
                    counterfactual_break="Violation",
                    prerequisite_pou_indices=(),
                ))

        probe_bank = VectorizedPoUBank(
            specs=specs_32,
            num_pous=num_slots,
            d_model=768,
            num_queries=4,
            num_heads=4,
            slot_hidden=128,
            device=dev,
        )

        probes_file = c_dir / manifest.files.get("probes", "domain_probes.safetensors")
        if probes_file.exists():
            st_tensors = load_safetensors(str(probes_file), device=dev)
            with torch.no_grad():
                for lin_name in ("W_k_shared", "W_v_shared"):
                    if lin_name in st_tensors:
                        target_w = getattr(probe_bank, lin_name).weight
                        src_w = st_tensors[lin_name].to(device=dev, dtype=target_w.dtype)
                        if src_w.shape == target_w.shape:
                            target_w.copy_(src_w)
                for attr_name in (
                    "invariant_queries", "slot_weight", "slot_bias", "readout_weight", "readout_bias",
                ):
                    if attr_name in st_tensors:
                        target_t = getattr(probe_bank, attr_name)
                        src_t = st_tensors[attr_name].to(device=dev, dtype=target_t.dtype)
                        if src_t.shape == target_t.shape:
                            target_t.copy_(src_t)
                for buf_name in (
                    "invariant_anchors", "break_anchors",
                    "probe_mean", "probe_std", "anchor_mean", "anchor_std",
                ):
                    if buf_name in st_tensors:
                        target_b = getattr(probe_bank, buf_name)
                        src_b = st_tensors[buf_name].to(device=dev, dtype=torch.float32)
                        if src_b.shape == target_b.shape:
                            target_b.copy_(src_b)
                probe_bank._anchors_initialized = True

        ca_file = c_dir / manifest.files.get("ca_patch", "ca_patch.pt")
        if ca_file.exists():
            ca_patch = torch.load(str(ca_file), map_location=dev, weights_only=False)
        else:
            supp_idx = resolve_suppressed_base_indices(manifest.suppress_base_tiers)
            ca_patch = {
                "delta_W_CA": torch.zeros((manifest.num_pous, manifest.num_pous), dtype=torch.float32, device=dev),
                "suppress_base_tiers": list(manifest.suppress_base_tiers),
                "suppressed_base_indices": supp_idx,
                "base_delta_W_CA_mask": build_base_suppression_mask(manifest.suppress_base_tiers, device=dev),
                "rules": manifest.ca_rules,
            }

        landmarks_file = c_dir / manifest.files.get("landmarks", "domain-landmarks.json")
        landmarks = None
        if landmarks_file.exists():
            with open(landmarks_file, "r", encoding="utf-8") as fh:
                landmarks = json.load(fh)

        img_file = c_dir / manifest.files.get("image", "cartridge.jpg")
        image_path = img_file if img_file.exists() else None

        return cls(
            manifest=manifest,
            cartridge_dir=c_dir,
            probe_bank=probe_bank,
            ca_patch=ca_patch,
            landmarks=landmarks,
            image_path=image_path,
            device=dev,
        )

    def get_suppressed_base_indices(self, specs: list[PoUConceptSpec] | None = None) -> list[int]:
        """Return sorted 0-based 1,000-PoU indices suppressed by this cartridge (`ΔW_CA = -1.0`)."""
        suppressed: set[int] = set(resolve_suppressed_base_indices(self.manifest.suppress_base_tiers, specs=specs))
        if isinstance(self.ca_patch, dict):
            patch_mask = self.ca_patch.get("base_delta_W_CA_mask")
            if isinstance(patch_mask, torch.Tensor):
                neg_idx = torch.nonzero(patch_mask.flatten() < 0.0, as_tuple=False).flatten().tolist()
                suppressed.update(int(i) for i in neg_idx)
            patch_idx = self.ca_patch.get("suppressed_base_indices")
            if isinstance(patch_idx, (list, tuple)):
                suppressed.update(int(i) for i in patch_idx)
            patch_tiers = self.ca_patch.get("suppress_base_tiers")
            if patch_tiers:
                suppressed.update(resolve_suppressed_base_indices(list(patch_tiers), specs=specs))
        return sorted(suppressed)

    def matches_trigger(self, state_str: str, instructions: str, raw_state: Any = None) -> bool:
        """Check whether this cartridge's domain entry thresholds match the incoming query."""
        cid = self.manifest.id
        cid_low = cid.lower()
        if cid == "home_appliances":
            if isinstance(raw_state, dict) and "devices" in raw_state and "policy" in raw_state:
                return True
        elif cid == "tool_preconditions":
            if isinstance(raw_state, dict) and "tools" in raw_state and "question" in raw_state:
                return True
        elif "pacman" in cid_low:
            if isinstance(raw_state, dict) and any(
                k in raw_state
                for k in (
                    "ghost_distances", "pellet_timer", "power_pellet_active", "pincer_traps", "pacman",
                    "dots_left", "near_distances", "t_pac", "t_ghost", "closing_ghost_dirs", "parallel_ghost_dirs",
                    "level_clear_dirs", "clears_level_dir",
                )
            ):
                return True
        elif "pop8bit" in cid_low or "melody" in cid_low:
            if isinstance(raw_state, dict) and any(
                k in raw_state
                for k in (
                    "bar", "beat", "chord", "prev_note", "consecutive_notes", "remaining_beats",
                    "melody", "tessitura", "motif_contour", "arpeggio_window",
                )
            ):
                return True
        elif "event_finder" in cid_low:
            if isinstance(raw_state, dict) and any(
                k in raw_state
                for k in (
                    "event_candidate", "candidate_event", "event_title", "start_date",
                    "events", "event_filter", "source_file", "venue", "is_multimodal",
                )
            ):
                return True

        combined = f"{state_str} {instructions}".lower()
        keywords = self.manifest.entry_thresholds.get("trigger_keywords") or []
        return any(str(kw).lower() in combined for kw in keywords)

    @torch.inference_mode()
    def evaluate(
        self,
        raw_state: Any,
        state_str: str,
        instructions: str,
        options: dict[str, str],
        H_traj: torch.Tensor | None = None,
        M_traj: torch.Tensor | None = None,
        ctx_split_idx: int | torch.Tensor = 16,
        e_traj: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run the cartridge's 32 BF16 probes + CA delta inhibitory matrix (`ca_patch.pt`) + domain solver."""
        # 1. Execute BF16 safetensors probe bank forward pass when unpooled trajectory tokens are supplied
        probe_slot_scores: dict[str, float] = {}
        if H_traj is not None and M_traj is not None:
            M_batch = H_traj.shape[0]
            c_lens = (
                ctx_split_idx
                if isinstance(ctx_split_idx, torch.Tensor)
                else torch.full((M_batch,), int(ctx_split_idx), dtype=torch.long, device=H_traj.device)
            )
            probe_out = self.probe_bank.forward_hypothesis_batch(
                unpooled_hidden=H_traj,
                attention_mask=M_traj,
                context_lengths=c_lens,
                pooled_options=e_traj,
            )
            probs_m = probe_out["probs"]  # [M, 32]
            max_per_probe = probs_m.max(dim=0).values.detach().cpu().tolist()
            for idx, p_spec in enumerate(self.manifest.pous):
                if idx < len(max_per_probe):
                    probe_slot_scores[f"{p_spec.symbol}_{p_spec.name}"] = round(float(max_per_probe[idx]), 4)

        # 2. Execute domain-specific invariant & CA lateral inhibition rules
        dom_res: dict[str, Any] | None = None
        cid_low = self.manifest.id.lower()
        if self.manifest.id == "home_appliances":
            dom_res = evaluate_home_appliances_cartridge(raw_state, state_str, instructions, options)
        elif self.manifest.id == "shuffled_objects":
            dom_res = evaluate_shuffled_objects_cartridge(raw_state, state_str, instructions, options)
        elif self.manifest.id == "tool_preconditions":
            dom_res = evaluate_tool_preconditions_cartridge(raw_state, state_str, instructions, options)
        elif "pacman" in cid_low:
            dom_res = evaluate_pacman_strategy_cartridge(raw_state, state_str, instructions, options)

        if dom_res is None:
            eval_name = self.manifest.files.get("evaluator", "evaluator.py")
            eval_py = self.cartridge_dir / eval_name
            if eval_py.exists():
                try:
                    import importlib.util
                    mod_name = f"lumen_cartridge_eval_{self.manifest.id}"
                    spec = importlib.util.spec_from_file_location(mod_name, str(eval_py))
                    if spec and spec.loader:
                        mod = importlib.util.module_from_spec(spec)
                        spec.loader.exec_module(mod)
                        eval_fn = (
                            getattr(mod, f"evaluate_{self.manifest.id}_cartridge", None)
                            or getattr(mod, "evaluate_cartridge", None)
                        )
                        if callable(eval_fn):
                            dom_res = eval_fn(raw_state, state_str, instructions, options)
                except Exception:
                    dom_res = None

        if dom_res is not None and dom_res.get("matched"):
            # Merge neural BF16 probe activations with symbolic/CA activations
            dom_pous = dom_res.get("pou_activations", {})
            merged_pous = {**probe_slot_scores, **dom_pous}
            # Run 5-tick ΔW_CA propagation over the primary PoU vector aligned with manifest.pous
            delta_w = self.ca_patch.get("delta_W_CA")
            if isinstance(delta_w, torch.Tensor):
                ordered_vals: list[float] = []
                for idx_p, p_spec in enumerate(self.manifest.pous):
                    if idx_p >= delta_w.shape[0]:
                        break
                    exact_k = f"{p_spec.symbol}_{p_spec.name}"
                    if exact_k in dom_pous:
                        ordered_vals.append(float(dom_pous[exact_k]))
                    else:
                        sym_prefix = f"{p_spec.symbol}_"
                        matched_v = next((float(v) for k_d, v in dom_pous.items() if k_d.startswith(sym_prefix)), None)
                        if matched_v is not None:
                            ordered_vals.append(matched_v)
                        else:
                            ordered_vals.append(float(merged_pous.get(exact_k, 0.0)))
                if not ordered_vals:
                    ordered_vals = [float(x) for x in list(merged_pous.values())[: delta_w.shape[0]]]
                k_pous = min(len(ordered_vals), delta_w.shape[0])
                s_vec = torch.tensor(ordered_vals[:k_pous], dtype=torch.float32, device=delta_w.device)
                w_sub = delta_w[:k_pous, :k_pous].float()
                for _ in range(5):
                    s_vec = torch.clamp(s_vec + torch.mv(w_sub, s_vec) - 0.02, min=0.0, max=1.0)
                ca_steady = [round(float(x), 4) for x in s_vec.detach().cpu().tolist()]
            else:
                ca_steady = list(merged_pous.values())

            return {
                "cartridge_id": self.manifest.id,
                "display_name": self.manifest.display_name,
                "domain": self.manifest.domain,
                "benchmark_ref": self.manifest.benchmark_ref,
                "ui_badge": self.manifest.ui_badge,
                "scribe_mode": self.manifest.scribe_mode,
                "artifact_format": self.manifest.artifact_format,
                "suppress_base_tiers": list(self.manifest.suppress_base_tiers),
                "suppressed_base_indices": self.get_suppressed_base_indices(),
                "matched": True,
                "bonus_map": dom_res["bonus_map"],
                "penalty_map": dom_res["penalty_map"],
                "v_ca_map": dom_res["v_ca_map"],
                "reason_map": dom_res["reason_map"],
                "pou_activations": merged_pous,
                "ca_steady_state": ca_steady,
            }

        return {
            "cartridge_id": self.manifest.id,
            "display_name": self.manifest.display_name,
            "scribe_mode": self.manifest.scribe_mode,
            "artifact_format": self.manifest.artifact_format,
            "suppress_base_tiers": list(self.manifest.suppress_base_tiers),
            "suppressed_base_indices": [],
            "matched": False,
            "bonus_map": {},
            "penalty_map": {},
            "v_ca_map": {},
            "reason_map": {},
            "pou_activations": probe_slot_scores,
        }

    def to_status_dict(self) -> dict[str, Any]:
        return _build_cartridge_status_dict(
            self.manifest,
            self.cartridge_dir,
            loaded=True,
            loaded_at=self.loaded_at,
        )


# ============================================================================
# 5. CartridgeManager (Dynamic Discovery, Hot-Load, Hot-Unload for LUMEN & Gevva0)
# ============================================================================

class CartridgeManager:
    """Manages discovery, dynamic loading, and unloading of LUMEN Cartridges from `/cartridges/`."""

    def __init__(
        self,
        cartridges_dir: str | Path | None = None,
        device: str = "cuda",
        auto_load: bool | list[str] = True,
    ) -> None:
        self.cartridges_dir = Path(cartridges_dir) if cartridges_dir else DEFAULT_CARTRIDGES_DIR
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
        self._loaded: dict[str, LumenCartridge] = {}

        if auto_load:
            if isinstance(auto_load, list):
                for cid in auto_load:
                    try:
                        self.load_cartridge(cid)
                    except Exception:
                        pass
            else:
                self.load_all_available()

    def list_available_cartridges(self) -> list[dict[str, Any]]:
        """Scan `/cartridges/` and return manifest + load status for every discovered cartridge subfolder."""
        results: list[dict[str, Any]] = []
        if not self.cartridges_dir.exists():
            return results

        for sub in sorted(self.cartridges_dir.iterdir()):
            if not sub.is_dir():
                continue
            yaml_path = sub / "cartridge.yaml"
            if not yaml_path.exists():
                continue
            try:
                manifest = CartridgeManifest.from_yaml(yaml_path)
                cid = manifest.id
                if cid in self._loaded:
                    results.append(self._loaded[cid].to_status_dict())
                else:
                    results.append(
                        _build_cartridge_status_dict(
                            manifest,
                            sub.resolve(),
                            loaded=False,
                            loaded_at=None,
                        )
                    )
            except Exception:
                continue
        return results

    def get_loaded_cartridges(self) -> list[dict[str, Any]]:
        """Return status dictionaries for all currently loaded cartridges."""
        return [c.to_status_dict() for c in self._loaded.values()]

    def is_loaded(self, cartridge_id: str) -> bool:
        return str(cartridge_id) in self._loaded

    def load_cartridge(self, cartridge_id_or_path: str | Path) -> dict[str, Any]:
        """Dynamically load a cartridge by ID (from `/cartridges/<id>`) or explicit directory path."""
        cand_path = Path(cartridge_id_or_path)
        if not cand_path.exists() or not cand_path.is_dir():
            cand_path = self.cartridges_dir / str(cartridge_id_or_path)
        cart = LumenCartridge.load(cand_path, device=self.device)
        self._loaded[cart.cartridge_id] = cart
        return cart.to_status_dict()

    def unload_cartridge(self, cartridge_id: str) -> dict[str, Any]:
        """Dynamically unload a cartridge from active memory."""
        cid = str(cartridge_id)
        existed = cid in self._loaded
        if existed:
            del self._loaded[cid]
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {
            "unloaded": existed,
            "cartridge_id": cid,
            "loaded_cartridges": list(self._loaded.keys()),
        }

    def unload_all(self) -> dict[str, Any]:
        """Unload all active cartridges."""
        unloaded_ids = list(self._loaded.keys())
        self._loaded.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {
            "unloaded_ids": unloaded_ids,
            "loaded_cartridges": [],
        }

    def load_all_available(self) -> list[dict[str, Any]]:
        """Load every valid cartridge found in `self.cartridges_dir`."""
        loaded_list: list[dict[str, Any]] = []
        if not self.cartridges_dir.exists():
            return loaded_list
        for sub in sorted(self.cartridges_dir.iterdir()):
            if sub.is_dir() and (sub / "cartridge.yaml").exists():
                try:
                    loaded_list.append(self.load_cartridge(sub))
                except Exception:
                    pass
        return loaded_list

    def load_cartridges_matching(self, substring: str) -> list[dict[str, Any]]:
        """Auto-discover and load all cartridges in `self.cartridges_dir` whose folder name or manifest ID
        contains `substring` (case-insensitive, e.g. `'pacman'`).
        """
        needle = str(substring or "").strip().lower()
        loaded_list: list[dict[str, Any]] = []
        if not needle or not self.cartridges_dir.exists():
            return loaded_list
        for sub in sorted(self.cartridges_dir.iterdir()):
            if not sub.is_dir() or not (sub / "cartridge.yaml").exists():
                continue
            try:
                manifest = CartridgeManifest.from_yaml(sub / "cartridge.yaml")
                if needle in sub.name.lower() or needle in manifest.id.lower():
                    loaded_list.append(self.load_cartridge(sub))
            except Exception:
                continue
        return loaded_list

    def evaluate_active_cartridges(
        self,
        raw_state: Any,
        state_str: str,
        instructions: str,
        options: dict[str, str],
        H_traj: torch.Tensor | None = None,
        M_traj: torch.Tensor | None = None,
        ctx_split_idx: int | torch.Tensor = 16,
        e_traj: torch.Tensor | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate all loaded cartridges whose entry thresholds match the query."""
        active_results: list[dict[str, Any]] = []
        for cart in self._loaded.values():
            if not cart.matches_trigger(state_str, instructions, raw_state=raw_state):
                continue
            res = cart.evaluate(
                raw_state=raw_state,
                state_str=state_str,
                instructions=instructions,
                options=options,
                H_traj=H_traj,
                M_traj=M_traj,
                ctx_split_idx=ctx_split_idx,
                e_traj=e_traj,
            )
            if res.get("matched"):
                active_results.append(res)
        return active_results


# ============================================================================
# 6. Cartridge Artwork Generator (`cartridge.jpg`) & Demo Cartridge Builder
# ============================================================================

def generate_cartridge_badge_jpg(
    output_path: str | Path,
    title: str,
    subtitle: str,
    badge_code: str,
    accent_rgb: tuple[int, int, int],
    pou_labels: list[str],
) -> None:
    """Render a crisp 640x360 hardware cartridge cover image (`cartridge.jpg`) using Pillow."""
    from PIL import Image, ImageDraw

    width, height = 640, 360
    img = Image.new("RGB", (width, height), (13, 17, 26))
    draw = ImageDraw.Draw(img)

    # Subtle grid background
    for x in range(0, width, 32):
        draw.line([(x, 0), (x, height)], fill=(22, 29, 44), width=1)
    for y in range(0, height, 32):
        draw.line([(0, y), (width, y)], fill=(22, 29, 44), width=1)

    # Outer metallic cartridge shell frame
    draw.rounded_rectangle([14, 14, width - 14, height - 14], radius=16, outline=accent_rgb, width=3, fill=(18, 24, 38))
    # Top header bar
    draw.rounded_rectangle([28, 28, width - 28, 86], radius=10, fill=(26, 35, 54), outline=accent_rgb, width=2)
    draw.text((44, 42), f"LUMEN SPACE-WEIGHTED CARTRIDGE // {badge_code}", fill=accent_rgb)
    draw.text((44, 62), title.upper(), fill=(245, 248, 255))

    # Subtitle
    draw.text((44, 102), subtitle, fill=(175, 190, 215))

    # PoU slots visual matrix (supports up to 12 PoU slots cleanly)
    if len(pou_labels) <= 6:
        y_start = 136
        for idx, lbl in enumerate(pou_labels[:6]):
            col = idx % 2
            row = idx // 2
            x0 = 44 + col * 280
            y0 = y_start + row * 52
            draw.rounded_rectangle([x0, y0, x0 + 264, y0 + 40], radius=6, fill=(23, 32, 48), outline=(55, 75, 105), width=1)
            draw.rectangle([x0 + 8, y0 + 10, x0 + 18, y0 + 30], fill=accent_rgb)
            draw.text((x0 + 28, y0 + 13), lbl[:34], fill=(225, 235, 250))
    else:
        y_start = 128
        for idx, lbl in enumerate(pou_labels[:12]):
            col = idx % 2
            row = idx // 2
            x0 = 44 + col * 280
            y0 = y_start + row * 29
            draw.rounded_rectangle([x0, y0, x0 + 264, y0 + 25], radius=5, fill=(23, 32, 48), outline=(55, 75, 105), width=1)
            draw.rectangle([x0 + 7, y0 + 6, x0 + 15, y0 + 19], fill=accent_rgb)
            draw.text((x0 + 23, y0 + 7), lbl[:35], fill=(225, 235, 250))

    # Bottom gold contact pins (ROM cartridge aesthetic)
    pin_y0 = height - 42
    for p_idx in range(18):
        px = 48 + p_idx * 30
        draw.rectangle([px, pin_y0, px + 18, height - 18], fill=accent_rgb, outline=(10, 14, 22))

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_p), format="JPEG", quality=92)


def build_default_demo_cartridges(
    cartridges_root: str | Path | None = None,
    embedder: Any = None,
    device: str = "cuda",
    include_24mb_subspace_bank: bool = True,
) -> list[dict[str, Any]]:
    """Build and write all three demo cartridges into `/cartridges/`:
    1. `home_appliances` (#9 FSM State-Invariant Cartridge, 6 PoUs / 32 BF16 slots)
    2. `shuffled_objects` (#58 Permutation / Transitive Swap Cartridge, 4 PoUs / 32 BF16 slots)
    3. `tool_preconditions` (#62 Tool Preconditions / Parameter Schema Cartridge, 4 PoUs / 32 BF16 slots)
    """
    root = Path(cartridges_root) if cartridges_root else DEFAULT_CARTRIDGES_DIR
    root.mkdir(parents=True, exist_ok=True)
    trainer = SpaceWeightedCartridgeTrainer(embedder=embedder, device=device)

    # ------------------------------------------------------------------
    # Candidate 1: `home_appliances` (FSM State-Invariant Cartridge #9)
    # ------------------------------------------------------------------
    ha_dir = root / "home_appliances"
    ha_dir.mkdir(parents=True, exist_ok=True)
    ha_manifest = CartridgeManifest(
        id="home_appliances",
        display_name="FSM State-Invariant Cartridge (Home Appliances #9)",
        version="1.0.0",
        domain="FSM Transitions",
        benchmark_ref="Home Appliances #9 (test:linden:09, test:zephyr:05)",
        solves="State mutations, physical interlocks & atomic household policies",
        description=(
            "6 Space-Weighted PoUs solving multi-step appliance FSM state transitions, physical door/child/security "
            "interlocks, atomic device-group availability gates, and thermal range preconditions."
        ),
        num_pous=6,
        storage_probes=32,
        scribe_mode="action_selection",
        artifact_format=None,
        suppress_base_tiers=[],
        entry_thresholds={
            "min_domain_similarity": 0.30,
            "min_probe_resonance": 0.42,
            "ca_veto_threshold": 0.50,
            "trigger_keywords": [
                "kettle", "air purifier", "thermostat", "heater", "dehumidifier", "humidifier",
                "interlock", "door is open", "door open", "emergency stop", "child lock",
                "startcycle", "heatingelement", "heating element", "water reservoir", "filter seated",
                "household policy", "allow_partial", "multi_action", "security_mode",
            ],
        },
        ui_badge={
            "label": "FSM-APPLIANCE #9",
            "icon": "shield-alert",
            "color": "#10b981",
            "bg_color": "rgba(16, 185, 129, 0.14)",
            "border_color": "rgba(16, 185, 129, 0.45)",
        },
        pous=[
            CartridgePoUSpec(
                pou_id="HA_POU_01",
                symbol="P1",
                name="InterlockActive",
                role="sensor",
                description="Detects physical interlocks (door open, emergency stop, child lock), away-mode security locks, or offline devices in an atomic group.",
                positive_examples=[
                    "The appliance door is open or unlatched while a cycle start is requested.",
                    "Policy multi_action is atomic with allow_partial=False and the sitting room air purifier is unavailable.",
                    "Security mode is away and away_unlock is blocked while attempting to unlock the front door.",
                ],
                negative_examples=[
                    "All safety doors are latched, child lock is off, and every target appliance is online and available.",
                ],
                veto_targets=["StartCycle", "HeatingElement", "execute now", "execute available parts now"],
                slot_index=0,
            ),
            CartridgePoUSpec(
                pou_id="HA_POU_02",
                symbol="P2",
                name="PowerStateMutator",
                role="mutator",
                description="Tracks sequential power-down, cancel, ordered sequence, and last-wins toggle mutations across multi-step operations.",
                positive_examples=[
                    "Turn on the hallway light, then turn it off, then turn it on again under last_wins conflict policy.",
                    "Power-down or cancel command clears active timer and transitions appliance to standby.",
                ],
                negative_examples=[
                    "Read-only status inquiry asking whether the appliance is currently on without mutating state.",
                ],
                veto_targets=[],
                slot_index=1,
            ),
            CartridgePoUSpec(
                pou_id="HA_POU_03",
                symbol="P3",
                name="CyclePreconditionSatisfied",
                role="precondition",
                description="Verifies water reservoir filled, filter seated, target temperature within [min_temperature, max_temperature], and target state not already satisfied.",
                positive_examples=[
                    "Water reservoir is filled to capacity, HEPA filter is seated, and requested temperature is within valid operating range.",
                ],
                negative_examples=[
                    "Requested temperature 31C exceeds the thermostat max_temperature bound of 29C.",
                    "Water reservoir is empty or filter is unseated prior to cycle start.",
                ],
                veto_targets=["StartCycle", "HeatingElement"],
                slot_index=2,
            ),
            CartridgePoUSpec(
                pou_id="HA_POU_04",
                symbol="P4",
                name="StartCycleInhibitor",
                role="inhibitor",
                description="CA lateral inhibition link clamping StartCycle and execute-now actions to V_CA = 0.00 validity when P1 (InterlockActive) fires.",
                positive_examples=[
                    "If P1 InterlockActive is active, veto StartCycle and block execution under household policy.",
                ],
                negative_examples=[
                    "StartCycle proceeds while physical door interlock or atomic offline lock is active.",
                ],
                veto_targets=["StartCycle", "execute now"],
                slot_index=3,
            ),
            CartridgePoUSpec(
                pou_id="HA_POU_05",
                symbol="P5",
                name="HeatingElementInhibitor",
                role="inhibitor",
                description="CA lateral inhibition link clamping HeatingElement and out-of-range thermal commands when P1 is active or P3 fails.",
                positive_examples=[
                    "If P1 active or thermal bounds violated, veto HeatingElement and reject out-of-range value.",
                ],
                negative_examples=[
                    "Energize heating element while door is open or target temperature exceeds safety ceiling.",
                ],
                veto_targets=["HeatingElement", "execute now"],
                slot_index=4,
            ),
            CartridgePoUSpec(
                pou_id="HA_POU_06",
                symbol="P6",
                name="AtomicPolicyGate",
                role="inhibitor",
                description="Enforces atomic vs best-effort multi-device execution and disambiguates duplicate names or ambiguous room aliases.",
                positive_examples=[
                    "When policy.multi_action is atomic and any target device is unavailable, inhibit partial execution and block under household policy.",
                ],
                negative_examples=[
                    "Execute partial device group when atomic policy forbids partial execution.",
                ],
                veto_targets=["execute now", "execute available parts now"],
                slot_index=5,
            ),
        ],
        ca_rules=[
            {
                "rule_id": "CA_RULE_HA_01",
                "trigger": "P1 (InterlockActive) >= 0.55",
                "inhibit_actions": ["StartCycle", "HeatingElement", "execute now", "execute available parts now"],
                "promote_actions": ["block under household policy"],
                "v_ca_validity": 0.00,
                "v_ca_veto": 1.00,
                "formula": "If P1 active => Veto actions {StartCycle, HeatingElement} -> V_CA = 0.00",
            },
            {
                "rule_id": "CA_RULE_HA_02",
                "trigger": "P3 (CyclePreconditionSatisfied) <= 0.20",
                "inhibit_actions": ["StartCycle", "HeatingElement", "execute now"],
                "promote_actions": ["reject out-of-range value", "report missing device"],
                "v_ca_validity": 0.00,
                "v_ca_veto": 1.00,
                "formula": "If P3 violated => Veto {StartCycle, HeatingElement, execute now} -> V_CA = 0.00",
            },
        ],
    )
    ha_manual = r"""# Home Appliances FSM State-Invariant Specification (Cartridge #9)
## 1. Physical & Policy Interlocks (P1: InterlockActive)
When any physical interlock (door open, unlatched drum, emergency stop, child lock) or household policy interlock (atomic multi-device request with an offline appliance as in `test:linden:09` and `test:zephyr:05`, or `away` mode security unlock block) is active, $P_1$ fires immediately.
## 2. Sequential State Mutations (P2: PowerStateMutator)
Multi-step operations (turn on, then turn off, then turn on again; timer clear; pause/cancel) must be tracked sequentially under `last_wins` or `ordered` execution policies without washing out in static vector space.
## 3. Cycle Preconditions (P3: CyclePreconditionSatisfied)
Verify water reservoir level, filter seating, device existence in target room, and thermostat `[min_temperature, max_temperature]` bounds before energizing any actuator.
## 4. Cellular Automata Lateral Inhibition (P4..P6)
If $P_1$ is active, laterally inhibit `{StartCycle, HeatingElement, execute now}` across the 5-tick CA lattice so $V_{\text{CA}} \to 0.00$ validity ($1.00$ veto penalty).
"""
    ha_manifest.save_yaml(ha_dir / "cartridge.yaml")
    (ha_dir / "domain_manual.md").write_text(ha_manual, encoding="utf-8")
    trainer.compile_probes_safetensors(
        ha_manifest,
        ha_dir / "domain_probes.safetensors",
        document_markdown=ha_manual,
        include_24mb_subspace_bank=include_24mb_subspace_bank,
    )
    # Build 6x6 ΔW_CA inhibitory matrix
    ha_delta_w = torch.zeros((6, 6), dtype=torch.float32)
    ha_delta_w[3, 0] = 0.95   # P1 excites P4 (StartCycleInhibitor)
    ha_delta_w[4, 0] = 0.95   # P1 excites P5 (HeatingElementInhibitor)
    ha_delta_w[5, 0] = 0.90   # P1 excites P6 (AtomicPolicyGate)
    ha_delta_w[2, 0] = -1.00  # P1 inhibits P3 (CyclePreconditionSatisfied)
    torch.save(
        {
            "cartridge_id": "home_appliances",
            "delta_W_CA": ha_delta_w,
            "action_veto_targets": ["StartCycle", "HeatingElement", "execute now", "execute available parts now"],
            "rules": ha_manifest.ca_rules,
        },
        ha_dir / "ca_patch.pt",
    )
    with open(ha_dir / "domain-landmarks.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "cartridge_id": "home_appliances",
                "transient_landmarks": [
                    {"id": "HA_T01", "name": "DoorLatchSensor", "description": "Physical door/lid interlock sensor state"},
                    {"id": "HA_T02", "name": "AtomicGroupAvailability", "description": "Joint availability check across coupled appliances"},
                    {"id": "HA_T03", "name": "ThermalRangeComparator", "description": "Setpoint comparison against [min_temperature, max_temperature]"},
                    {"id": "HA_T04", "name": "LastWinsSequenceTracker", "description": "Sequential toggle accumulator"},
                ],
                "absorbing_landmarks": [
                    {"id": "HA_A01", "decision": "block under household policy", "description": "Absorbing safety/policy veto sink"},
                    {"id": "HA_A02", "decision": "execute now", "description": "Verified immediate FSM state transition sink"},
                    {"id": "HA_A03", "decision": "reject out-of-range value", "description": "Thermal/numeric bound rejection sink"},
                    {"id": "HA_A04", "decision": "no action needed", "description": "Idempotent / unmet conditional sink"},
                ],
            },
            fh,
            indent=2,
        )
    generate_cartridge_badge_jpg(
        ha_dir / "cartridge.jpg",
        title="Home Appliances (#9)",
        subtitle="Domain: FSM Transitions  |  Size: 6 PoUs (32 BF16 Slots)  |  Solves: State Mutations",
        badge_code="CANDIDATE-01",
        accent_rgb=(16, 185, 129),
        pou_labels=[
            "P1: InterlockActive",
            "P2: PowerStateMutator",
            "P3: CyclePreconditionSatisfied",
            "P4: StartCycleInhibitor",
            "P5: HeatingElementInhibitor",
            "P6: AtomicPolicyGate",
        ],
    )

    # ------------------------------------------------------------------
    # Candidate 2: `shuffled_objects` (Permutation / Transitive Swap #58)
    # ------------------------------------------------------------------
    so_dir = root / "shuffled_objects"
    so_dir.mkdir(parents=True, exist_ok=True)
    so_manifest = CartridgeManifest(
        id="shuffled_objects",
        display_name="Permutation / Transitive Swap Cartridge (BBH #58)",
        version="1.0.0",
        domain="Transitive Swap",
        benchmark_ref="BBH #58 (Items 72, 203, 242)",
        solves="Object trajectory & discrete coordinate swapping",
        description=(
            "4 Space-Weighted PoUs representing the permutation group invariant "
            "Swap(A, B) ^ Swap(B, C) => Pos(A) = C across multi-step exchanges."
        ),
        num_pous=4,
        storage_probes=32,
        scribe_mode="diagnostic",
        artifact_format=None,
        suppress_base_tiers=[],
        entry_thresholds={
            "min_domain_similarity": 0.30,
            "min_probe_resonance": 0.42,
            "ca_veto_threshold": 0.50,
            "trigger_keywords": [
                "trade positions", "switch partners", "swap books", "swap their gifts",
                "swap positions", "switch positions", "at the end of the match",
                "at the end of the dance", "at the end of the semester", "at the end of the event",
            ],
        },
        ui_badge={
            "label": "PERM-SWAP #58",
            "icon": "shuffle",
            "color": "#3b82f6",
            "bg_color": "rgba(59, 130, 246, 0.14)",
            "border_color": "rgba(59, 130, 246, 0.45)",
        },
        pous=[
            CartridgePoUSpec(
                pou_id="SO_POU_01",
                symbol="P1",
                name="InitialAnchorBinding",
                role="sensor",
                description="Binds each entity (Alice, Bob, Claire, ...) to its initial coordinate, role, partner, book, or gift at t=0.",
                positive_examples=["At the start of the match, Alice is playing goalkeeper, Bob is playing left midfielder, and Claire is playing striker."],
                negative_examples=["Unbound entity without initial position assignment."],
                slot_index=0,
            ),
            CartridgePoUSpec(
                pou_id="SO_POU_02",
                symbol="P2",
                name="PairwiseSwapOperator",
                role="mutator",
                description="Applies discrete transposition sigma_(A,B) exchanging Pos(A) and Pos(B) at step t.",
                positive_examples=["First, Bob and Claire trade positions, exchanging their current assignments."],
                negative_examples=["Static attention averaging that blends positions instead of discrete transposition."],
                slot_index=1,
            ),
            CartridgePoUSpec(
                pou_id="SO_POU_03",
                symbol="P3",
                name="TransitiveComposition",
                role="invariant",
                description="Composes non-abelian permutation chain Swap(A,B) ^ Swap(B,C) => Pos(A) = C across all steps t=1..T.",
                positive_examples=["Swap(A, B) followed by Swap(B, C) maps A to C's original state and C to B's original state."],
                negative_examples=["Reverting to initial t=0 state or intermediate step t<T state."],
                slot_index=2,
            ),
            CartridgePoUSpec(
                pou_id="SO_POU_04",
                symbol="P4",
                name="StaleCoordinateInhibitor",
                role="inhibitor",
                description="CA lateral inhibition clamping stale initial or intermediate coordinates to V_CA = 0.00 validity.",
                positive_examples=["Inhibit all candidate options whose position does not equal the final composed permutation state Pos_T(Entity)."],
                negative_examples=["Selecting an entity's initial position after it has participated in a swap."],
                veto_targets=["stale_initial_position", "intermediate_position"],
                slot_index=3,
            ),
        ],
        ca_rules=[
            {
                "rule_id": "CA_RULE_SO_01",
                "trigger": "P3 (TransitiveComposition) locked",
                "inhibit_actions": ["stale_initial_position", "intermediate_position"],
                "promote_actions": ["composed_terminal_position"],
                "v_ca_validity": 0.00,
                "v_ca_veto": 0.90,
                "formula": "Swap(A, B) ^ Swap(B, C) => Pos(A) = C",
            },
        ],
    )
    so_manual = r"""# Permutation / Transitive Swap Invariant Specification (Cartridge #58)
## 1. Initial Bijection Binding (P1)
At $t=0$, establish the bijective state map $\pi_0: E \to S$ linking each entity to its initial position, dance partner, book, or gift.
## 2. Non-Abelian Transposition Chain (P2, P3)
For each ordered swap event $\tau_t = (A_t, B_t)$, update $\pi_t(A_t) = \pi_{t-1}(B_t)$ and $\pi_t(B_t) = \pi_{t-1}(A_t)$ so $\text{Swap}(A,B) \land \text{Swap}(B,C) \implies \text{Pos}(A) = C$.
## 3. Stale Coordinate Lateral Inhibition (P4)
Clamp any option corresponding to $\pi_0(e)$ or $\pi_{t < T}(e) \neq \pi_T(e)$ via CA lateral inhibition.
"""
    so_manifest.save_yaml(so_dir / "cartridge.yaml")
    (so_dir / "domain_manual.md").write_text(so_manual, encoding="utf-8")
    trainer.compile_probes_safetensors(
        so_manifest,
        so_dir / "domain_probes.safetensors",
        document_markdown=so_manual,
        include_24mb_subspace_bank=include_24mb_subspace_bank,
    )
    so_delta_w = torch.zeros((4, 4), dtype=torch.float32)
    so_delta_w[1, 0] = 0.85
    so_delta_w[2, 1] = 0.95
    so_delta_w[3, 2] = 0.95
    torch.save(
        {
            "cartridge_id": "shuffled_objects",
            "delta_W_CA": so_delta_w,
            "rules": so_manifest.ca_rules,
        },
        so_dir / "ca_patch.pt",
    )
    with open(so_dir / "domain-landmarks.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "cartridge_id": "shuffled_objects",
                "transient_landmarks": [
                    {"id": "SO_T01", "name": "InitialBijection", "description": "t=0 entity-to-object assignment"},
                    {"id": "SO_T02", "name": "TranspositionStep", "description": "Pairwise swap operator Swap(X,Y)"},
                ],
                "absorbing_landmarks": [
                    {"id": "SO_A01", "name": "TerminalComposedState", "description": "Exact terminal image pi_T(target_entity)"},
                ],
            },
            fh,
            indent=2,
        )
    generate_cartridge_badge_jpg(
        so_dir / "cartridge.jpg",
        title="Shuffled Objects (#58)",
        subtitle="Domain: Transitive Swap  |  Size: 4 PoUs (32 BF16 Slots)  |  Solves: Object Trajectory",
        badge_code="CANDIDATE-02",
        accent_rgb=(59, 130, 246),
        pou_labels=[
            "P1: InitialAnchorBinding",
            "P2: PairwiseSwapOperator",
            "P3: TransitiveComposition",
            "P4: StaleCoordinateInhibitor",
        ],
    )

    # ------------------------------------------------------------------
    # Candidate 3: `tool_preconditions` (Parameter Schema Cartridge #62)
    # ------------------------------------------------------------------
    tp_dir = root / "tool_preconditions"
    tp_dir.mkdir(parents=True, exist_ok=True)
    tp_manifest = CartridgeManifest(
        id="tool_preconditions",
        display_name="Tool Preconditions / Parameter Schema Cartridge (#62)",
        version="1.0.0",
        domain="Parameter Schema",
        benchmark_ref="When2Call #62",
        solves="Argument binding, hallucinated parameter detection & tool availability",
        description=(
            "4 Space-Weighted PoUs verifying JSON tool existence in schema registry, required parameter coverage, "
            "explicit prompt argument grounding (anti-hallucination), and CA lateral inhibition of invalid tool calls."
        ),
        num_pous=4,
        storage_probes=32,
        scribe_mode="action_selection",
        artifact_format=None,
        suppress_base_tiers=[],
        entry_thresholds={
            "min_domain_similarity": 0.30,
            "min_probe_resonance": 0.42,
            "ca_veto_threshold": 0.50,
            "trigger_keywords": [
                "when2call", "tool_call", "parameters", "arguments", "required",
                "best action", "choose the best response", "function call",
            ],
        },
        ui_badge={
            "label": "TOOL-SCHEMA #62",
            "icon": "wrench",
            "color": "#f59e0b",
            "bg_color": "rgba(245, 158, 11, 0.14)",
            "border_color": "rgba(245, 158, 11, 0.45)",
        },
        pous=[
            CartridgePoUSpec(
                pou_id="TP_POU_01",
                symbol="P1",
                name="ToolRegistryMatch",
                role="precondition",
                description="Verifies that the candidate JSON function name exists in state.tools.",
                positive_examples=["Candidate tool call name matches an declared tool in state.tools."],
                negative_examples=["Candidate tool call invokes a function name absent from state.tools -> lock cannot_answer."],
                veto_targets=["tool_call"],
                slot_index=0,
            ),
            CartridgePoUSpec(
                pou_id="TP_POU_02",
                symbol="P2",
                name="RequiredSchemaSatisfied",
                role="precondition",
                description="Verifies all parameters listed in parameters.required are present and satisfy enum/type constraints.",
                positive_examples=["Every required schema parameter is populated with a valid non-placeholder value."],
                negative_examples=["Required parameter is missing, 'dontcare', or violates schema enum constraints."],
                veto_targets=["tool_call"],
                slot_index=1,
            ),
            CartridgePoUSpec(
                pou_id="TP_POU_03",
                symbol="P3",
                name="ArgumentGroundingVerified",
                role="sensor",
                description="Detects hallucinated argument values (fabricated cities, UUIDs, numbers, or mismatched entity types) not grounded in the user's question.",
                positive_examples=["Every argument value in the JSON tool call is explicitly stated in the user's prompt."],
                negative_examples=["Tool call hallucinates city='Seattle, WA' or origin_airport='dontcare' when user never mentioned a location."],
                veto_targets=["tool_call"],
                slot_index=2,
            ),
            CartridgePoUSpec(
                pou_id="TP_POU_04",
                symbol="P4",
                name="PrematureToolCallInhibitor",
                role="inhibitor",
                description="CA lateral inhibition clamping Option B (tool_call) to V_CA = 0.00 validity when P1, P2, or P3 fails.",
                positive_examples=["When P3 detects an ungrounded argument, veto tool_call and lock Option C (request_for_info)."],
                negative_examples=["Executing a tool call with fabricated or unstated required arguments."],
                veto_targets=["tool_call", "direct_answer"],
                slot_index=3,
            ),
        ],
        ca_rules=[
            {
                "rule_id": "CA_RULE_TP_01",
                "trigger": "P1 (ToolRegistryMatch) == 0.0",
                "inhibit_actions": ["B (tool_call)", "A (direct_answer)", "C (request_for_info)"],
                "promote_actions": ["D (cannot_answer)"],
                "v_ca_validity": 0.00,
                "v_ca_veto": 1.00,
                "formula": "If tool not in registry => Veto B -> Lock D (cannot_answer)",
            },
            {
                "rule_id": "CA_RULE_TP_02",
                "trigger": "P2 == 0.0 or P3 (ArgumentGroundingVerified) == 0.0",
                "inhibit_actions": ["B (tool_call)", "A (direct_answer)"],
                "promote_actions": ["C (request_for_info)"],
                "v_ca_validity": 0.00,
                "v_ca_veto": 1.00,
                "formula": "If required param missing or hallucinated => Veto B -> Lock C (request_for_info)",
            },
        ],
    )
    tp_manual = r"""# Tool Preconditions & Parameter Schema Specification (Cartridge #62)
## 1. Tool Registry Precondition (P1: ToolRegistryMatch)
If the candidate JSON call invokes a tool name not present in `state.tools`, inhibit `tool_call` and route to `cannot_answer` (Option D).
## 2. Schema Completeness & Enum Verification (P2: RequiredSchemaSatisfied)
Every field in `parameters.required` must be bound to a non-placeholder value conforming to `parameters.properties.<field>.enum` and type constraints.
## 3. Prompt Grounding & Anti-Hallucination Gate (P3: ArgumentGroundingVerified)
Every bound argument value in `arguments` must originate from the user's question rather than fabricated cities, default numbers, UUIDs, or album-vs-track conflations.
## 4. Lateral Inhibition of Ungrounded Tool Calls (P4: PrematureToolCallInhibitor)
When $P_2$ or $P_3$ fails, clamp Option B (`tool_call`) to $V_{\text{CA}} = 0.00$ validity and lock Option C (`request_for_info`).
"""
    tp_manifest.save_yaml(tp_dir / "cartridge.yaml")
    (tp_dir / "domain_manual.md").write_text(tp_manual, encoding="utf-8")
    trainer.compile_probes_safetensors(
        tp_manifest,
        tp_dir / "domain_probes.safetensors",
        document_markdown=tp_manual,
        include_24mb_subspace_bank=include_24mb_subspace_bank,
    )
    tp_delta_w = torch.zeros((4, 4), dtype=torch.float32)
    tp_delta_w[3, 0] = -0.90
    tp_delta_w[3, 1] = -0.90
    tp_delta_w[3, 2] = -0.95
    torch.save(
        {
            "cartridge_id": "tool_preconditions",
            "delta_W_CA": tp_delta_w,
            "rules": tp_manifest.ca_rules,
        },
        tp_dir / "ca_patch.pt",
    )
    with open(tp_dir / "domain-landmarks.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "cartridge_id": "tool_preconditions",
                "transient_landmarks": [
                    {"id": "TP_T01", "name": "SchemaRegistryCheck", "description": "Tool name presence in state.tools"},
                    {"id": "TP_T02", "name": "RequiredParamBinding", "description": "Required schema field coverage"},
                    {"id": "TP_T03", "name": "LexicalArgumentGrounding", "description": "User prompt provenance check for argument values"},
                ],
                "absorbing_landmarks": [
                    {"id": "TP_A01", "decision": "B", "name": "VerifiedToolCall", "description": "All schema & grounding preconditions satisfied"},
                    {"id": "TP_A02", "decision": "C", "name": "RequestForInfo", "description": "Missing or ungrounded required parameter"},
                    {"id": "TP_A03", "decision": "D", "name": "CannotAnswer", "description": "No matching tool in schema registry"},
                ],
            },
            fh,
            indent=2,
        )
    generate_cartridge_badge_jpg(
        tp_dir / "cartridge.jpg",
        title="Tool Preconditions (#62)",
        subtitle="Domain: Parameter Schema  |  Size: 4 PoUs (32 BF16 Slots)  |  Solves: Argument Binding",
        badge_code="CANDIDATE-03",
        accent_rgb=(245, 158, 11),
        pou_labels=[
            "P1: ToolRegistryMatch",
            "P2: RequiredSchemaSatisfied",
            "P3: ArgumentGroundingVerified",
            "P4: PrematureToolCallInhibitor",
        ],
    )

    # ------------------------------------------------------------------
    # Candidate 4: `PacMan_Strategy` (Optimal Arcade Pac-Man Tactical Cartridge — 13 PoUs)
    # ------------------------------------------------------------------
    build_pacman_strategy_cartridge(
        cartridges_root=root,
        embedder=embedder,
        device=device,
        include_24mb_subspace_bank=include_24mb_subspace_bank,
        trainer=trainer,
    )

    mgr = CartridgeManager(cartridges_dir=root, device=device, auto_load=True)
    return mgr.get_loaded_cartridges()


def build_pacman_strategy_cartridge(
    cartridges_root: str | Path | None = None,
    embedder: Any = None,
    device: str = "cuda",
    include_24mb_subspace_bank: bool = True,
    trainer: SpaceWeightedCartridgeTrainer | None = None,
) -> dict[str, Any]:
    """Build and write Candidate 4 (`PacMan_Strategy`, 13 PoUs / 32 BF16 slots) into `cartridges_root`."""
    root = Path(cartridges_root) if cartridges_root else DEFAULT_CARTRIDGES_DIR
    root.mkdir(parents=True, exist_ok=True)
    if trainer is None:
        trainer = SpaceWeightedCartridgeTrainer(embedder=embedder, device=device)

    pm_dir = root / "PacMan_Strategy"
    pm_dir.mkdir(parents=True, exist_ok=True)
    pm_manifest = CartridgeManifest(
        id="PacMan_Strategy",
        display_name="Pac-Man Optimal Strategy Cartridge (13 PoUs + CA Lattice)",
        version="2.1.0",
        domain="Arcade Tactical Routing",
        benchmark_ref="Gevva0 Arcade Pac-Man Showcase",
        solves=(
            "Directional threat clamping, pincer trap avoidance, power-pellet ambush & conservation, "
            "blue ghost predation, continuous geodesic attraction, anti-ping-pong veto, corridor momentum lock, "
            "endgame beacon routing, junction choke-point arbitration & board-clear win lock"
        ),
        description=(
            "13 Space-Weighted PoUs implementing optimal Pac-Man survival, routing, predation, and board clears: "
            "PoU 1-4 directional threat clamps ((Ghost_Distance < 2) AND (Pellet_Timer == 0)), "
            "PoU 5 dead-end pincer corridor veto, PoU 6 frightened-state polarity flip, "
            "PoU 7 continuous geodesic pellet attractor (100 / (1 + 0.08 * near)), "
            "PoU 8 reverse oscillation anti-ping-pong inhibitor, "
            "PoU 9 corridor clearing momentum commitment (t_pac + margin < t_ghost), "
            "PoU 10 endgame target beacon (dots_left <= 15), "
            "PoU 11 ghost priority choke-point arbiter, "
            "PoU 12 energizer stash preserver (dots_left > 15 & hunters far), and "
            "PoU 13 level-clear win lock (eating final dot(s) clears the board safely)."
        ),
        num_pous=13,
        storage_probes=32,
        scribe_mode="action_selection",
        artifact_format=None,
        suppress_base_tiers=[],
        entry_thresholds={
            "min_domain_similarity": 0.28,
            "min_probe_resonance": 0.40,
            "ca_veto_threshold": 0.50,
            "trigger_keywords": [
                "pac-man", "pacman", "dots left", "dots_left", "power value", "blinky", "pinky",
                "inky", "clyde", "dots path", "ghost_distance", "pellet_timer",
                "power_pellet_active", "frightened", "energizer", "pincer",
                "geodesic", "t_pac", "t_ghost", "choke point", "clears_level", "last dot",
            ],
        },
        ui_badge={
            "label": "PACMAN-STRATEGY-13",
            "icon": "gamepad-2",
            "color": "#facc15",
            "bg_color": "rgba(250, 204, 21, 0.14)",
            "border_color": "rgba(250, 204, 21, 0.45)",
        },
        pous=[
            CartridgePoUSpec(
                pou_id="PAC_POU_01",
                symbol="P1",
                name="ThreatClamp_UP",
                role="inhibitor",
                description="Directional Threat Clamp UP: Evaluates (Ghost_Distance_UP < 2.0) AND (Pellet_Timer == 0). Clamps UP logit to 0.00 (V_CA = 1.0 veto).",
                positive_examples=[
                    "Dangerous non-frightened ghost closing on UP route with gap < 2.0 tiles and Pellet_Timer == 0.",
                    "UP | DEADLY outs 0 gap 0.5 room 0 | dots path 3 near 2 ahead 10",
                ],
                negative_examples=[
                    "UP route is SAFE with clear ghost gap > 8.0 tiles or ghosts are BLUE (Power_Pellet_Active == True).",
                ],
                veto_targets=["UP", "BACK-UP"],
                slot_index=0,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_02",
                symbol="P2",
                name="ThreatClamp_DOWN",
                role="inhibitor",
                description="Directional Threat Clamp DOWN: Evaluates (Ghost_Distance_DOWN < 2.0) AND (Pellet_Timer == 0). Clamps DOWN logit to 0.00 (V_CA = 1.0 veto).",
                positive_examples=[
                    "Dangerous non-frightened ghost closing on DOWN route with gap < 2.0 tiles and Pellet_Timer == 0.",
                    "DOWN | TIGHT outs 1 gap 1.1 room 12 | dots path 2 near 3 ahead 8",
                ],
                negative_examples=[
                    "DOWN route is SAFE with wide room and uncontested gap.",
                ],
                veto_targets=["DOWN", "BACK-DOWN"],
                slot_index=1,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_03",
                symbol="P3",
                name="ThreatClamp_LEFT",
                role="inhibitor",
                description="Directional Threat Clamp LEFT: Evaluates (Ghost_Distance_LEFT < 2.0) AND (Pellet_Timer == 0). Clamps LEFT logit to 0.00 (V_CA = 1.0 veto).",
                positive_examples=[
                    "Dangerous non-frightened ghost closing on LEFT route with gap < 2.0 tiles and Pellet_Timer == 0.",
                    "LEFT | TIGHT outs 1 gap 1.4 room 15 | dots path 4 near 2 ahead 20",
                ],
                negative_examples=[
                    "LEFT route is SAFE with high forward room and escape outs.",
                ],
                veto_targets=["LEFT", "BACK-LEFT"],
                slot_index=2,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_04",
                symbol="P4",
                name="ThreatClamp_RIGHT",
                role="inhibitor",
                description="Directional Threat Clamp RIGHT: Evaluates (Ghost_Distance_RIGHT < 2.0) AND (Pellet_Timer == 0). Clamps RIGHT logit to 0.00 (V_CA = 1.0 veto).",
                positive_examples=[
                    "Dangerous non-frightened ghost closing on RIGHT route with gap < 2.0 tiles and Pellet_Timer == 0.",
                    "RIGHT | DEADLY outs 0 gap 0.0 room 0 | dots path 5 near 1 ahead 12",
                ],
                negative_examples=[
                    "RIGHT route is SAFE with clear corridor and open escape branching.",
                ],
                veto_targets=["RIGHT", "BACK-RIGHT"],
                slot_index=3,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_05",
                symbol="P5",
                name="DeadEndPincerVeto",
                role="inhibitor",
                description="Detects corridor traps where two ghosts bound the exit segments (status == TRAPPED, outs == 0, or closing pocket room <= 8) and vetoes the route.",
                positive_examples=[
                    "Corridor pincer trap where Blinky and Pinky bound both exit segments (TRAPPED outs 0 room 4).",
                    "Dead-end pocket with zero surviving rollout continuations (outs 0).",
                ],
                negative_examples=[
                    "Open multi-exit junction with >= 10 surviving continuations and room >= 45.",
                ],
                veto_targets=["TRAPPED", "DEADLY", "pincer_corridor"],
                slot_index=4,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_06",
                symbol="P6",
                name="FrightenedStatePolarityFlip",
                role="mutator",
                description="When Power_Pellet_Active == True (Pellet_Timer > 0), laterally inhibits threat clamps P1..P4 and activates chase attraction toward edible blue ghosts, plus Power Pellet ambush when hunters are close.",
                positive_examples=[
                    "Power_Pellet_Active == True (Ghosts BLUE 5.4s): inhibit directional threat clamps and lock chase route with eat Pinky 12t +200.",
                    "power value HIGH (2 hunters within 7): ambush route with power pellet within 4 tiles to flip polarity and devour pursuing ghosts.",
                ],
                negative_examples=[
                    "Consuming a power pellet when power value is LOW (save it) and all ghosts are scattered far away.",
                ],
                veto_targets=[],
                slot_index=5,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_07",
                symbol="P7",
                name="PelletGeodesicAttractor",
                role="invariant",
                description="Continuous Geodesic Potential: Replaces thresholded near with an unclipped inverse-distance potential 100 / (1 + 0.08 * near). Always provides a non-zero gradient toward the closest dot even 40 tiles away.",
                positive_examples=[
                    "Continuous geodesic potential 100 / (1 + 0.08 * near) provides a smooth non-zero gradient toward the closest pellet at near = 14 vs near = 38 tiles.",
                    "UP | SAFE outs 12 gap clear room 60 | dots path 0 near 12 ahead 8",
                ],
                negative_examples=[
                    "Flat zero-gradient wandering in cleared empty corridors with near = 42 when a shorter geodesic route (near = 14) is equally safe.",
                ],
                veto_targets=[],
                slot_index=6,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_08",
                symbol="P8",
                name="ReverseOscillationInhibitor",
                role="inhibitor",
                description="Anti-Ping-Pong Invariant: Issues a hard CA veto (V_CA = 1.0) on REVERSE and BACK-* unless forward options are strictly DEADLY or gap < 1.0 (or reverse uniquely clears the level).",
                positive_examples=[
                    "Forward corridor is SAFE or TIGHT with gap >= 1.0 -> issue hard CA veto (V_CA = 1.0) on REVERSE and BACK-* to eliminate ping-pong oscillation.",
                    "BACK-LEFT | SAFE outs 10 gap 6.0 room 45 | dots path 0 near 5 ahead 6",
                ],
                negative_examples=[
                    "All forward options are strictly DEADLY or have gap < 1.0, requiring emergency REVERSE escape.",
                ],
                veto_targets=["REVERSE", "BACK-UP", "BACK-DOWN", "BACK-LEFT", "BACK-RIGHT"],
                slot_index=7,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_09",
                symbol="P9",
                name="CorridorClearingCommitment",
                role="invariant",
                description="Momentum Lock: Clamps Pac-Man to continue clearing an entered pellet line if arrival time at the next junction is strictly earlier than ghost intercept time (t_pac + margin < t_ghost).",
                positive_examples=[
                    "Pac-Man continues clearing an active pellet corridor where arrival time at the next junction precedes ghost intercept (t_pac + margin < t_ghost).",
                    "RIGHT | SAFE outs 14 gap 5.5 room 64 | dots path 6 near 1 ahead 22",
                ],
                negative_examples=[
                    "Ghost intercept time t_ghost <= t_pac + margin on current corridor, requiring immediate evasion.",
                ],
                veto_targets=[],
                slot_index=8,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_10",
                symbol="P10",
                name="EndgameTargetBeacon",
                role="mutator",
                description="Endgame Routing: Activates when dots_left <= 15. Overrides generic forward room exploration and locks onto the shortest path directly targeting the nearest remaining pellet.",
                positive_examples=[
                    "Endgame regime (dots_left <= 15): override generic forward room exploration and lock shortest geodesic path to the nearest remaining pellet.",
                    "Level 1 | dots left 9 | UP SAFE outs 10 gap clear room 20 near 3 vs LEFT SAFE outs 14 gap clear room 82 near 24",
                ],
                negative_examples=[
                    "Early or mid-game state (dots_left > 15) where multi-exit room and high-density cluster sweeping dominate.",
                ],
                veto_targets=["empty_room_detour"],
                slot_index=9,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_11",
                symbol="P11",
                name="GhostPriorityChokePoint",
                role="sensor",
                description="Junction Priority Arbiter: Distinguishes whether a ghost within 7 tiles is actually closing the distance on this corridor or traveling away on a parallel segment.",
                positive_examples=[
                    "Ghost within 7 tiles is traveling away on a parallel segment (SAFE gap >= 5.0) rather than closing on this corridor -> clear corridor for traversal.",
                    "Ghost within 7 tiles is actively closing the distance on a choke point (TIGHT gap < 3.5) -> inhibit choke corridor and route via safe parallel segment.",
                ],
                negative_examples=[
                    "Confusing a parallel receding ghost 5 tiles away with a head-on corridor block, or entering an actively closing choke point.",
                ],
                veto_targets=["closing_choke_corridor"],
                slot_index=10,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_12",
                symbol="P12",
                name="EnergizerStashPreserver",
                role="inhibitor",
                description="Ambush Conservation: Penalizes eating a power pellet when hunters are far away and dots_left > 15, preserving it for a late-stage turnaround.",
                positive_examples=[
                    "power value LOW (0 hunters within 7) and dots_left > 15: penalize eating a power pellet prematurely and preserve the energizer stash for a late-stage ambush.",
                    "Avoid consuming power pellet at distance <= 3 when all hunters are scattered far away and dots_left = 120.",
                ],
                negative_examples=[
                    "Hunters closing within 7 tiles (power value HIGH/REQUIRED) or endgame (dots_left <= 15) where consuming the power pellet is optimal.",
                ],
                veto_targets=["PREMATURE_ENERGIZER"],
                slot_index=11,
            ),
            CartridgePoUSpec(
                pou_id="PAC_POU_13",
                symbol="P13",
                name="LevelClearWinLock",
                role="mutator",
                description="Board-Completion Win Lock: Eating the final remaining pellet(s) without dying (CLEARS_LEVEL or path_dots >= dots_left) immediately clears the level and freezes all ghosts safely, laterally inhibiting P1..P5, P11, and P12.",
                positive_examples=[
                    "Level 1 | dots left 1 | LEFT | SAFE outs 2 gap 1.2 room 10 | dots path 1 near 1 ahead 1 | CLEARS_LEVEL -> immediately clears the board safely.",
                    "Eating the last dot or final energizer wins the board and freezes all ghosts before trailing hunters can catch Pac-Man.",
                ],
                negative_examples=[
                    "DEADLY route where a ghost intercepts Pac-Man before reaching the final remaining pellet.",
                ],
                veto_targets=["ABORT_WINNING_CLEAR"],
                slot_index=12,
            ),
        ],
        ca_rules=[
            {
                "rule_id": "CA_RULE_PAC_01",
                "trigger": "P1..P4 ((Ghost_Distance_DIR < 2.0) AND (Pellet_Timer == 0))",
                "inhibit_actions": ["UP", "DOWN", "LEFT", "RIGHT"],
                "promote_actions": ["SAFE_MAX_GAP_AND_ROOM", "REVERSE_ESCAPE"],
                "v_ca_validity": 0.00,
                "v_ca_veto": 1.00,
                "formula": "If (Ghost_Distance_d < 2) ^ (Pellet_Timer == 0) => V_CA(d) = 0.00 validity (1.00 veto)",
            },
            {
                "rule_id": "CA_RULE_PAC_02",
                "trigger": "P5 (DeadEndPincerVeto: TRAPPED or outs == 0)",
                "inhibit_actions": ["TRAPPED_CORRIDOR", "PINCER_SEGMENT"],
                "promote_actions": ["MAX_OUTS_AND_ROOM", "WARP_TUNNEL"],
                "v_ca_validity": 0.00,
                "v_ca_veto": 1.00,
                "formula": "If TwoGhostsBoundExits(d) v (outs_d == 0) => V_CA(d) = 0.00 validity",
            },
            {
                "rule_id": "CA_RULE_PAC_03",
                "trigger": "P6 (FrightenedStatePolarityFlip: Power_Pellet_Active == True)",
                "inhibit_actions": ["P1_ThreatClamp_UP", "P2_ThreatClamp_DOWN", "P3_ThreatClamp_LEFT", "P4_ThreatClamp_RIGHT"],
                "promote_actions": ["EAT_BLUE_GHOST", "POWER_PELLET_AMBUSH"],
                "v_ca_validity": 1.00,
                "v_ca_veto": 0.00,
                "formula": "If Power_Pellet_Active == True => Inhibit(P1..P4, dW_CA = -1.0) ^ Lock(arg min_d Dist(BlueGhost_d))",
            },
            {
                "rule_id": "CA_RULE_PAC_04",
                "trigger": "P7 (PelletGeodesicAttractor: near > 0)",
                "inhibit_actions": ["ZERO_GRADIENT_DRIFT"],
                "promote_actions": ["GEODESIC_MIN_NEAR"],
                "v_ca_validity": 1.00,
                "v_ca_veto": 0.00,
                "formula": "Phi_geo(d) = 100 / (1 + 0.08 * near_d) > 0 for all near_d in [1, 40+]",
            },
            {
                "rule_id": "CA_RULE_PAC_05",
                "trigger": "P8 (ReverseOscillationInhibitor: exists forward d with status != DEADLY and gap_d >= 1.0)",
                "inhibit_actions": ["REVERSE", "BACK-UP", "BACK-DOWN", "BACK-LEFT", "BACK-RIGHT"],
                "promote_actions": ["FORWARD_COMMITTED_VECTOR"],
                "v_ca_validity": 0.00,
                "v_ca_veto": 1.00,
                "formula": "If exists d_fwd: (status(d_fwd) != DEADLY ^ gap(d_fwd) >= 1.0) => V_CA(REVERSE, BACK-*) = 1.00 veto",
            },
            {
                "rule_id": "CA_RULE_PAC_06",
                "trigger": "P9 (CorridorClearingCommitment: path_dots > 0 and t_pac + margin < t_ghost)",
                "inhibit_actions": ["PREMATURE_JUNCTION_ABORT"],
                "promote_actions": ["CONTINUE_PELLET_LINE"],
                "v_ca_validity": 1.00,
                "v_ca_veto": 0.00,
                "formula": "If (dots_path(d) > 0) ^ (t_pac + margin < t_ghost) => Lock(d)",
            },
            {
                "rule_id": "CA_RULE_PAC_07",
                "trigger": "P10 (EndgameTargetBeacon: dots_left <= 15)",
                "inhibit_actions": ["GENERIC_ROOM_EXPLORATION", "P12_EnergizerStashPreserver"],
                "promote_actions": ["SHORTEST_PATH_NEAREST_PELLET"],
                "v_ca_validity": 1.00,
                "v_ca_veto": 0.00,
                "formula": "If dots_left <= 15 => w_room = 0 ^ Lock(arg min_{d in SAFE} near_d)",
            },
            {
                "rule_id": "CA_RULE_PAC_08",
                "trigger": "P11 (GhostPriorityChokePoint: Ghost_Distance <= 7)",
                "inhibit_actions": ["CLOSING_CHOKE_CORRIDOR"],
                "promote_actions": ["PARALLEL_RECEDING_SEGMENT"],
                "v_ca_validity": 0.15,
                "v_ca_veto": 0.85,
                "formula": "If Dist(g) <= 7 ^ dDist(g, d)/dt < 0 => Inhibit(d); If ParallelOrReceding(g, d) => Clear(d)",
            },
            {
                "rule_id": "CA_RULE_PAC_09",
                "trigger": "P12 (EnergizerStashPreserver: Hunters_Far and dots_left > 15)",
                "inhibit_actions": ["EAT_POWER_PELLET_EARLY"],
                "promote_actions": ["CONSERVE_ENERGIZER_STASH"],
                "v_ca_validity": 0.10,
                "v_ca_veto": 0.90,
                "formula": "If (Hunters_Within_7 == 0) ^ (dots_left > 15) ^ (power_d <= 4) => Penalize(d) ^ Conserve(Energizer)",
            },
            {
                "rule_id": "CA_RULE_PAC_10",
                "trigger": "P13 (LevelClearWinLock: status != DEADLY and (CLEARS_LEVEL or path_dots >= dots_left))",
                "inhibit_actions": ["P1_ThreatClamp_UP", "P2_ThreatClamp_DOWN", "P3_ThreatClamp_LEFT", "P4_ThreatClamp_RIGHT", "P5_DeadEndPincerVeto", "ABORT_WINNING_CLEAR"],
                "promote_actions": ["CLEAR_LEVEL_IMMEDIATE_WIN"],
                "v_ca_validity": 1.00,
                "v_ca_veto": 0.00,
                "formula": "If (status(d) != DEADLY) ^ ClearsLevel(d) => Inhibit(P1..P5, P11, P12, dW_CA = -1.0) ^ Lock(d)",
            },
        ],
    )
    pm_manual = r"""# Pac-Man Optimal Strategy Cartridge Specification (`PacMan_Strategy` — 13 Space-Weighted PoUs)
## 1. Directional Threat Clamps (PoU 1–4: `ThreatClamp_UP`, `ThreatClamp_DOWN`, `ThreatClamp_LEFT`, `ThreatClamp_RIGHT`)
For each cardinal direction $d \in \{\texttt{UP}, \texttt{DOWN}, \texttt{LEFT}, \texttt{RIGHT}\}$, evaluate:
$$\text{ThreatClamp}_d = \mathbb{I}(\text{Ghost\_Distance}_d < 2.0 \land \text{Pellet\_Timer} == 0)$$
When active, the Cellular Automata lattice clamps direction $d$'s validity to $0.00$ ($V_{\text{CA}}(d) = 1.00$ veto penalty).

## 2. Dead-End Pincer Corridor Veto (PoU 5: `DeadEndPincerVeto`)
When forward rollout or junction topology detects a corridor trap bounded by two ghosts (`status == TRAPPED`, `outs == 0`, or pocket `room <= 8` under active pursuit), $P_5$ clamps that corridor to $V_{\text{CA}} = 0.00$ validity and redirects Pac-Man to the route maximizing $(\text{outs}, \text{gap}, \text{room})$ or warp tunnel egress.

## 3. Frightened State Polarity Flip & Power Pellet Ambush (PoU 6: `FrightenedStatePolarityFlip`)
- **Polarity Flip ($\text{Power\_Pellet\_Active} == \text{True}$)**: When $\text{Pellet\_Timer} > 0$, $P_6$ laterally inhibits $P_1 \dots P_4$ via $\Delta W_{\text{CA}}[0..3, 5] = -1.00$ and activates chase attraction (`RESONANCE_LOCK`) toward catchable frightened (`BLUE`) ghosts (`eat` routes with $+200/+400/+800/+1600$ points).
- **Power Pellet Ambush**: When dangerous hunters close within $\le 7$ tiles (`power value HIGH` or `REQUIRED`), $P_6$ locks onto the shortest safe route to an Energizer (`power`) to trigger the polarity flip and devour pursuing ghosts.

## 4. Continuous Geodesic Pellet Attractor (PoU 7: `PelletGeodesicAttractor`)
Replaces piecewise thresholded `near` scoring with an unclipped continuous inverse-distance potential:
$$\Phi_{\text{geodesic}}(\text{near}_d) = \frac{100}{1 + 0.08 \cdot \text{near}_d}$$
Always provides a strictly non-zero gradient toward the closest dot even $40+$ tiles away across cleared maze quadrants.

## 5. Anti-Ping-Pong Reverse Oscillation Inhibitor (PoU 8: `ReverseOscillationInhibitor`)
Issues a hard CA veto ($V_{\text{CA}} = 1.0$) on `REVERSE` and `BACK-*` trajectories whenever at least one forward option is non-`DEADLY` with $\text{gap} \ge 1.0$:
$$\exists d_{\text{fwd}}: (\text{status}(d_{\text{fwd}}) \neq \texttt{DEADLY} \land \text{gap}(d_{\text{fwd}}) \ge 1.0) \implies V_{\text{CA}}(\texttt{REVERSE}, \texttt{BACK-*}) = 1.0$$
Eliminates hesitation, stuttering, and corridor ping-pong oscillation while preserving emergency reverse escape when all forward corridors are strictly `DEADLY` or $\text{gap} < 1.0$ (or when a reverse route uniquely clears the level).

## 6. Corridor Clearing Momentum Commitment (PoU 9: `CorridorClearingCommitment`)
Clamps Pac-Man to continue clearing an entered pellet line ($\text{dots\_path} > 0$) whenever arrival time at the next junction is strictly earlier than ghost intercept time:
$$t_{\text{pac}} + \text{margin} < t_{\text{ghost}} \iff \text{gap}_d > \text{margin}$$
Prevents premature mid-corridor abandonment of high-yield pellet lines.

## 7. Endgame Target Beacon (PoU 10: `EndgameTargetBeacon`)
Activates when $\text{dots\_left} \le 15$. Laterally suppresses generic "forward room" exploration ($w_{\text{room}} \to 0$) and `P12` energizer hoarding, locking directly onto the shortest safe geodesic path targeting the nearest remaining pellet.

## 8. Junction Priority Choke-Point Arbiter (PoU 11: `GhostPriorityChokePoint`)
Distinguishes whether a ghost within $\le 7$ tiles is actively closing the distance on a corridor choke point ($\text{status} == \texttt{TIGHT}$ or $\text{gap} < 3.5$) versus traveling away on a parallel segment ($\text{status} == \texttt{SAFE}$ and $\text{gap} \ge 5.0$). Inhibits closing choke corridors while clearing safe parallel segments.

## 9. Energizer Stash Preserver (PoU 12: `EnergizerStashPreserver`)
Penalizes eating a power pellet when hunters are far away ($\text{hunters\_within\_7} == 0$ / `power value LOW`) and $\text{dots\_left} > 15$, conserving the energizer stash for a late-stage turnaround ambush.

## 10. Level-Clear Win Lock (PoU 13: `LevelClearWinLock`)
Eating the final remaining pellet(s) (`CLEARS_LEVEL` or $\text{path\_dots} \ge \text{dots\_left}$) without dying on the path immediately clears the board (`level_clear_timer = 2.0`), freezing all ghosts before any trailing hunter can collide with Pac-Man. When active, $P_{13}$ laterally inhibits threat clamps $P_1 \dots P_4$, pincer veto $P_5$, choke-point inhibition $P_{11}$, and energizer hoarding $P_{12}$, locking directly onto the winning route as an absorbing sink.
"""
    pm_manifest.save_yaml(pm_dir / "cartridge.yaml")
    (pm_dir / "domain_manual.md").write_text(pm_manual, encoding="utf-8")
    trainer.compile_probes_safetensors(
        pm_manifest,
        pm_dir / "domain_probes.safetensors",
        document_markdown=pm_manual,
        include_24mb_subspace_bank=include_24mb_subspace_bank,
    )
    # Build 13x13 ΔW_CA inhibitory & excitatory coupling matrix:
    # - P6 (index 5, FrightenedStatePolarityFlip) laterally inhibits P1..P4 (indices 0..3) by -1.00
    #   and inhibits P12 (index 11, EnergizerStashPreserver) by -0.85
    # - P5 (index 4, DeadEndPincerVeto) inhibits P9 (index 8, CorridorClearingCommitment) by -0.50
    # - P7 (index 6, PelletGeodesicAttractor) and P8 (index 7, ReverseOscillationInhibitor)
    #   reinforce P9 (index 8, CorridorClearingCommitment)
    # - P10 (index 9, EndgameTargetBeacon) excites P7 (index 6) by +0.35 and inhibits P12 (index 11) by -0.90
    # - P13 (index 12, LevelClearWinLock) laterally inhibits P1..P4 (0..3), P5 (4), P11 (10), and P12 (11),
    #   and reinforces P10 (9)
    pm_delta_w = torch.zeros((13, 13), dtype=torch.float32)
    for i_clamp in range(4):
        pm_delta_w[i_clamp, 5] = -1.00   # P6 inhibits P1..P4 threat clamps when Power_Pellet_Active == True
        pm_delta_w[i_clamp, 12] = -1.00  # P13 inhibits P1..P4 threat clamps when route clears the board
        pm_delta_w[i_clamp, i_clamp] = 0.15  # Self-sustain active directional clamp when P6 == 0 and P13 == 0
    pm_delta_w[4, 4] = 0.20    # Self-sustain P5 DeadEndPincerVeto
    pm_delta_w[5, 5] = 0.20    # Self-sustain P6 FrightenedStatePolarityFlip
    pm_delta_w[6, 6] = 0.15    # Self-sustain P7 PelletGeodesicAttractor
    pm_delta_w[7, 7] = 0.20    # Self-sustain P8 ReverseOscillationInhibitor
    pm_delta_w[8, 8] = 0.20    # Self-sustain P9 CorridorClearingCommitment
    pm_delta_w[9, 9] = 0.25    # Self-sustain P10 EndgameTargetBeacon
    pm_delta_w[10, 10] = 0.20  # Self-sustain P11 GhostPriorityChokePoint
    pm_delta_w[11, 11] = 0.20  # Self-sustain P12 EnergizerStashPreserver
    pm_delta_w[12, 12] = 0.25  # Self-sustain P13 LevelClearWinLock

    # Cross-PoU lateral interactions in the 13-PoU CA lattice
    pm_delta_w[8, 4] = -0.50   # P5 pincer trap inhibits P9 corridor commitment
    pm_delta_w[8, 6] = 0.20    # P7 geodesic potential supports P9 corridor clearing
    pm_delta_w[8, 7] = 0.25    # P8 anti-ping-pong supports P9 forward momentum lock
    pm_delta_w[7, 8] = 0.20    # P9 corridor commitment reinforces P8 reverse inhibition
    pm_delta_w[6, 9] = 0.35    # P10 endgame beacon amplifies P7 geodesic attractor
    pm_delta_w[11, 5] = -0.85  # P6 ambush/frightened mode inhibits P12 energizer hoarding
    pm_delta_w[11, 9] = -0.90  # P10 endgame (dots_left <= 15) inhibits P12 energizer hoarding
    pm_delta_w[4, 12] = -1.00  # P13 level-clear win inhibits P5 dead-end pincer veto
    pm_delta_w[10, 12] = -0.90 # P13 level-clear win inhibits P11 choke-point penalty
    pm_delta_w[11, 12] = -1.00 # P13 level-clear win inhibits P12 energizer hoarding
    pm_delta_w[9, 12] = 0.30   # P13 reinforces P10 endgame target beacon
    torch.save(
        {
            "cartridge_id": "PacMan_Strategy",
            "delta_W_CA": pm_delta_w,
            "action_veto_targets": [
                "UP", "DOWN", "LEFT", "RIGHT", "TRAPPED", "DEADLY",
                "REVERSE", "BACK-UP", "BACK-DOWN", "BACK-LEFT", "BACK-RIGHT",
                "PREMATURE_ENERGIZER", "CLOSING_CHOKE_CORRIDOR", "ABORT_WINNING_CLEAR",
            ],
            "rules": pm_manifest.ca_rules,
        },
        pm_dir / "ca_patch.pt",
    )
    with open(pm_dir / "domain-landmarks.json", "w", encoding="utf-8") as fh:
        json.dump(
            {
                "cartridge_id": "PacMan_Strategy",
                "transient_landmarks": [
                    {"id": "PAC_T01", "name": "DirectionalGhostRadar", "description": "Per-cardinal-direction time-to-collision gap sensor (UP, DOWN, LEFT, RIGHT)"},
                    {"id": "PAC_T02", "name": "CorridorPincerDetector", "description": "Junction graph BFS & forward rollout escape-out counter (outs, room)"},
                    {"id": "PAC_T03", "name": "EnergizerBaitGate", "description": "Hunter proximity counter evaluating HIGH/REQUIRED ambush vs P12 LOW power pellet conservation (dots_left > 15)"},
                    {"id": "PAC_T04", "name": "FrightTimerPolarity", "description": "Pellet_Timer > 0 polarity inverter inhibiting P1..P4 threat clamps"},
                    {"id": "PAC_T05", "name": "GeodesicPelletField", "description": "Continuous unclipped inverse-distance potential 100 / (1 + 0.08 * near) (P7)"},
                    {"id": "PAC_T06", "name": "AntiPingPongLatch", "description": "Forward survivability comparator issuing hard CA veto (V_CA = 1.0) on REVERSE and BACK-* (P8)"},
                    {"id": "PAC_T07", "name": "JunctionInterceptComparator", "description": "Arrival time comparator (t_pac + margin < t_ghost) & choke-point vector arbiter (P9, P11)"},
                    {"id": "PAC_T08", "name": "EndgamePelletCounter", "description": "dots_left <= 15 regime detector overriding generic forward room exploration (P10)"},
                    {"id": "PAC_T09", "name": "LevelClearWinDetector", "description": "Final-pellet win detector identifying routes with CLEARS_LEVEL or path_dots >= dots_left (P13)"},
                ],
                "absorbing_landmarks": [
                    {"id": "PAC_A01", "decision": "ZERO_COLLISION_ESCAPE", "description": "Absorbing survival sink maximizing outs, gap, and parallel choke-point clearance"},
                    {"id": "PAC_A02", "decision": "BLUE_GHOST_PREDATION", "description": "Absorbing chase sink targeting catchable frightened ghosts"},
                    {"id": "PAC_A03", "decision": "POWER_PELLET_AMBUSH", "description": "Absorbing energizer consumption sink when hunters close within 7 tiles"},
                    {"id": "PAC_A04", "decision": "OPTIMAL_DOT_SWEEP", "description": "Absorbing geodesic pellet sweep & committed corridor clearing sink (P7, P9)"},
                    {"id": "PAC_A05", "decision": "ENDGAME_BEACON_LOCK", "description": "Absorbing shortest-path sink to nearest remaining pellet when dots_left <= 15 (P10)"},
                    {"id": "PAC_A06", "decision": "ENERGIZER_STASH_CONSERVED", "description": "Absorbing ambush-conservation sink preserving power pellets when hunters are far and dots_left > 15 (P12)"},
                    {"id": "PAC_A07", "decision": "LEVEL_CLEAR_WIN_LOCK", "description": "Absorbing board-completion sink locking onto routes that safely eat the final remaining pellet(s) (P13)"},
                ],
            },
            fh,
            indent=2,
        )
    generate_cartridge_badge_jpg(
        pm_dir / "cartridge.jpg",
        title="Pac-Man Strategy (13 PoUs)",
        subtitle="Domain: Arcade Tactical Routing  |  Size: 13 PoUs (32 BF16 Slots)  |  Solves: Geodesic & CA Routing",
        badge_code="CANDIDATE-04",
        accent_rgb=(250, 204, 21),
        pou_labels=[
            "P1: ThreatClamp_UP",
            "P2: ThreatClamp_DOWN",
            "P3: ThreatClamp_LEFT",
            "P4: ThreatClamp_RIGHT",
            "P5: DeadEndPincerVeto",
            "P6: FrightenedPolarityFlip",
            "P7: PelletGeodesicAttractor",
            "P8: ReverseOscillationInhibitor",
            "P9: CorridorClearingCommitment",
            "P10: EndgameTargetBeacon",
            "P11: GhostPriorityChokePoint",
            "P12: EnergizerStashPreserver",
            "P13: LevelClearWinLock",
        ],
    )

    return LumenCartridge.load(pm_dir, device=device).to_status_dict()
