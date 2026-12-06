"""Scribe Mode Constraint Utilities (`ChatTemplateAdapter`, `PrunedDimmerBoardBuilder`, `build_verdict_prefix`).

Implements Phase 3 (Upgrades 1–3) of `Upgrade-ScribeMode-PRD.md`:
1. Native Chat-Template Registry (`gemma4`, `chatml`, `llama3`) fixing the `<|im_start|>` vs.
   Gemma 4 `<|turn>` mismatch across `E2B`, `4B–8B`, and `Gemma 4 26B-A4B`.
2. System-Role Pruned Dimmer Board moving all white-box state into the `system` turn,
   fencing untrusted user text in `<user_scenario>...</user_scenario>`, and pruning noisy
   unrelated `INACTIVE` / `STANDBY` switches.
3. Forced Deterministic Verdict Prefix prefilling locked verdicts or winning non-vetoed actions
   directly inside the assistant turn (`0 ms` overhead, zero weight contamination).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


class ChatTemplateAdapter:
    """Native chat-template formatter for local Scribe LLMs (`gemma4`, `chatml`, `llama3`)."""

    SUPPORTED_TEMPLATES = ("gemma4", "chatml", "llama3")

    def __init__(self, template: str = "gemma4") -> None:
        norm = (template or "gemma4").strip().lower()
        if norm not in self.SUPPORTED_TEMPLATES:
            norm = "gemma4"
        self.template = norm

    @classmethod
    def detect_from_model_path(cls, model_path: str | Path | None) -> str:
        """Infer the native chat template from a GGUF/model path (defaults to `gemma4`)."""
        if not model_path:
            return "gemma4"
        name = Path(model_path).name.lower()
        if "gemma" in name:
            return "gemma4"
        if "llama-3" in name or "llama3" in name:
            return "llama3"
        if any(k in name for k in ("qwen", "mistral", "yi-", "deepseek")):
            return "chatml"
        return "gemma4"

    @property
    def user_turn_marker(self) -> str:
        if self.template == "gemma4":
            return "<|turn>user\n"
        if self.template == "llama3":
            return "<|start_header_id|>user<|end_header_id|>\n\n"
        return "<|im_start|>user\n"

    @property
    def stop_tokens(self) -> list[str]:
        if self.template == "gemma4":
            return ["<turn|>", "<|turn>", "<|im_end|>", "<|im_start|>"]
        if self.template == "llama3":
            return ["<|eot_id|>", "<|end_of_text|>", "<|start_header_id|>"]
        return ["<|im_end|>", "<|im_start|>", "<turn|>"]

    def format_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        disable_thinking: bool = True,
        verdict_prefix: str = "",
    ) -> str:
        """Render a complete prompt using the Scribe model's native chat template."""
        sys_txt = (system_prompt or "").strip()
        usr_txt = (user_prompt or "").strip()
        prefix = verdict_prefix or ""

        if self.template == "gemma4":
            thought_close = "<|channel>thought\n<channel|>" if disable_thinking else ""
            return (
                f"<|turn>system\n{sys_txt}<turn|>\n"
                f"<|turn>user\n{usr_txt}<turn|>\n"
                f"<|turn>model\n{thought_close}{prefix}"
            )

        if self.template == "llama3":
            return (
                f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys_txt}<|eot_id|>"
                f"<|start_header_id|>user<|end_header_id|>\n\n{usr_txt}<|eot_id|>"
                f"<|start_header_id|>assistant<|end_header_id|>\n\n{prefix}"
            )

        # ChatML fallback
        return (
            f"<|im_start|>system\n{sys_txt}\n<|im_end|>\n"
            f"<|im_start|>user\n{usr_txt}\n<|im_end|>\n"
            f"<|im_start|>assistant\n{prefix}"
        )


def prune_dimmer_board(
    dimmer_board_text: str,
    *,
    keep_standby: bool = False,
) -> str:
    """Prune noisy unrelated `STANDBY` and spurious `INACTIVE` switch lines from a formatted
    Dimmer Board while preserving all `ACTIVE`, `LOCK`, `VETOED`, `SUPPRESSED`, `Lateral Inhibition`,
    `System_Entropy`, compiled manual invariants, and `SYSTEMONE` decision entries.
    """
    raw_lines = (dimmer_board_text or "").splitlines()
    if not raw_lines:
        return ""

    has_lateral_inhibition = any("Lateral Inhibition" in ln for ln in raw_lines)

    # Determine if any ACTIVE / LOCK / Lateral Inhibition / VETOED signal exists so we know
    # whether remaining generic INACTIVE starter lines are pure noise.
    has_active_or_lock = any(
        (
            ("(ACTIVE" in ln or "ACTIVE LOCK" in ln or "Winning Option:" in ln)
            and "INACTIVE" not in ln
        )
        or "Lateral Inhibition" in ln
        or "VETOED" in ln
        or "SUPPRESSED" in ln
        for ln in raw_lines
    )

    kept: list[str] = []
    for ln in raw_lines:
        stripped = ln.strip()
        if not stripped:
            if kept and kept[-1] != "":
                kept.append("")
            continue

        # Always keep section headers, entropy, manual invariants, cartridge titles, and SystemOne lines
        if (
            stripped.startswith("[")
            or stripped.startswith("Cartridge `")
            or "System_Entropy" in stripped
            or "Winning Option:" in stripped
            or "ACTIVE LOCK" in stripped
            or "VETOED" in stripped
            or "SUPPRESSED" in stripped
            or "N/A (" in stripped
            or "Lateral Inhibition" in stripped
            or "[Compiled Manual Invariant]" in stripped
        ):
            kept.append(ln)
            continue

        # Drop STANDBY cartridge lines unless explicitly requested
        if "(STANDBY" in stripped and not keep_standby:
            continue

        # Drop transitional low-signal starter rows when stronger signals exist
        if "(TRANSITIONAL)" in stripped and has_active_or_lock:
            continue

        # Keep ACTIVE lines unconditionally
        if "(ACTIVE" in stripped and "INACTIVE" not in stripped:
            kept.append(ln)
            continue

        # For INACTIVE lines: keep explicit vetoes/lateral-inhibition causes (e.g. PoU_02 when
        # lateral inhibition triggered) or when NO other active/lock signal exists; otherwise
        # prune unrelated INACTIVE clutter (such as idle physical starter PoUs during D&D/Chess).
        if "(INACTIVE" in stripped:
            is_explicit_break = any(
                tag in stripped
                for tag in (
                    "Lateral Inhibition",
                    "VETOED",
                    "V_CA=",
                )
            ) or (has_lateral_inhibition and "PoU_02_Rigid_Containment" in stripped)
            if is_explicit_break or not has_active_or_lock:
                kept.append(ln)
            continue

        kept.append(ln)

    # Remove trailing empty lines
    while kept and kept[-1] == "":
        kept.pop()
    return "\n".join(kept)


def build_verdict_prefix(
    *,
    scribe_mode: str = "diagnostic",
    dimmer_board_text: str = "",
    artifact_format: str | None = None,
    explicit_prefix: str | None = None,
    sys1_result: dict[str, Any] | None = None,
    lateral_inhibition_triggered: bool = False,
    system_entropy: float | None = None,
) -> str:
    """Build a deterministic assistant-turn prefill (`0 ms` overhead) when LUMEN has a locked verdict.

    Returns an empty string whenever uncertainty is high (`system_entropy > 0.15` without an
    explicit lock/veto) so the Scribe is never forced into an unverified conclusion.
    """
    if explicit_prefix is not None:
        return str(explicit_prefix)

    mode = (scribe_mode or "diagnostic").strip().lower()
    fmt = (artifact_format or "").strip().lower()

    # 1. Generative Artifact mode: lock opening syntax cleanly when format is known
    if mode == "generative_artifact":
        if fmt == "abc":
            return "```abc\nX:1\n"
        return ""

    # 2. Action Selection mode: prefill the locked non-vetoed SystemOne winning action
    if mode == "action_selection":
        if sys1_result and sys1_result.get("winning_key") is not None:
            win_key = str(sys1_result.get("winning_key") or sys1_result.get("choice") or "").strip()
            win_text = str(sys1_result.get("winning_text") or "").strip()
            if win_key and win_text and win_text.lower() != win_key.lower():
                return f"Selected Action: {win_key} ({win_text}).\nJustification: "
            if win_key:
                return f"Selected Action: {win_key}.\nJustification: "
        # Fallback: parse `[SYSTEMONE BATCHED HYPOTHESIS DECISION]` from the dimmer board
        m_win = re.search(r"-\s*Winning Option:\s*([^\|\n]+)", dimmer_board_text or "")
        if m_win:
            return f"Selected Action: {m_win.group(1).strip()}.\nJustification: "
        return ""

    # 3. Diagnostic mode: only prefill when a clear deterministic lock or lateral inhibition exists
    if sys1_result and sys1_result.get("fusion", {}).get("has_invariant_lock"):
        win_key = str(sys1_result.get("winning_key") or sys1_result.get("choice") or "").strip()
        win_text = str(sys1_result.get("winning_text") or "").strip()
        if win_text:
            return f"Verdict ({win_key}): {win_text}\nExplanation: "

    if lateral_inhibition_triggered or "Lateral Inhibition" in (dimmer_board_text or ""):
        return "No — Precondition Failed (Containment / Lateral Inhibition).\nExplanation: "

    # Check if entropy is high and no explicit lock occurred -> do not force prefix
    if system_entropy is not None and system_entropy > 0.15:
        return ""

    return ""


__all__ = [
    "ChatTemplateAdapter",
    "prune_dimmer_board",
    "build_verdict_prefix",
]
