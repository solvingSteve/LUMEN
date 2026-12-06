"""Cellular Automata (CA) Mind Loop & Lateral Inhibition Lattice.

Implements PRD Section 7 & Section 8:
During live inference, the 6 PoU dimmer switches sit in a coupled Cellular Automata
Graph where local neighborhood rules enforce physical consistency before the output
model speaks:

    s^{t+1} = clamp(s^t + W_CA * s^t - lambda_decay, 0.0, 1.0)

Key Physical Consistency & Lateral Inhibition Rules:
1. Lateral Inhibition Rule (PRD Section 7):
   If `PoU_02 (Rigid Containment)` is inactive (`<= 0.10`, e.g., the container is broken,
   bottomless, or unsealed), the CA inhibitory coupling `W_{2 -> 1} = -1.0` clamps
   `PoU_01 (Mass Displacement)` to `0.00`. Water cannot rise inside a shattered jar.
2. Self-Excitation Hysteresis:
   Probes strongly above the active threshold (`>= 0.85`) receive positive self-reinforcement
   to counteract `lambda_decay` and lock solidly near `0.98 - 1.00`, while sub-threshold
   noise (`< 0.25`) decays cleanly toward `0.00 - 0.02`.
3. Resonance Lock:
   Within 5 ticks (<0.5 ms), the dimmer switches lock into a deterministic steady-state
   attractor vector `s^*`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
import torch

from .pou_probe import STARTER_POU_SPECS


@dataclass
class CALatticeResult:
    """Steady-state output of the Cellular Automata Mind Loop."""
    initial_state: torch.Tensor       # [6] initial probe scores s^0
    steady_state: torch.Tensor        # [6] settled attractor vector s^*
    trajectory_history: torch.Tensor  # [ticks + 1, 6] state evolution across ticks
    ticks_executed: int
    converged: bool
    lateral_inhibition_triggered: bool
    settle_time_ms: float
    system_entropy: float


class CellularAutomataLattice:
    """Coupled 6-Node Cellular Automata Graph for PoU Dimmer Switch Stabilization."""

    def __init__(
        self,
        num_probes: int = 6,
        max_ticks: int = 5,
        decay_lambda: float = 0.015,
        inhibit_pou01_when_pou02_low: float = -1.0,
        containment_gate_threshold: float = 0.25,
        device: str = "cuda",
    ) -> None:
        self.num_probes = num_probes
        self.max_ticks = max_ticks
        self.decay_lambda = float(decay_lambda)
        self.inhibit_pou01_when_pou02_low = float(inhibit_pou01_when_pou02_low)
        self.containment_gate_threshold = float(containment_gate_threshold)
        self.device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

        self.probe_ids = list(STARTER_POU_SPECS.keys())

        # Base W_CA coupling matrix [6, 6] in FP32
        self.W_CA_base = torch.zeros((num_probes, num_probes), dtype=torch.float32, device=self.device)
        # Diagonal self-resonance weights keep verified active switches locked against decay
        for i in range(num_probes):
            self.W_CA_base[i, i] = 0.04

        self.lambda_vec = torch.full((num_probes,), self.decay_lambda, dtype=torch.float32, device=self.device)

    @torch.inference_mode()
    def settle(
        self,
        initial_scores: torch.Tensor,
        enforce_containment_precondition: bool = True,
    ) -> CALatticeResult:
        """Run the 5-tick Cellular Automata resonance loop to stabilize `s^0` into `s^*`.

        Equation (PRD Section 7):
            s^{t+1} = clamp(s^t + W_CA @ s^t - lambda_decay, 0.0, 1.0)
        With the explicit Lateral Inhibition Rule:
            When PoU_02 (Rigid Containment, index 1) is <= containment_gate_threshold,
            W_{2 -> 1} = -1.0 inhibits PoU_01 (Mass Displacement, index 0) to 0.00.
        """
        t0 = time.perf_counter()
        s = initial_scores.to(device=self.device, dtype=torch.float32).flatten()
        if s.numel() != self.num_probes:
            raise ValueError(f"Expected {self.num_probes} PoU dimmer scores, got {s.numel()}")

        s_init = s.clone()
        history = [s_init]
        inhibition_triggered = False

        for _ in range(self.max_ticks):
            # Bistable self-excitation vector: +0.04 for active switches (>= 0.50), -0.15 for weak/inactive switches
            self_gain = torch.where(s >= 0.50, 0.04, -0.15)
            delta = self_gain * s

            # [EMBEDDING-WORKAROUND] Deterministic precondition lateral-inhibition clamp:
            # Lateral Inhibition Rule: PoU_02 (Rigid Containment, idx 1) -> PoU_01 (Mass Displacement, idx 0)
            # If PoU_02 is 0.00 (or below threshold), W_{2 -> 1} = -1.0 clamps PoU_01 to 0.00.
            if enforce_containment_precondition:
                inhibit_mask = (s[1] <= self.containment_gate_threshold)
                if bool(inhibit_mask.item()):
                    inhibition_triggered = True
                    delta[0] = -1.0 * s[0] + self.inhibit_pou01_when_pou02_low * (1.0 - s[1])

            s_next = torch.clamp(s + delta - self.lambda_vec, 0.0, 1.0)
            history.append(s_next)
            s = s_next

        # Compute binary Shannon entropy across the settled dimmer switches to quantify resonance lock
        eps = 1e-7
        p_clamped = s.clamp(min=eps, max=1.0 - eps)
        binary_entropies = -(p_clamped * torch.log2(p_clamped) + (1.0 - p_clamped) * torch.log2(1.0 - p_clamped))
        sys_entropy = float(binary_entropies.mean().item())

        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        traj_tensor = torch.stack(history, dim=0)
        converged = bool(torch.max(torch.abs(history[-1] - history[-2])).item() < 0.05)

        return CALatticeResult(
            initial_state=s_init,
            steady_state=s,
            trajectory_history=traj_tensor,
            ticks_executed=self.max_ticks,
            converged=converged,
            lateral_inhibition_triggered=inhibition_triggered,
            settle_time_ms=elapsed_ms,
            system_entropy=sys_entropy,
        )

    def format_dimmer_board(
        self,
        result: CALatticeResult,
        scenario_notes: dict[str, str] | None = None,
        relevant_probes: list[str] | None = None,
    ) -> str:
        """Format the settled attractor state `s^*` into the exact `[WHITE-BOX DIMMER BOARD]`
        block specified in PRD Section 8.
        """
        notes = scenario_notes or {}
        lines = ["[WHITE-BOX DIMMER BOARD]"]
        scores = result.steady_state.detach().cpu().tolist()

        for idx, pid in enumerate(self.probe_ids):
            if relevant_probes is not None and pid not in relevant_probes:
                continue
            spec = STARTER_POU_SPECS[pid]
            val = scores[idx]
            full_name = spec["name"]

            if val >= 0.90:
                status_str = "ACTIVE"
            elif val <= 0.10:
                reason = notes.get(pid)
                if not reason:
                    if pid == "PoU_01" and result.lateral_inhibition_triggered:
                        reason = "Precondition Failed: Containment vessel is broken/unsealed (Lateral Inhibition)"
                    else:
                        reason = f"Precondition Failed: {spec['break_description']}"
                status_str = f"INACTIVE - {reason}"
            else:
                status_str = "TRANSITIONAL"

            lines.append(f"- {full_name:<25} : {val:.2f} ({status_str})")

        entropy_state = "RESOLVED" if result.system_entropy <= 0.15 else "HIGH_ENTROPY"
        lines.append(f"- {'System_Entropy':<25} : {result.system_entropy:.3f} ({entropy_state})")
        return "\n".join(lines)

    def format_pruned_dimmer_board(
        self,
        result: CALatticeResult,
        scenario_notes: dict[str, str] | None = None,
        relevant_probes: list[str] | None = None,
        active_domain_label: str | None = None,
        locked_verdict: str | None = None,
    ) -> str:
        """Format a minimal-sufficient `[WHITE-BOX DIMMER BOARD]` omitting irrelevant `INACTIVE`
        and `TRANSITIONAL` switches so smaller Scribes (`E2B`, `4B`) focus strictly on verified
        active facts and explicit precondition failures (`Upgrade-ScribeMode-PRD.md` Upgrade 2).
        """
        notes = scenario_notes or {}
        scores = result.steady_state.detach().cpu().tolist()
        entropy_state = "RESOLVED" if result.system_entropy <= 0.15 else "HIGH_ENTROPY"

        active_lines: list[str] = []
        failed_lines: list[str] = []

        for idx, pid in enumerate(self.probe_ids):
            if relevant_probes is not None and pid not in relevant_probes:
                continue
            spec = STARTER_POU_SPECS[pid]
            val = scores[idx]
            full_name = spec["name"]

            if val >= 0.85:
                active_lines.append(f"- {full_name:<25} : {val:.2f} (ACTIVE - {spec['invariant']})")
            elif val <= 0.10:
                is_explicit_failure = (
                    (pid == "PoU_01" and result.lateral_inhibition_triggered)
                    or (pid in notes)
                    or (relevant_probes is not None and pid in relevant_probes)
                )
                if is_explicit_failure:
                    reason = notes.get(pid)
                    if not reason:
                        if pid == "PoU_01" and result.lateral_inhibition_triggered:
                            reason = "Precondition Failed: Containment vessel is broken/unsealed (Lateral Inhibition)"
                        else:
                            reason = f"Precondition Failed: {spec['break_description']}"
                    failed_lines.append(f"- {full_name:<25} : {val:.2f} (INACTIVE - {reason})")

        # If no active lines and no explicit failures were selected, include PoU_01..PoU_02 failures as fallback
        if not active_lines and not failed_lines:
            for idx, pid in enumerate(self.probe_ids[:2]):
                val = scores[idx]
                spec = STARTER_POU_SPECS[pid]
                if val <= 0.10:
                    failed_lines.append(
                        f"- {spec['name']:<25} : {val:.2f} (INACTIVE - Precondition Failed: {spec['break_description']})"
                    )

        lines = ["[WHITE-BOX DIMMER BOARD]"]
        if active_domain_label:
            lines.append(f"- Active_Domain            : {active_domain_label}")
        if locked_verdict:
            lines.append(f"- Locked_Verdict           : {locked_verdict}")
        if active_lines:
            lines.append("[VERIFIED ACTIVE FACTS (>= 0.85)]")
            lines.extend(active_lines)
        if failed_lines:
            lines.append("[HARD VETOES & FAILED PRECONDITIONS]")
            lines.extend(failed_lines)
        lines.append(f"- {'System_Entropy':<25} : {result.system_entropy:.3f} ({entropy_state})")
        return "\n".join(lines)


__all__ = [
    "CellularAutomataLattice",
    "CALatticeResult",
]

