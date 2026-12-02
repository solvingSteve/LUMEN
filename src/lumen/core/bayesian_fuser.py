"""
LumenBayesianFuser: Dual Platt-Scaled Logit Fusion Engine.

Combines parametric LLM choice logits with white-box causal resonance,
dynamic AMC entropy gating, and cellular automata lateral inhibition vetoes.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


class LumenBayesianFuser(nn.Module):
    """
    Blends parametric backbone logits with LUMEN causal resonance.

    Formula:
        FusedScore(m) = (L_LLM(m) / T_LLM) 
                        + w_lumen * alpha(H_m) * E_Lumen(m) 
                        - lambda_veto * V_CA(m)

    where:
        alpha(H_m) = clamp(1.0 - (H_m - entropy_floor) / (entropy_ceiling - entropy_floor), 0.0, 1.0)
                     if H_m <= hard_gate_entropy (0.15) else 0.0
    """

    def __init__(
        self,
        temperature_llm: float = 4.1451,
        w_lumen: float = 2.0,
        lambda_veto: float = 100.0,
        entropy_floor: float = 0.05,
        entropy_ceiling: float = 0.35,
        hard_gate_entropy: Optional[float] = 0.15,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        self.entropy_floor = float(entropy_floor)
        self.entropy_ceiling = float(entropy_ceiling)
        self.hard_gate_entropy = float(hard_gate_entropy) if hard_gate_entropy is not None else None
        self.lambda_veto = float(lambda_veto)

        # Calibration parameters (parameterized in log-space for temperature positivity)
        self.log_t_llm = nn.Parameter(torch.log(torch.tensor(float(max(temperature_llm, 1e-4)))))
        self.raw_w_lumen = nn.Parameter(torch.tensor(float(w_lumen)))

    @property
    def temperature_llm(self) -> float:
        return float(torch.exp(self.log_t_llm).item())

    @property
    def w_lumen(self) -> float:
        return float(self.raw_w_lumen.item())

    def compute_alpha(self, amc_entropy: torch.Tensor) -> torch.Tensor:
        """Calculates dynamic causal scaling factor alpha based on AMC Shannon entropy.
        
        Asymmetric Fusion Hard Gate:
            If amc_entropy > hard_gate_entropy (0.15), alpha evaluates to identically 0.0.
        """
        norm_entropy = (amc_entropy - self.entropy_floor) / (self.entropy_ceiling - self.entropy_floor)
        alpha = torch.clamp(1.0 - norm_entropy, min=0.0, max=1.0)
        if self.hard_gate_entropy is not None:
            alpha = torch.where(amc_entropy > self.hard_gate_entropy, torch.zeros_like(alpha), alpha)
        return alpha

    def forward(
        self,
        llm_logits: torch.Tensor,
        lumen_res: torch.Tensor,
        ca_veto: torch.Tensor,
        amc_entropy: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Executes fused inference pass.

        Args:
            llm_logits: Tensor of shape [B, K] from the host LLM decision head.
            lumen_res: Tensor of shape [B, K] from the PoU / Dynamic AMC absorption solve.
            ca_veto: Tensor of shape [B, K] representing lateral inhibition flags (1.0 = vetoed).
            amc_entropy: Tensor of shape [B] or [B, K] representing AMC Shannon entropy.

        Returns:
            Tuple of (fused_scores, probabilities) both shaped [B, K].
        """
        device = llm_logits.device
        t_llm = torch.exp(self.log_t_llm).to(device)
        w_lum = self.raw_w_lumen.to(device)

        if amc_entropy.ndim == 1 and llm_logits.ndim == 2:
            amc_entropy = amc_entropy.unsqueeze(-1).expand_as(llm_logits)
        elif amc_entropy.ndim == 0 and llm_logits.ndim == 1:
            amc_entropy = amc_entropy.expand_as(llm_logits)
        elif amc_entropy.ndim == 1 and llm_logits.ndim == 1 and amc_entropy.shape[0] != llm_logits.shape[0]:
            amc_entropy = amc_entropy.expand_as(llm_logits)

        alpha = self.compute_alpha(amc_entropy.to(device))

        scaled_llm = llm_logits / t_llm
        scaled_lumen = w_lum * (alpha * lumen_res.to(device))
        veto_term = self.lambda_veto * ca_veto.to(device)

        fused_scores = scaled_llm + scaled_lumen - veto_term
        probabilities = F.softmax(fused_scores, dim=-1)

        return fused_scores, probabilities

    # -------------------------------------------------------------------------
    # Upstream Calibration Engine for Host Applications
    # -------------------------------------------------------------------------

    def fit(
        self,
        llm_logits: torch.Tensor,
        lumen_res: torch.Tensor,
        ca_veto: torch.Tensor,
        amc_entropy: torch.Tensor,
        targets: torch.Tensor,
        lr: float = 0.05,
        max_iter: int = 60,
    ) -> Dict[str, Any]:
        """
        Optimizes Dual Platt parameters (temperature_llm and w_lumen) against ground-truth labels.
        Exposed for host applications to run during initial calibration or dynamic tuning.

        Args:
            llm_logits: [N, K] validation split logits.
            lumen_res: [N, K] causal resonance matrices.
            ca_veto: [N, K] lateral inhibition vectors.
            amc_entropy: [N] or [N, K] entropy values.
            targets: [N] ground-truth class indices.
            lr: Learning rate for L-BFGS.
            max_iter: Optimization steps.

        Returns:
            Dictionary containing calibrated metrics, Brier scores, and ECE.
        """
        self.train()
        device = next(self.parameters()).device

        llm_logits = llm_logits.to(device).float()
        lumen_res = lumen_res.to(device).float()
        ca_veto = ca_veto.to(device).float()
        amc_entropy = amc_entropy.to(device).float()
        targets = targets.to(device).long()

        optimizer = optim.LBFGS([self.log_t_llm, self.raw_w_lumen], lr=lr, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            fused, _ = self.forward(llm_logits, lumen_res, ca_veto, amc_entropy)
            loss = criterion(fused, targets)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.eval()

        # Compute empirical diagnostics
        with torch.no_grad():
            final_scores, probs = self.forward(llm_logits, lumen_res, ca_veto, amc_entropy)
            nll = float(criterion(final_scores, targets).item())
            preds = torch.argmax(probs, dim=-1)
            accuracy = float((preds == targets).float().mean().item())

            # Brier Score
            k_classes = probs.shape[-1]
            one_hot = F.one_hot(targets, num_classes=k_classes).float()
            brier = float(torch.mean(torch.sum((probs - one_hot) ** 2, dim=-1)).item())

            # Expected Calibration Error (ECE - 10 Bins)
            ece = self._calculate_ece(probs, targets, n_bins=10)

        return {
            "temperature_llm": round(self.temperature_llm, 4),
            "w_lumen": round(self.w_lumen, 4),
            "lambda_veto": self.lambda_veto,
            "validation_accuracy": round(accuracy, 4),
            "negative_log_likelihood": round(nll, 4),
            "calibrated_brier": round(brier, 4),
            "calibrated_ece": round(ece, 4),
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }

    def fit_llm_only(
        self,
        llm_logits: torch.Tensor,
        targets: torch.Tensor,
        lr: float = 0.05,
        max_iter: int = 50,
    ) -> Dict[str, Any]:
        """Fallback calibration routine when Tier 0 (LUMEN) is toggled off in the host app."""
        self.train()
        device = next(self.parameters()).device
        llm_logits = llm_logits.to(device).float()
        targets = targets.to(device).long()

        optimizer = optim.LBFGS([self.log_t_llm], lr=lr, max_iter=max_iter)
        criterion = nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            scaled = llm_logits / torch.exp(self.log_t_llm)
            loss = criterion(scaled, targets)
            loss.backward()
            return loss

        optimizer.step(closure)
        self.eval()

        # LUMEN influence set to inactive
        with torch.no_grad():
            self.raw_w_lumen.data.fill_(0.0)
            scaled = llm_logits / torch.exp(self.log_t_llm)
            probs = F.softmax(scaled, dim=-1)
            k_classes = probs.shape[-1]
            one_hot = F.one_hot(targets, num_classes=k_classes).float()
            brier = float(torch.mean(torch.sum((probs - one_hot) ** 2, dim=-1)).item())
            ece = self._calculate_ece(probs, targets, n_bins=10)

        return {
            "temperature_llm": round(self.temperature_llm, 4),
            "w_lumen": 0.0,
            "lambda_veto": self.lambda_veto,
            "calibrated_brier": round(brier, 4),
            "calibrated_ece": round(ece, 4),
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        }

    @staticmethod
    def _calculate_ece(probs: torch.Tensor, targets: torch.Tensor, n_bins: int = 10) -> float:
        """Computes Expected Calibration Error over binned softmax outputs."""
        confidences, predictions = torch.max(probs, dim=-1)
        accuracies = predictions.eq(targets)
        ece = torch.zeros(1, device=probs.device)
        bin_boundaries = torch.linspace(0, 1, n_bins + 1, device=probs.device)

        for i in range(n_bins):
            in_bin = confidences.gt(bin_boundaries[i]) & confidences.le(bin_boundaries[i + 1])
            prop_in_bin = in_bin.float().mean()
            if prop_in_bin.item() > 0:
                accuracy_in_bin = accuracies[in_bin].float().mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

        return float(ece.item())

    # -------------------------------------------------------------------------
    # Serialization
    # -------------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temperature_llm": round(self.temperature_llm, 4),
            "w_lumen": round(self.w_lumen, 4),
            "lambda_veto": self.lambda_veto,
            "entropy_floor": self.entropy_floor,
            "entropy_ceiling": self.entropy_ceiling,
            "hard_gate_entropy": self.hard_gate_entropy,
        }

    def save_config(self, filepath: Union[str, Path], metadata: Optional[Dict[str, Any]] = None) -> None:
        """Saves calibrated configuration for persistent host caching."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if metadata:
            payload["metadata"] = metadata

        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def from_config(cls, filepath: Union[str, Path]) -> LumenBayesianFuser:
        """Factory constructor loading an existing JSON calibration artifact."""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            temperature_llm=data.get("temperature_llm", 4.1451),
            w_lumen=data.get("w_lumen", 2.0),
            lambda_veto=data.get("lambda_veto", 100.0),
            entropy_floor=data.get("entropy_floor", 0.05),
            entropy_ceiling=data.get("entropy_ceiling", 0.35),
            hard_gate_entropy=data.get("hard_gate_entropy", 0.15),
        )


# Alias matching architecture diagram
LumenFuser = LumenBayesianFuser
