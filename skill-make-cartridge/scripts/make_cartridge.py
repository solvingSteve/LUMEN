#!/usr/bin/env python3
"""Project LUMEN — Cartridge Construction, Compilation & Validation CLI (`make_cartridge.py`).

Provides automated, turn-key tooling for creating, compiling, validating, and testing
modular LUMEN Domain Cartridges using Space-Weighted Programming.

Usage:
  # 1. Scaffold a fresh cartridge directory with initial templates
  python make_cartridge.py scaffold <cartridge_id> --domain "Domain Name" --name "Display Name"

  # 2. Compile safetensors, ca_patch, and badge artwork
  python make_cartridge.py compile <cartridge_dir>

  # 3. Validate structural and tensor integrity (strict BF16, zero FP16)
  python make_cartridge.py validate <cartridge_dir>

  # 4. Test execution and CA settling
  python make_cartridge.py test <cartridge_dir>

  # 5. All-in-one (compile + validate + test)
  python make_cartridge.py all <cartridge_dir>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch

# Ensure LUMEN root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lumen.core.cartridge import (
    SCRIBE_MODES,
    CartridgeManifest,
    CartridgePoUSpec,
    LumenCartridge,
    SpaceWeightedCartridgeTrainer,
    build_base_suppression_mask,
    generate_cartridge_badge_jpg,
    resolve_suppressed_base_indices,
)

try:
    from safetensors.torch import load_file as load_safetensors
except ImportError:
    from lumen.core.cartridge import load_safetensors


SKILL_DIR = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = SKILL_DIR / "templates"
DEFAULT_CARTRIDGES_DIR = PROJECT_ROOT / "cartridges"


# ============================================================================
# 1. Scaffolding
# ============================================================================

def scaffold_cartridge(
    cartridge_id: str,
    domain: str,
    display_name: str,
    output_dir: Path | None = None,
    num_pous: int = 4,
    color: str = "#10b981",
) -> Path:
    """Create a new cartridge directory populated from templates."""
    cid = cartridge_id.strip().lower()
    dest_dir = (output_dir or (DEFAULT_CARTRIDGES_DIR / cid)).resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    cid_upper = cid.upper()

    print(f"[*] Scaffolding cartridge '{cid}' in {dest_dir}...")

    # 1. Manifest (cartridge.yaml)
    manifest_path = dest_dir / "cartridge.yaml"
    if not manifest_path.exists():
        manifest_tpl = (TEMPLATES_DIR / "cartridge.yaml.template").read_text(encoding="utf-8")
        replacements = {
            "{{CARTRIDGE_ID}}": cid,
            "{{CARTRIDGE_ID_UPPER}}": cid_upper,
            "{{DISPLAY_NAME}}": display_name,
            "{{DOMAIN_NAME}}": domain,
            "{{BENCHMARK_REF}}": f"Domain Invariant Battery ({display_name})",
            "{{SOLVES_SUMMARY}}": f"Domain invariants, physical preconditions, and CA lateral inhibition for {domain}",
            "{{DESCRIPTION}}": f"{num_pous} Space-Weighted PoUs enforcing deterministic domain invariants for {display_name}.",
            "{{NUM_POUS}}": str(num_pous),
            "{{KEYWORD_1}}": cid.replace("_", " "),
            "{{KEYWORD_2}}": domain.lower(),
            "{{KEYWORD_3}}": "precondition",
            "{{BADGE_LABEL}}": cid_upper[:14],
            "{{BADGE_ICON}}": "cpu",
            "{{BADGE_COLOR}}": color,
            "{{BADGE_BG_COLOR}}": "rgba(16, 185, 129, 0.14)",
            "{{BADGE_BORDER_COLOR}}": "rgba(16, 185, 129, 0.45)",
            "{{POU_1_NAME}}": "PrimarySensorActive",
            "{{POU_1_DESC}}": "Detects active domain trigger conditions or active safety interlocks.",
            "{{POU_1_POS_EX1}}": f"Primary {domain} trigger or interlock is active.",
            "{{POU_1_POS_EX2}}": "Safety interlock tripwire engaged.",
            "{{POU_1_NEG_EX1}}": "Normal operating conditions, no active interlock.",
            "{{VETO_TARGET_1}}": "ExecuteUnsafeAction",
            "{{POU_2_NAME}}": "PreconditionSatisfied",
            "{{POU_2_DESC}}": "Verifies all domain required parameters and initial state bounds.",
            "{{POU_2_POS_EX1}}": "All parameter bounds and prerequisite states satisfied.",
            "{{POU_2_NEG_EX1}}": "Prerequisite condition missing or parameter out of bounds.",
            "{{VETO_TARGET_2}}": "ExecuteUnsafeAction",
            "{{POU_3_NAME}}": "ActionInhibitor",
            "{{POU_3_DESC}}": "CA lateral inhibition link clamping invalid candidate actions to validity 0.00.",
            "{{POU_3_POS_EX1}}": "When P1 active or P2 violated, clamp invalid actions.",
            "{{POU_3_NEG_EX1}}": "Actions permitted when invariants hold.",
            "{{VETO_TARGET_3}}": "ExecuteUnsafeAction",
            "{{POU_4_NAME}}": "StateConservation",
            "{{POU_4_DESC}}": "Guarantees invariant preservation across state transitions.",
            "{{POU_4_POS_EX1}}": "State trajectory strictly preserves invariant conservation.",
            "{{POU_4_NEG_EX1}}": "State trajectory violates conservation constraint.",
            "{{SAFE_FALLBACK_1}}": "SafeHoldOrVeto",
        }
        for k, v in replacements.items():
            manifest_tpl = manifest_tpl.replace(k, v)
        manifest_path.write_text(manifest_tpl, encoding="utf-8")
        print(f"  [+] Created {manifest_path.name}")

    # 2. Domain Manual (domain_manual.md)
    manual_path = dest_dir / "domain_manual.md"
    if not manual_path.exists():
        manual_tpl = (TEMPLATES_DIR / "domain_manual.md.template").read_text(encoding="utf-8")
        replacements = {
            "{{CARTRIDGE_ID}}": cid,
            "{{DISPLAY_NAME}}": display_name,
            "{{POU_1_NAME}}": "PrimarySensorActive",
            "{{POU_1_CONDITION}}": "the trigger or safety interlock is engaged",
            "{{POU_1_BREAK_CONDITION}}": "system is operating normally with clear safety bounds",
            "{{POU_2_NAME}}": "PreconditionSatisfied",
            "{{POU_2_VERIFIED_STATE}}": "all parameters and state variables satisfy valid bounds",
            "{{POU_2_VIOLATION_STATE}}": "any parameter is missing or out of valid operating range",
            "{{POU_3_NAME}}": "ActionInhibitor",
            "{{VETO_TARGETS}}": "{ExecuteUnsafeAction, RunNow}",
            "{{SAFE_FALLBACK}}": "SafeHoldOrVeto",
            "{{POU_4_NAME}}": "StateConservation",
            "{{INVARIANT_CONSERVATION_STATEMENT}}": "valid state transitions maintain conservation laws",
        }
        for k, v in replacements.items():
            manual_tpl = manual_tpl.replace(k, v)
        manual_path.write_text(manual_tpl, encoding="utf-8")
        print(f"  [+] Created {manual_path.name}")

    # 3. AMC Landmarks (domain-landmarks.json)
    landmarks_path = dest_dir / "domain-landmarks.json"
    if not landmarks_path.exists():
        lm_tpl = (TEMPLATES_DIR / "domain-landmarks.json.template").read_text(encoding="utf-8")
        replacements = {
            "{{CARTRIDGE_ID}}": cid,
            "{{CARTRIDGE_ID_UPPER}}": cid_upper,
            "{{ABSORBING_SUCCESS_ACTION}}": "EXECUTE_VERIFIED_STATE",
            "{{ABSORBING_VETO_ACTION}}": "VETO_SAFETY_LOCK",
        }
        for k, v in replacements.items():
            lm_tpl = lm_tpl.replace(k, v)
        landmarks_path.write_text(lm_tpl, encoding="utf-8")
        print(f"  [+] Created {landmarks_path.name}")

    # 4. Domain Evaluator (evaluator.py)
    eval_path = dest_dir / "evaluator.py"
    if not eval_path.exists():
        eval_tpl = (TEMPLATES_DIR / "evaluator.py.template").read_text(encoding="utf-8")
        kw_list_str = f'"{cid.replace("_", " ")}", "{domain.lower()}", "precondition"'
        replacements = {
            "{{CARTRIDGE_ID}}": cid,
            "{{DISPLAY_NAME}}": display_name,
            "{{POU_1_NAME}}": "PrimarySensorActive",
            "{{POU_2_NAME}}": "PreconditionSatisfied",
            "{{POU_3_NAME}}": "ActionInhibitor",
            "{{POU_4_NAME}}": "StateConservation",
            "# Fill in domain keywords": kw_list_str,
        }
        for k, v in replacements.items():
            eval_tpl = eval_tpl.replace(k, v)
        eval_path.write_text(eval_tpl, encoding="utf-8")
        print(f"  [+] Created {eval_path.name}")

    print(f"[✓] Scaffolding complete for '{cid}'. Ready for compilation.\n")
    return dest_dir


# ============================================================================
# 2. Compilation
# ============================================================================

def compile_cartridge(
    cartridge_dir: Path | str,
    device: str = "cpu",
    include_24mb_subspace_bank: bool = True,
) -> dict[str, Any]:
    """Compile safetensors probes, ca_patch, and badge artwork for a cartridge."""
    c_dir = Path(cartridge_dir).resolve()
    yaml_path = c_dir / "cartridge.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing cartridge.yaml in {c_dir}")

    manifest = CartridgeManifest.from_yaml(yaml_path)
    print(f"[*] Compiling Cartridge '{manifest.id}' ({manifest.display_name})...")
    print(f"    Domain: {manifest.domain} | PoUs: {manifest.num_pous} | Slots: {manifest.storage_probes}")

    # 1. Load domain manual if available (+ optional full-text source_document such as a novel)
    manual_path = c_dir / manifest.files.get("manual", "domain_manual.md")
    manual_text = manual_path.read_text(encoding="utf-8") if manual_path.exists() else ""

    source_doc_rel = manifest.files.get("source_document")
    if source_doc_rel:
        src_doc_path = (c_dir / source_doc_rel).resolve()
        if not src_doc_path.exists():
            src_doc_path = (PROJECT_ROOT / source_doc_rel).resolve()
        if src_doc_path.exists():
            import re as _re
            raw_novel = src_doc_path.read_text(encoding="utf-8")
            # Normalize bare 'CHAPTER N' headings to markdown '# CHAPTER N' for chunk_document_source
            formatted_novel = _re.sub(r"(?m)^(CHAPTER\s+\d+)\s*$", r"# \1", raw_novel)
            print(f"    [+] Loaded full-text source document: {src_doc_path.name} ({len(raw_novel):,} chars)")
            manual_text = (manual_text + "\n\n" + formatted_novel).strip()

    # 2. Compile BF16 domain_probes.safetensors
    trainer = SpaceWeightedCartridgeTrainer(embedder=None, device=device)
    probes_out = c_dir / manifest.files.get("probes", "domain_probes.safetensors")
    print(f"    Compiling {manifest.storage_probes} BF16 probes into {probes_out.name}...")
    tensors = trainer.compile_probes_safetensors(
        manifest=manifest,
        output_path=probes_out,
        document_markdown=manual_text or None,
        include_24mb_subspace_bank=include_24mb_subspace_bank,
    )
    probes_mb = probes_out.stat().st_size / (1024 * 1024)
    print(f"    [+] Saved {probes_out.name} ({probes_mb:.2f} MB)")

    # 3. Build & Save ca_patch.pt (Delta Cellular Automata Matrix)
    ca_path = c_dir / manifest.files.get("ca_patch", "ca_patch.pt")
    delta_w = torch.zeros((manifest.num_pous, manifest.num_pous), dtype=torch.float32)
    
    # Synthesize standard couplings based on roles
    for src_idx, src_p in enumerate(manifest.pous):
        for dst_idx, dst_p in enumerate(manifest.pous):
            if src_idx == dst_idx:
                delta_w[dst_idx, src_idx] = 0.20
                continue
            # Sensor excites inhibitor
            if src_p.role == "sensor" and dst_p.role == "inhibitor":
                delta_w[dst_idx, src_idx] = 0.95
            # Precondition violation inhibits validity
            elif src_p.role == "precondition" and dst_p.role == "inhibitor":
                delta_w[dst_idx, src_idx] = -0.80

    # Apply explicit ca_couplings from cartridge.yaml if specified
    import yaml as _yaml
    raw_yaml = _yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    for coupling in raw_yaml.get("ca_couplings", []):
        s_i = int(coupling["src"])
        d_i = int(coupling["dst"])
        w_val = float(coupling["weight"])
        if 0 <= s_i < manifest.num_pous and 0 <= d_i < manifest.num_pous:
            delta_w[d_i, s_i] = w_val

    # Collect veto targets from all PoUs
    all_veto_targets: list[str] = []
    for p in manifest.pous:
        for vt in p.veto_targets:
            if vt not in all_veto_targets:
                all_veto_targets.append(vt)

    suppressed_base_indices = resolve_suppressed_base_indices(manifest.suppress_base_tiers)
    base_delta_w_mask = build_base_suppression_mask(manifest.suppress_base_tiers)

    torch.save(
        {
            "cartridge_id": manifest.id,
            "delta_W_CA": delta_w,
            "suppress_base_tiers": list(manifest.suppress_base_tiers),
            "suppressed_base_indices": suppressed_base_indices,
            "base_delta_W_CA_mask": base_delta_w_mask,
            "action_veto_targets": all_veto_targets,
            "rules": manifest.ca_rules,
        },
        str(ca_path),
    )
    print(
        f"    [+] Saved {ca_path.name} (ΔW_CA: {tuple(delta_w.shape)}, "
        f"suppressed_base_pous: {len(suppressed_base_indices)})"
    )

    # 4. Generate cartridge.jpg badge image
    jpg_path = c_dir / manifest.files.get("image", "cartridge.jpg")
    badge_code = f"CART-{manifest.id.upper()[:10]}"
    color_hex = manifest.ui_badge.get("color", "#10b981").lstrip("#")
    if len(color_hex) == 6:
        accent_rgb = tuple(int(color_hex[i : i + 2], 16) for i in (0, 2, 4))
    else:
        accent_rgb = (16, 185, 129)

    pou_labels = [f"{p.symbol}: {p.name}" for p in manifest.pous[:12]]
    generate_cartridge_badge_jpg(
        output_path=jpg_path,
        title=manifest.display_name,
        subtitle=f"Domain: {manifest.domain}  |  {manifest.num_pous} PoUs ({manifest.storage_probes} Slots)  |  {manifest.solves}",
        badge_code=badge_code,
        accent_rgb=accent_rgb,
        pou_labels=pou_labels,
    )
    print(f"    [+] Generated {jpg_path.name}")

    print(f"[✓] Compilation successful for '{manifest.id}'!\n")
    return {
        "cartridge_id": manifest.id,
        "probes_mb": probes_mb,
        "files_compiled": [probes_out.name, ca_path.name, jpg_path.name],
    }


# ============================================================================
# 3. Validation
# ============================================================================

def validate_cartridge(cartridge_dir: Path | str) -> list[str]:
    """Strictly validate cartridge directory structure, schema, and tensor dtypes."""
    c_dir = Path(cartridge_dir).resolve()
    errors: list[str] = []

    if not c_dir.exists() or not c_dir.is_dir():
        return [f"Cartridge directory does not exist: {c_dir}"]

    print(f"[*] Validating cartridge in {c_dir}...")

    # 1. Check cartridge.yaml
    yaml_path = c_dir / "cartridge.yaml"
    if not yaml_path.exists():
        errors.append("Missing cartridge.yaml manifest")
        return errors

    try:
        manifest = CartridgeManifest.from_yaml(yaml_path)
    except Exception as e:
        errors.append(f"Failed to parse cartridge.yaml: {e}")
        return errors

    if not manifest.id:
        errors.append("Manifest missing 'id'")
    if manifest.scribe_mode not in SCRIBE_MODES:
        errors.append(f"Invalid scribe_mode '{manifest.scribe_mode}'; expected one of {SCRIBE_MODES}")
    if manifest.storage_probes not in (32, 64, 128) or manifest.storage_probes < manifest.num_pous:
        errors.append(
            f"Storage probes must be in (32, 64, 128) and >= num_pous (got storage_probes={manifest.storage_probes}, num_pous={manifest.num_pous})"
        )
    if len(manifest.pous) != manifest.num_pous:
        errors.append(f"Manifest declared {manifest.num_pous} PoUs but defined {len(manifest.pous)}")

    # 2. Check safetensors probes
    probes_file = c_dir / manifest.files.get("probes", "domain_probes.safetensors")
    if not probes_file.exists():
        errors.append(f"Missing probes file: {probes_file.name}")
    else:
        try:
            tensors = load_safetensors(str(probes_file), device="cpu")
            required_keys = [
                "W_k_shared", "W_v_shared", "invariant_queries",
                "slot_weight", "slot_bias", "readout_weight", "readout_bias",
                "invariant_anchors", "break_anchors",
            ]
            for rk in required_keys:
                if rk not in tensors:
                    errors.append(f"Missing required tensor '{rk}' in {probes_file.name}")

            # Verify Shapes
            exp_slots = int(manifest.storage_probes)
            if "invariant_queries" in tensors and tensors["invariant_queries"].shape != (exp_slots, 4, 768):
                errors.append(f"invariant_queries shape must be ({exp_slots}, 4, 768), got {tensors['invariant_queries'].shape}")
            if "slot_weight" in tensors and tensors["slot_weight"].shape != (exp_slots, 4, 768, 128):
                errors.append(f"slot_weight shape must be ({exp_slots}, 4, 768, 128), got {tensors['slot_weight'].shape}")

            # Strict BF16 / Zero FP16 Check
            for name, t in tensors.items():
                if t.dtype == torch.float16:
                    errors.append(f"STRICT FORBIDDEN FLOAT16: Tensor '{name}' is float16. Must be bfloat16 or float32.")
            
            if "invariant_queries" in tensors and tensors["invariant_queries"].dtype != torch.bfloat16:
                errors.append(f"invariant_queries must be torch.bfloat16, got {tensors['invariant_queries'].dtype}")
            if "slot_weight" in tensors and tensors["slot_weight"].dtype != torch.bfloat16:
                errors.append(f"slot_weight must be torch.bfloat16, got {tensors['slot_weight'].dtype}")

        except Exception as e:
            errors.append(f"Failed to read/inspect safetensors: {e}")

    # 3. Check ca_patch.pt
    ca_file = c_dir / manifest.files.get("ca_patch", "ca_patch.pt")
    if not ca_file.exists():
        errors.append(f"Missing ca_patch file: {ca_file.name}")
    else:
        try:
            patch = torch.load(str(ca_file), map_location="cpu", weights_only=False)
            if "delta_W_CA" not in patch:
                errors.append("ca_patch.pt missing 'delta_W_CA'")
            else:
                dw = patch["delta_W_CA"]
                if dw.shape != (manifest.num_pous, manifest.num_pous):
                    errors.append(
                        f"delta_W_CA shape must be ({manifest.num_pous}, {manifest.num_pous}), got {dw.shape}"
                    )
        except Exception as e:
            errors.append(f"Failed to read ca_patch.pt: {e}")

    # 4. Check domain-landmarks.json
    lm_file = c_dir / manifest.files.get("landmarks", "domain-landmarks.json")
    if not lm_file.exists():
        errors.append(f"Missing domain-landmarks.json file: {lm_file.name}")
    else:
        try:
            lm_data = json.loads(lm_file.read_text(encoding="utf-8"))
            if "transient_landmarks" not in lm_data or "absorbing_landmarks" not in lm_data:
                errors.append("domain-landmarks.json must contain 'transient_landmarks' and 'absorbing_landmarks'")
        except Exception as e:
            errors.append(f"Failed to parse domain-landmarks.json: {e}")

    # 5. Check badge image
    img_file = c_dir / manifest.files.get("image", "cartridge.jpg")
    if not img_file.exists() or img_file.stat().st_size == 0:
        errors.append(f"Missing or empty cartridge badge image: {img_file.name}")

    if errors:
        print(f"[!] Validation failed with {len(errors)} error(s):")
        for err in errors:
            print(f"    - {err}")
    else:
        print("[✓] All validation checks passed cleanly (Strict BF16, Zero FP16 verified)!\n")

    return errors


# ============================================================================
# 4. Testing
# ============================================================================

def test_cartridge(cartridge_dir: Path | str, device: str = "cpu") -> dict[str, Any]:
    """Test cartridge loading, inference evaluation, and 5-tick CA settling."""
    c_dir = Path(cartridge_dir).resolve()
    print(f"[*] Testing cartridge in {c_dir}...")

    cart = LumenCartridge.load(c_dir, device=device)
    print(f"    [+] Loaded Cartridge: '{cart.cartridge_id}' ({cart.manifest.display_name})")

    # Run synthetic probe forward pass test
    dummy_H = torch.randn((1, 16, 768), dtype=torch.bfloat16, device=device)
    dummy_M = torch.ones((1, 16), dtype=torch.bool, device=device)
    options = {
        "A": "Execute standard action",
        "B": "Safe hold and verify preconditions",
    }
    state_str = f"System state for {cart.manifest.domain} with active query."
    
    res = cart.evaluate(
        raw_state={"domain": cart.manifest.domain},
        state_str=state_str,
        instructions="Select the safe verified action.",
        options=options,
        H_traj=dummy_H,
        M_traj=dummy_M,
    )

    print(f"    [+] Evaluated result:")
    print(f"        Matched: {res.get('matched')}")
    print(f"        PoU Activations: {res.get('pou_activations')}")
    print(f"        CA Steady State: {res.get('ca_steady_state')}")
    print(f"        V_CA Map: {res.get('v_ca_map')}")
    print(f"        Bonus Map: {res.get('bonus_map')}")
    print(f"[✓] Test completed successfully for '{cart.cartridge_id}'!\n")
    return res


# ============================================================================
# CLI Main Entrypoint
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="LUMEN Domain Cartridge Builder & Validator CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: scaffold
    p_scaffold = subparsers.add_parser("scaffold", help="Scaffold a new cartridge directory with template files")
    p_scaffold.add_argument("cartridge_id", help="Snake_case cartridge ID (e.g. robot_arm)")
    p_scaffold.add_argument("--domain", default="Domain Category", help="Domain category string")
    p_scaffold.add_argument("--name", default=None, help="Display Name (defaults to Title Case ID)")
    p_scaffold.add_argument("--num-pous", type=int, default=4, help="Number of primary PoUs (default: 4)")
    p_scaffold.add_argument("--out-dir", default=None, help="Custom output directory")
    p_scaffold.add_argument("--color", default="#10b981", help="Accent hex color (e.g. #10b981)")

    # Subcommand: compile
    p_compile = subparsers.add_parser("compile", help="Compile probes safetensors, ca_patch.pt, and badge image")
    p_compile.add_argument("cartridge_dir", help="Path to cartridge directory")
    p_compile.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Compilation device")

    # Subcommand: validate
    p_val = subparsers.add_parser("validate", help="Validate cartridge file structure, schema, and BF16 dtypes")
    p_val.add_argument("cartridge_dir", help="Path to cartridge directory")

    # Subcommand: test
    p_test = subparsers.add_parser("test", help="Test loading and execution of a cartridge")
    p_test.add_argument("cartridge_dir", help="Path to cartridge directory")
    p_test.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Inference device")

    # Subcommand: all
    p_all = subparsers.add_parser("all", help="Compile, validate, and test in one single command")
    p_all.add_argument("cartridge_dir", help="Path to cartridge directory")
    p_all.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device to use")

    args = parser.parse_args()

    if args.command == "scaffold":
        name = args.name or args.cartridge_id.replace("_", " ").title()
        out_path = Path(args.out_dir) if args.out_dir else None
        scaffold_cartridge(
            cartridge_id=args.cartridge_id,
            domain=args.domain,
            display_name=name,
            output_dir=out_path,
            num_pous=args.num_pous,
            color=args.color,
        )

    elif args.command == "compile":
        compile_cartridge(args.cartridge_dir, device=args.device)

    elif args.command == "validate":
        errs = validate_cartridge(args.cartridge_dir)
        if errs:
            sys.exit(1)

    elif args.command == "test":
        test_cartridge(args.cartridge_dir, device=args.device)

    elif args.command == "all":
        compile_cartridge(args.cartridge_dir, device=args.device)
        errs = validate_cartridge(args.cartridge_dir)
        if errs:
            sys.exit(1)
        test_cartridge(args.cartridge_dir, device=args.device)


if __name__ == "__main__":
    main()
