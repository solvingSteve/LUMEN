"""Built-in fallback evaluator for the `PacMan_Strategy` cartridge.

# [SYMBOLIC-PARSER]
Parses structured arcade route cards (`UP | SAFE outs 12 gap 3.7 room 54 | ...`) and
symbolic Pac-Man telemetry dicts/strings into 13 tactical PoU activations and CA vetoes.
"""

from __future__ import annotations

import re
from typing import Any


def evaluate_pacman_strategy_cartridge(
    raw_state: Any,
    state_str: str,
    instructions: str,
    options: dict[str, str],
) -> dict[str, Any] | None:
    r"""Execute Candidate 4: The "Pac-Man Optimal Strategy Cartridge" (`PacMan_Strategy`).

    Implements the 13 Space-Weighted Strategic PoUs + CA Lateral Inhibition Lattice for Arcade Pac-Man:
    - $P_1 \dots P_4$ (`Directional Threat Clamps` — `UP`, `DOWN`, `LEFT`, `RIGHT`)
    - $P_5$ (`DeadEndPincerVeto`)
    - $P_6$ (`FrightenedStatePolarityFlip`)
    - $P_7$ (`PelletGeodesicAttractor`)
    - $P_8$ (`ReverseOscillationInhibitor`)
    - $P_9$ (`CorridorClearingCommitment`)
    - $P_{10}$ (`EndgameTargetBeacon`)
    - $P_{11}$ (`GhostPriorityChokePoint`)
    - $P_{12}$ (`EnergizerStashPreserver`)
    - $P_{13}$ (`LevelClearWinLock`)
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
    # [SYMBOLIC-PARSER] Parses fixed pipe-delimited numeric route card telemetry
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

        if any_clears:
            pou_scores["P13_LevelClearWinLock"] = 0.99

        if power_pellet_active:
            pou_scores["P6_FrightenedPolarityFlip"] = 0.99
        elif power_value.startswith(("HIGH", "REQUIRED")) and any(c["power"] is not None for c in parsed_cards):
            pou_scores["P6_FrightenedPolarityFlip"] = 0.94

        survivable_geos = [c["geodesic_potential"] for c in parsed_cards if c["status"] in ("SAFE", "TIGHT") and c["near"] is not None]
        if survivable_geos:
            pou_scores["P7_PelletGeodesicAttractor"] = round(min(0.99, max(0.18, max(survivable_geos) / 100.0)), 4)

        fwd_viable = any(c["status"] != "DEADLY" and c["gap"] >= 1.0 for c in fwd_cards)
        if has_rev and fwd_viable:
            for c in parsed_cards:
                if c["reverse"] and not (c["clears_level"] and not fwd_clears):
                    c["reverse_vetoed"] = True
            if any(c.get("reverse_vetoed") for c in parsed_cards):
                pou_scores["P8_ReverseOscillationInhibitor"] = 0.99

        if is_endgame:
            pou_scores["P10_EndgameTargetBeacon"] = 0.99

        for c in parsed_cards:
            bdir = c["base_dir"]
            if not c["clears_level"]:
                if (c["gap"] < 2.0 or c["status"] == "DEADLY") and not (power_pellet_active and c["eat"] is not None and c["status"] == "SAFE"):
                    if bdir in dir_to_pou_key:
                        pou_scores[dir_to_pou_key[bdir]] = 0.12 if (power_pellet_active and c["status"] == "SAFE") else 0.98
                if c["status"] in ("TRAPPED", "DEADLY") or c["outs"] == 0 or (c["room"] <= 8 and c["status"] != "SAFE"):
                    pou_scores["P5_DeadEndPincerVeto"] = 0.99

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

            if not c["clears_level"] and (hunters_near > 0 or c["closing_ghost"] or c["parallel_ghost"]) and not power_pellet_active:
                if c["parallel_ghost"] or (c["status"] == "SAFE" and c["gap"] >= 5.0 and not c["closing_ghost"]):
                    c["choke_clear_parallel"] = True
                elif c["closing_ghost"] or c["status"] == "TIGHT" or c["gap"] < 3.5:
                    c["choke_closing"] = True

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

        utilities: dict[str, float] = {}
        for c in parsed_cards:
            u = {"SAFE": 0.0, "TIGHT": -65.0, "TRAPPED": -250.0, "DEADLY": -1000.0}.get(c["status"], -1000.0)
            if c["clears_level"]:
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
                room_term = 0.0 if is_endgame else min(c["room"], 80) * 0.1
                u += min(c["outs"], 10) * 4.0 + min(c["gap"], 10) * 2.0 + room_term

            if c.get("choke_clear_parallel"):
                u += 18.0
            elif c.get("choke_closing"):
                u -= 18.0

            if c["eat"] is not None:
                u += 110.0 - 2.5 * c["eat"][1]
            if c["power"] is not None:
                if power_value.startswith(("HIGH", "REQUIRED")):
                    u += 95.0 - 3.0 * c["power"]
                elif c.get("energizer_penalized"):
                    u -= 55.0

            if c["near"] is not None:
                geo_scale = 1.0 if (c["status"] == "SAFE" or c["clears_level"]) else 0.25
                u += geo_scale * c["geodesic_potential"]

            if c.get("corridor_committed"):
                u += 18.0 + 2.0 * min(c["path_dots"], 8) + (10.0 if (current_heading and c["base_dir"] == current_heading) else 0.0)

            if is_endgame:
                u += 2.0 * c["path_dots"]
                if c["near"] is not None and (c["status"] == "SAFE" or c["clears_level"]):
                    u += 60.0 / (1.0 + 0.08 * c["near"]) - 2.5 * c["near"]
            else:
                u += 3.0 * c["path_dots"] + 0.4 * c["ahead"]

            if c["fruit"] is not None:
                u += max(0, 30 - c["fruit"])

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
    # [SYMBOLIC-PARSER] Parses key=value and directional spatial cues into 13 PoUs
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

        if raw_state.get("t_pac") is not None and raw_state.get("t_ghost") is not None:
            tp_v = float(raw_state["t_pac"])
            tg_v = float(raw_state["t_ghost"])
            mg_v = float(raw_state.get("margin", 1.0))
            if tp_v + mg_v < tg_v:
                pou_scores["P9_CorridorClearingCommitment"] = 0.98
                c_dir = str(raw_state.get("pellet_line_dir") or raw_state.get("heading") or "UP").upper()
                committed_dirs.add(c_dir)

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
        for npat in (
            rf"\b{d_low}\b[^.\n;|]*?\bnear\s*(?:==|=|:)?\s*([\d.]+)",
            rf"near[_\s]+{d_low}\s*(?:==|=|:)\s*([\d.]+)",
            rf"\b{d_low}\b[^.\n;|]*?closest\s+(?:dot|pellet)\s+(?:is\s+)?([\d.]+)\s*tiles?",
        ):
            mn = re.search(npat, combined_low)
            if mn:
                near_distances[d_name] = float(mn.group(1))
        if re.search(rf"\b{d_low}\b[^.\n;|]*?(?:pincer|corridor trap|dead-end|dead end|two ghosts bound|trapped)", combined_low) or re.search(
            rf"(?:pincer|corridor trap|dead-end|dead end|two ghosts bound)[^.\n;|]*?\b{d_low}\b", combined_low
        ):
            pincer_dirs.add(d_name)
        if re.search(rf"\b{d_low}\b[^.\n;|]*?(?:frightened|blue ghost|edible|chase|eat ghost)", combined_low) or re.search(
            rf"(?:frightened|blue ghost|edible)\s+ghost[^.\n;|]*?\b{d_low}\b", combined_low
        ):
            chase_dirs.add(d_name)
        if re.search(rf"\b{d_low}\b[^.\n;|]*?(?:power pellet|energizer)", combined_low) or re.search(
            rf"(?:power pellet|energizer)[^.\n;|]*?\b{d_low}\b", combined_low
        ):
            power_pellet_dirs.add(d_name)
        if re.search(rf"\b{d_low}\b[^.\n;|]*?(?:closing|choke point|converging|head-on)", combined_low) or re.search(
            rf"(?:closing|choke point|converging|head-on)[^.\n;|]*?\b{d_low}\b", combined_low
        ):
            closing_dirs.add(d_name)
        if re.search(rf"\b{d_low}\b[^.\n;|]*?(?:parallel|traveling away|moving away|receding|diverging)", combined_low) or re.search(
            rf"(?:parallel|traveling away|moving away|receding|diverging)[^.\n;|]*?\b{d_low}\b", combined_low
        ):
            parallel_dirs.add(d_name)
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

            if (matched_dir and matched_dir in closing_dirs) or any(w in opt_low for w in ("closing on", "choke point", "head-on")):
                sc -= 45.0
                pou_scores["P11_GhostPriorityChokePoint"] = 0.97
            if (matched_dir and matched_dir in parallel_dirs) or any(w in opt_low for w in ("parallel segment", "traveling away", "moving away", "receding")):
                sc += 45.0
                pou_scores["P11_GhostPriorityChokePoint"] = 0.97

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
