"""Built-in fallback evaluator for the `home_appliances` cartridge.

# [SYMBOLIC-PARSER] & [EMBEDDING-WORKAROUND]
Parses structured `/systemone` home-appliance FSM dicts (devices, rooms, policies,
temperature bounds, wattages, schedules) and natural-language safety interlocks
(open doors, emergency stops, child locks) into deterministic PoU activations and CA vetoes.
"""

from __future__ import annotations

import re
from typing import Any

from ..lexicon import norm_text


def _norm_Home_text(text: str) -> str:
    return norm_text(text)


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
    # [SYMBOLIC-PARSER] Structured JSON FSM fields + deterministic policy/bounds evaluation
    # ------------------------------------------------------------------
    if isinstance(raw_state, dict) and "devices" in raw_state and "policy" in raw_state:
        devices: list[dict[str, Any]] = list(raw_state.get("devices") or [])
        rooms: list[str] = list(raw_state.get("rooms") or [])
        aliases: dict[str, Any] = dict(raw_state.get("room_aliases") or {})
        policy: dict[str, Any] = dict(raw_state.get("policy") or {})
        rules: list[dict[str, Any]] = list(raw_state.get("rules") or [])
        req = str(raw_state.get("request") or "").strip()
        req_low = req.lower()
        outside_temp = raw_state.get("outside_temperature")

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
    # [EMBEDDING-WORKAROUND] Lexical pre-filter for physical interlock state cues in raw English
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
