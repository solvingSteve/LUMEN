"""1,000-PoU Developmental Curriculum Taxonomy & Generator (Pre-K to Grade 12).

Scales Project LUMEN from the 6 Starter PoUs through the 300-PoU K-8 Ontology all the way
to the full **1,000-PoU Pre-K to Grade 12 Universal Causal Invariant Curriculum**:

- Tier 1: Pre-K to Grade 3 (Physical Foundations) — PoU_001 to PoU_050 (50 PoUs, Domains 1–8)
  Covers:
    1. Rigid Containment & Boundaries (PoU_001 .. PoU_007)
    2. Support Surfaces & Static Equilibrium (PoU_008 .. PoU_013)
    3. Gravity & Free-Fall Kinematics (PoU_014 .. PoU_019)
    4. Rigid Contact, Force & Simple Machines (PoU_020 .. PoU_025)
    5. Fluid Displacement & Hydraulics (PoU_026 .. PoU_031)
    6. Direct Tool Reach & Mechanical Extension (PoU_032 .. PoU_037)
    7. Object Permanence & Spatio-Temporal Continuity (PoU_038 .. PoU_044)
    8. Primitive Agency: Self vs. Environment (PoU_045 .. PoU_050)

- Tier 2: Grade 4 to Grade 8 (Social, Thermodynamic & Causal Mechanics) — PoU_051 to PoU_300 (250 PoUs, Domains 9–13)
  Covers:
    9.  Signaling Integrity & Epistemic Trust (PoU_051 .. PoU_100, 50 PoUs)
    10. Reciprocal Debt, Cooperation & Game Theory (PoU_101 .. PoU_150, 50 PoUs)
    11. Territorial Ownership, Property & Stewardship (PoU_151 .. PoU_200, 50 PoUs)
    12. Conservation of Energy, Mass & Thermodynamics (PoU_201 .. PoU_250, 50 PoUs)
    13. Asymmetric Power Dynamics & Institutional Causality (PoU_251 .. PoU_300, 50 PoUs)

- Tier 3: Grade 9 to Grade 12 (High School Universal Causal Invariants) — PoU_301 to PoU_1000 (700 PoUs, Domains 14–27)
  Core High School Table (PoU_301 .. PoU_600):
    14. Grade 9  — Formal Logic & Epistemic Fallacies (PoU_301 .. PoU_350, 50 PoUs)
    15. Grade 10 — Chemistry, Phase States & Reactions (PoU_351 .. PoU_400, 50 PoUs)
    16. Grade 10 — Electromagnetism, Fields & Circuits (PoU_401 .. PoU_450, 50 PoUs)
    17. Grade 11 — Systems Dynamics & Feedback Loops (PoU_451 .. PoU_500, 50 PoUs)
    18. Grade 11 — Probability, Base Rates & Information (PoU_501 .. PoU_550, 50 PoUs)
    19. Grade 12 — Macro-Incentives, Mechanism Design & Law (PoU_551 .. PoU_600, 50 PoUs)
  Extended High School Capstone (PoU_601 .. PoU_1000):
    20. Grade 9  — Wave Mechanics, Optics & Resonance (PoU_601 .. PoU_650, 50 PoUs)
    21. Grade 9  — Cellular Homeostasis, Genetics & Metabolism (PoU_651 .. PoU_700, 50 PoUs)
    22. Grade 10 — Continuum Fluid Dynamics & Structural Buckling (PoU_701 .. PoU_750, 50 PoUs)
    23. Grade 10 — Algorithmic Complexity, State & Computability (PoU_751 .. PoU_800, 50 PoUs)
    24. Grade 11 — Causal Inference, Confounding & Counterfactuals (PoU_801 .. PoU_850, 50 PoUs)
    25. Grade 11 — Information Asymmetry, Zero-Knowledge & Security (PoU_851 .. PoU_900, 50 PoUs)
    26. Grade 12 — Conservation Symmetries, Relativistic & Quantum Bounds (PoU_901 .. PoU_950, 50 PoUs)
    27. Grade 12 — Social Choice, Voting Paradoxes & Multi-Agent Alignment (PoU_951 .. PoU_1000, 50 PoUs)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PoUConceptSpec:
    pou_id: str               # e.g., "PoU_001" .. "PoU_1000"
    index: int                # 0 .. 999
    grade_band: str           # "PreK-G3", "G4-G8", or "G9-G12"
    grade_level: int          # 0 (Pre-K) .. 12 (Grade 12)
    domain_id: str            # e.g., "D01_CONTAINMENT" .. "D27_SOCIAL_CHOICE_ALIGNMENT"
    domain_label: str
    concept_name: str
    target_invariant: str
    absorbing_sink: str
    counterfactual_break: str
    prerequisite_pou_indices: tuple[int, ...]  # Lower-grade PoUs that laterally gate this PoU if violated


# ---------------------------------------------------------------------------
# 27 Developmental Domains (Pre-K to Grade 12 = 1,000 PoUs Total)
# ---------------------------------------------------------------------------
DOMAIN_BLUEPRINTS: list[dict[str, Any]] = [
    # ==================== TIER 1: PRE-K TO GRADE 3 (50 PoUs, Domains 1–8) ====================
    {
        "domain_id": "D01_CONTAINMENT",
        "domain_label": "Rigid Containment & Boundaries",
        "grade_band": "PreK-G3",
        "grades": [0, 1],
        "absorbing_sink": "A_CONTAINED_TRANSLATION",
        "prereq_domains": [],
        "concepts": [
            ("Sealed_Vessel_Translation", "Enclosed solid or fluid translates identically with an intact sealed vessel", "Bottomless cylinder or ruptured bag leaves payload behind"),
            ("Open_Rim_Tilt_Spillage", "Tilting an open-topped vessel past its rim plane spills liquid over the lip", "Upright vertical translation keeps fluid level below the rim"),
            ("Sieve_Mesh_Filtration", "Perforated mesh retains solids larger than aperture while passing liquid", "Pouring pure water into a wire colander expecting fluid retention"),
            ("Flexible_Boundary_Deformation", "Closed elastic membrane deforms shape while conserving internal volume", "Punctured balloon or torn sack loses internal contents"),
            ("Nested_Hierarchical_Containment", "Object inside box A inside crate B moves with crate B across space", "Object placed outside box A fails to move when crate B translates"),
            ("Inverted_Open_Vessel_Escape", "Inverting an unsealed open cup downward under gravity releases contents", "Sealed lid prevents downward release during inversion"),
            ("Rigid_Wall_Lateral_Confinement", "Intact lateral walls prevent horizontal dispersion of granular sand", "Shattered side panel allows granular pile to collapse outward"),
        ],
    },
    {
        "domain_id": "D02_SUPPORT_SURFACES",
        "domain_label": "Support Surfaces & Static Equilibrium",
        "grade_band": "PreK-G3",
        "grades": [0, 1],
        "absorbing_sink": "A_STATIC_EQUILIBRIUM",
        "prereq_domains": [],
        "concepts": [
            ("Horizontal_Table_Normal_Support", "Rigid horizontal surface exerts upward normal force balancing weight", "Collapsible paper tissue fails under heavy iron block"),
            ("Center_Of_Mass_Base_Support", "Block remains stable while center-of-mass projection stays inside support base", "Cantilevering >50% of uniform block past ledge triggers tipping torque"),
            ("Tensile_Cable_Suspension", "Taut overhead steel cable balances downward weight via upward tension", "Severed or slack string provides zero upward suspension force"),
            ("Inclined_Plane_Friction_Lock", "Rough incline with static friction >= mg sin(theta) holds block stationary", "Frictionless greased ice ramp allows immediate downhill acceleration"),
            ("Tripod_Three_Point_Stability", "Three non-collinear rigid legs define a stable support plane under load", "Single unbraced pin leg topples sideways under lateral perturbation"),
            ("Arch_Compressive_Load_Transfer", "Wedged keystone transfers downward load into lateral abutment compression", "Removing the central keystone collapses the unsupported arch span"),
        ],
    },
    {
        "domain_id": "D03_GRAVITY_FALLING",
        "domain_label": "Gravity & Free-Fall Kinematics",
        "grade_band": "PreK-G3",
        "grades": [1, 2],
        "absorbing_sink": "A_GRAVITATIONAL_FALL",
        "prereq_domains": ["D02_SUPPORT_SURFACES"],
        "concepts": [
            ("Unsupported_Free_Fall", "Removing mechanical support causes mass to accelerate downward along gravity", "Object resting on wide solid oak table experiences zero downward fall"),
            ("Vacuum_Equal_Acceleration", "Absent air drag, heavy and light dense spheres accelerate downward equally", "Parachute canopy generates aerodynamic drag slowing descent"),
            ("Pendulum_Restoring_Swing", "Displaced suspended bob accelerates toward lowest gravitational potential point", "Bob resting at bottom dead center experiences zero net tangential force"),
            ("Projectile_Parabolic_Drop", "Horizontally launched ball curves downward under continuous vertical gravity", "Ball rolling on continuous horizontal track maintains constant height"),
            ("Plumb_Line_Vertical_Alignment", "Freely hanging weight aligns string strictly along local gravity vector", "Anchored rigid rod bent sideways resists vertical alignment"),
            ("Terminal_Velocity_Drag_Balance", "Falling feather reaches constant speed when upward air resistance equals weight", "Dense lead ball over short drop accelerates continuously with negligible drag"),
        ],
    },
    {
        "domain_id": "D04_RIGID_CONTACT",
        "domain_label": "Rigid Contact & Impulse Mechanics",
        "grade_band": "PreK-G3",
        "grades": [1, 2],
        "absorbing_sink": "A_MOMENTUM_TRANSFERRED",
        "prereq_domains": [],
        "concepts": [
            ("Solid_Impenetrability", "Two rigid solids cannot occupy the same spatial coordinates simultaneously", "Gaseous mist clouds interpenetrate within the same chamber"),
            ("Head_On_Elastic_Collision", "Moving billiard ball transfers forward momentum to stationary target ball", "Shadow or light beam striking a ball transfers zero mechanical impulse"),
            ("Wedge_Lateral_Splitting", "Driven rigid wedge converts downward axial force into outward lateral separation", "Soft foam sponge compressed against wood fails to split grain"),
            ("Lever_Fulcrum_Torque_Advantage", "Long effort arm around rigid fulcrum multiplies upward lifting force on load", "Fulcrum absent or lever made of limp rubber fails to lift heavy load"),
            ("Interlocking_Gear_Rotation", "Meshed rigid gear teeth enforce opposite angular rotation on adjacent wheel", "Stripped toothless smooth wheels slip without transmitting torque"),
            ("Static_Friction_Sliding_Threshold", "Horizontal push must exceed mu_s * N before resting block initiates sliding", "Feather touch below static friction threshold leaves heavy crate motionless"),
        ],
    },
    {
        "domain_id": "D05_FLUID_DISPLACEMENT",
        "domain_label": "Fluid Displacement & Hydraulics",
        "grade_band": "PreK-G3",
        "grades": [1, 2],
        "absorbing_sink": "A_FLUID_ELEVATED",
        "prereq_domains": ["D01_CONTAINMENT"],
        "concepts": [
            ("Submerged_Solid_Volume_Displacement", "Submerged dense non-porous solid elevates bounded liquid column by its volume", "Porous dry kitchen sponge absorbs liquid and lowers free water meniscus"),
            ("Archimedes_Buoyant_Flotation", "Object with density lower than fluid floats displacing weight-equivalent liquid", "Solid tungsten sphere sinks rapidly to the bottom of water beaker"),
            ("Soluble_Dissolution_Non_Displacement", "Dissolving salt ions occupy intermolecular spaces without raising level like stone", "Insoluble glass marbles displace full macroscopic volume"),
            ("Communicating_Vessels_Equalization", "Connected open tubes of liquid equalize to an identical horizontal hydrostatic level", "Closed valve blocking connecting pipe prevents level equalization"),
            ("Hydraulic_Incompressible_Piston", "Force on small piston transmits pressure equally through confined incompressible liquid", "Compressible air pocket or ruptured hose dissipates hydraulic stroke"),
            ("Overflow_Brim_Spill_Volume", "Submerging solid into brim-full vessel spills volume exactly equal to solid volume", "Half-full pitcher accommodates displaced rise without overflowing rim"),
        ],
    },
    {
        "domain_id": "D06_TOOL_REACH",
        "domain_label": "Direct Tool Reach & Mechanical Extension",
        "grade_band": "PreK-G3",
        "grades": [2, 3],
        "absorbing_sink": "A_REACH_EXTENDED",
        "prereq_domains": ["D04_RIGID_CONTACT"],
        "concepts": [
            ("Rigid_Rod_Axial_Push", "Stiff unbending pole spans spatial gap and transmits axial push force to target", "Limp wet cotton rope buckles under compression and transfers zero push"),
            ("Distal_Hook_Pull_Capture", "Rigid curved hook engages distant handle and transmits tensile pull to agent", "Straight smooth rod slipping off round surface fails to pull object inward"),
            ("Reach_Length_Sufficiency", "Tool length >= target distance bridges gap to establish mechanical contact", "Tiny two-centimeter twig fails to reach target two meters away"),
            ("Compound_Socket_Pole_Extension", "Locking two rigid segments end-to-end doubles effective kinematic reach", "Unjoined loose sticks held side-by-side fail to extend reach length"),
            ("Tongs_Pinch_Grasp_Transfer", "Pivoted rigid jaws transmit squeezing force to grasp hot or distant object", "Disconnected parallel twigs without pivot fail to clamp slippery sphere"),
            ("Pulley_Redirected_Hoist", "Rope over overhead rigid pulley redirects downward pull into upward load lift", "Frayed snapped cord or jammed wheel fails to hoist suspended bucket"),
        ],
    },
    {
        "domain_id": "D07_OBJECT_PERMANENCE",
        "domain_label": "Object Permanence & Spatio-Temporal Continuity",
        "grade_band": "PreK-G3",
        "grades": [2, 3],
        "absorbing_sink": "A_PERMANENCE_CONSERVED",
        "prereq_domains": ["D01_CONTAINMENT"],
        "concepts": [
            ("Opaque_Screen_Occlusion_Persistence", "Solid ball rolling behind opaque screen continues existing along its path", "Dissolving vapor puff vanishes before exiting far side of screen"),
            ("Container_Swap_Trajectory_Tracking", "Object hidden under cup A and moved to position X remains under cup A at X", "Searching empty cup B at original position fails to locate moved object"),
            ("Darkness_State_Invariance", "Extinguishing room lights leaves physical mass and position of furniture unchanged", "Photographic projection on wall disappears when projector lamp turns off"),
            ("Tunnel_Constant_Velocity_Emergence", "Car entering straight tunnel at speed v emerges at exit after L/v seconds", "Obstructed blocked tunnel traps vehicle inside without emergence"),
            ("Physical_Footprint_Trace_Inference", "Fresh deep pawprints in mud imply prior passage of heavy physical agent", "Hard dry granite rock records zero impression from passing animal"),
            ("Shadow_Light_Blockage_Geometry", "Opaque body between point light and wall casts continuous geometric shadow", "Transparent clear glass pane allows light transmission without dark umbra"),
            ("Reversible_Cloth_Covering", "Draping cloth over toy conceals visibility while preserving 3D solid geometry", "Crushing hollow paper shell permanently alters underlying geometry"),
        ],
    },
    {
        "domain_id": "D08_PRIMITIVE_AGENCY",
        "domain_label": "Primitive Agency (Self vs. Environment)",
        "grade_band": "PreK-G3",
        "grades": [2, 3],
        "absorbing_sink": "A_AGENCY_VERIFIED",
        "prereq_domains": ["D04_RIGID_CONTACT", "D07_OBJECT_PERMANENCE"],
        "concepts": [
            ("Self_Propelled_Uphill_Motion", "Autonomous agent expends internal metabolic/motor energy to climb uphill against gravity", "Passive inanimate rock only rolls downhill along gravitational gradient"),
            ("Goal_Directed_Obstacle_Detour", "Agent alters path around newly placed barrier to reach stationary food goal", "Ballistic cannonball collides blindly into barrier without detouring"),
            ("Line_Of_Sight_Perceptual_Access", "Agent can visually detect target only when unobstructed optical path exists", "Opaque brick wall between agent eyes and target blocks visual awareness"),
            ("Contingent_Action_Effect_Binding", "Pressing connected switch causes immediate coupled illumination of lamp", "Pressing disconnected dummy button produces zero causal state change"),
            ("Proportional_Effort_Allocation", "Agent scales muscular pulling force proportionally to perceived load mass", "Fixed-output clockwork spring stalls completely against heavy boulder"),
            ("Self_Other_Kinematic_Distinction", "Visual flow caused by own head rotation is distinguished from external object motion", "Uncompensated camera shake misattributes sensor motion to stationary wall"),
        ],
    },

    # ==================== TIER 2: GRADE 4 TO GRADE 8 (250 PoUs, Domains 9–13) ====================
    {
        "domain_id": "D09_SIGNAL_INTEGRITY",
        "domain_label": "Signaling Integrity & Epistemic Trust",
        "grade_band": "G4-G8",
        "grades": [4, 5, 6, 7, 8],
        "absorbing_sink": "A_TRUST_ANNIHILATED",
        "prereq_domains": ["D08_PRIMITIVE_AGENCY"],
        "sub_concepts_50": [
            ("Cry_Wolf_False_Alarm_Decay", "Repeated false alarms drive Bayesian channel reliability to zero and halt response", "Single verified emergency alarm backed by real fire sustains full mobilization"),
            ("Costly_Signaling_Handicap", "High-cost unforgeable signal credibly reveals true underlying capability", "Cheap talk boast with zero verification cost is discounted by receivers"),
            ("Multi_Source_Independent_Corroboration", "Three independent sensors reporting identical anomaly confirm true event", "Single echoing rumor repeated through dependent chain fails independence"),
            ("Sybil_Fake_Identity_Amplification", "One deceptive actor controlling ten puppet aliases creates false consensus illusion", "Cryptographically verified unique hardware keys prevent Sybil multiplication"),
            ("Boy_Who_Cried_Wolf_Hysteresis", "Once epistemic trust hits zero, a single true alarm is ignored without external proof", "Consistent 100% precision record triggers instant high-priority mobilization"),
            ("Channel_Noise_vs_Malicious_Spoofing", "Random symmetric bit flips degrade SNR predictably whereas spoofing biases direction", "Authenticated error-correcting code detects and rejects forged packet"),
            ("Whistleblower_Evidence_Verification", "Documentary ledger proof accompanying warning validates high-stakes claim", "Unverifiable anonymous accusation without evidence fails epistemic audit"),
            ("Calibration_Drift_Attenuation", "Sensor with uncompensated thermal bias systematically over-reports threshold", "Reference-calibrated instrument maintains zero-bias measurement fidelity"),
            ("Selective_Omission_Half_Truth", "Withholding critical failure data while reporting partial success distorts posterior", "Complete full-disclosure audit log preserves accurate risk assessment"),
            ("Commitment_Bond_Slashing", "Staking forfeitable collateral behind a forecast aligns sender honesty incentives", "Zero-penalty prediction allows reckless false alarm broadcasting"),
        ],
    },
    {
        "domain_id": "D10_RECIPROCAL_DEBT",
        "domain_label": "Reciprocal Debt, Cooperation & Game Theory",
        "grade_band": "G4-G8",
        "grades": [4, 5, 6, 7, 8],
        "absorbing_sink": "A_SYMBIOTIC_PAYOFF",
        "prereq_domains": ["D08_PRIMITIVE_AGENCY", "D09_SIGNAL_INTEGRITY"],
        "sub_concepts_50": [
            ("Asymmetric_Rescue_Reciprocity", "Low-cost aid during partner crisis creates reciprocal bond that saves donor later", "Parasitic recipient extracts aid and defects when benefactor is trapped"),
            ("Iterated_Tit_For_Tat_Stability", "Matching partner's prior cooperation while punishing defection sustains mutual payoff", "Unconditional cooperation against chronic defector leads to donor exhaustion"),
            ("Tragedy_Of_Commons_Depletion", "Unregulated greedy extraction exceeding regeneration rate collapses shared fishery", "Enforced cooperative harvest quota preserves renewable resource equilibrium"),
            ("Comparative_Advantage_Specialization", "Trading specialized outputs yields bilateral surplus exceeding autarky", "Refusing trade and duplicating inefficient production lowers total welfare"),
            ("Escrow_Atomic_Exchange", "Simultaneous conditional release via neutral escrow prevents first-mover betrayal", "Unsecured unilateral prepayment to anonymous stranger invites defection"),
            ("Public_Goods_Free_Rider_Erosion", "Unpunished free-riding on shared levee maintenance erodes collective contribution", "Proportional benefit-linked contribution sustains shared infrastructure"),
            ("Restitution_And_Contrite_Forgiveness", "Compensating accidental damage restores cooperative equilibrium and prevents feud", "Refusing restitution after harm locks agents into mutual retaliation"),
            ("Coalition_Synergy_Superadditivity", "Complementary skills (vision + strength) generate joint payoff greater than sum of parts", "Internal sabotage within team reduces output below solo baseline"),
            ("Delayed_Gratification_Investment", "Foregoing immediate consumption to plant seed grain multiplies future harvest", "Consuming all seed stock during spring causes autumn famine"),
            ("Reputation_Ledger_Portability", "Publicly audited history of honoring debts enables instant trust with new partners", "History of serial default excludes defector from future credit networks"),
        ],
    },
    {
        "domain_id": "D11_TERRITORIAL_OWNERSHIP",
        "domain_label": "Territorial Ownership, Property & Stewardship",
        "grade_band": "G4-G8",
        "grades": [4, 5, 6, 7, 8],
        "absorbing_sink": "A_BOUNDARY_RESPECTED",
        "prereq_domains": ["D01_CONTAINMENT", "D07_OBJECT_PERMANENCE", "D10_RECIPROCAL_DEBT"],
        "sub_concepts_50": [
            ("Homestead_Labor_Creation_Claim", "Agent who clears land and builds shelter establishes recognized primary stewardship", "Raider seizing finished shelter by force violates productive ownership invariant"),
            ("Voluntary_Title_Transfer", "Mutual consent and consideration transfer valid ownership title from seller to buyer", "Coerced signature under duress or forged deed fails valid title transfer"),
            ("Custodial_Bailment_Obligation", "Temporary custodian guarding a borrowed tool must return it intact to owner", "Custodian selling borrowed item to third party commits conversion breach"),
            ("Boundary_Marker_Demarcation", "Clear physical fence or surveyed coordinates eliminate accidental border encroachment", "Ambiguous unmarked frontier triggers recurring territorial friction"),
            ("Emergency_Necessity_Harbor", "Docking at private pier during lethal storm to save life requires only damage compensation", "Destroying dock for amusement during calm weather constitutes unexcused trespass"),
            ("Riparian_Downstream_Externality", "Upstream factory dumping toxins violates downstream farm's territorial integrity", "Closed-loop filtration preserves downstream water quality and property rights"),
            ("Commons_Rotational_Grazing", "Scheduled parcel rotation prevents overgrazing and sustains pasture fertility", "Unbounded simultaneous crowding strips topsoil into barren dust"),
            ("Abandonment_And_Salvage", "Explicitly discarded derelict vessel in open waters becomes eligible for salvage", "Locked bicycle parked briefly outside shop remains active private property"),
            ("Easement_Right_Of_Way", "Landlocked parcel retains narrow transit corridor without claiming neighbor's crops", "Blocking agreed transit path traps interior resident and breaches easement"),
            ("Proportional_Defensive_Deterrence", "Perimeter alarm and sturdy lock deter opportunistic intrusion without lethal escalation", "Leaving vault wide open in high-risk zone invites immediate resource loss"),
        ],
    },
    {
        "domain_id": "D12_CONSERVATION_ENERGY",
        "domain_label": "Conservation of Energy, Mass & Thermodynamics",
        "grade_band": "G4-G8",
        "grades": [4, 5, 6, 7, 8],
        "absorbing_sink": "A_ENERGY_CONSERVED",
        "prereq_domains": ["D03_GRAVITY_FALLING", "D05_FLUID_DISPLACEMENT", "D07_OBJECT_PERMANENCE"],
        "sub_concepts_50": [
            ("Potential_To_Kinetic_Conversion", "Rollercoaster descending frictionless drop converts mgh potential into 1/2 mv^2 kinetic energy", "Coaster cannot coast higher than its initial release elevation without external work"),
            ("Frictional_Thermal_Dissipation", "Sliding block decelerates as macroscopic kinetic energy converts into microscopic heat", "Expecting rough sliding block to accelerate spontaneously violates 2nd Law"),
            ("Closed_System_Mass_Conservation", "Wood burning inside sealed oxygen chamber conserves total mass of ash and gases", "Open chimney allows flue gas escape, making residual ash weigh less than log"),
            ("Perpetual_Motion_Impossibility", "No closed mechanical cycle can output more work than input energy due to entropy loss", "Claiming over-unity wheel generates infinite free electricity without fuel"),
            ("Elastic_Spring_Potential_Storage", "Compressing steel spring by dx stores 1/2 k(dx)^2 reversible mechanical energy", "Plastic deformation of soft lead wire dissipates work as heat without rebound"),
            ("Phase_Change_Latent_Heat_Plateau", "Melting ice absorbs thermal energy at constant 0C until phase transition completes", "Assuming temperature rises linearly while solid ice and water coexist"),
            ("Thermal_Conduction_Equilibrium", "Hot iron bar placed in cool water transfers heat until both reach identical temperature", "Heat flowing spontaneously from cold ice cube into boiling kettle"),
            ("Stoichiometric_Limiting_Reagent", "Combustion halts immediately when sealed jar's oxygen is exhausted despite excess fuel", "Expecting candle to burn indefinitely inside airtight bell jar"),
            ("Electrical_Power_Joule_Heating", "Current I through resistance R dissipates I^2 R thermal power in filament", "Open circuit with broken wire carries zero current and generates zero heat"),
            ("Flywheel_Rotational_Inertia_Buffer", "Spinning heavy flywheel stores 1/2 I omega^2 energy to smooth intermittent torque", "Featherweight plastic disc stores negligible rotational kinetic energy"),
        ],
    },
    {
        "domain_id": "D13_POWER_DYNAMICS",
        "domain_label": "Asymmetric Power Dynamics & Institutional Causality",
        "grade_band": "G4-G8",
        "grades": [5, 6, 7, 8],
        "absorbing_sink": "A_EQUILIBRIUM_ENFORCED",
        "prereq_domains": ["D09_SIGNAL_INTEGRITY", "D10_RECIPROCAL_DEBT", "D11_TERRITORIAL_OWNERSHIP"],
        "sub_concepts_50": [
            ("Monopoly_Bottleneck_Toll_Extraction", "Single controller of only mountain pass extracts monopoly rent from traders", "Opening parallel bypass road eliminates bottleneck pricing power"),
            ("Principal_Agent_Moral_Hazard", "Agent insulated from downside risk takes excessive gambles with principal's capital", "Skin-in-the-game co-investment aligns agent caution with principal survival"),
            ("Credible_Deterrence_Commitment", "Automatic verified counter-measure deters aggressive encroachment before conflict starts", "Known hollow bluff with zero enforcement capability invites immediate aggression"),
            ("Balance_Of_Power_Coalition", "Three smaller states form defensive alliance to counterbalance aggressive hegemon", "Fragmented isolated defenders are defeated sequentially piecemeal"),
            ("Adverse_Selection_Lemons_Spiral", "When buyers cannot verify quality, dishonest sellers drive high-quality goods out of market", "Independent third-party warranty certification restores high-quality trade"),
            ("Checks_And_Balances_Veto_Gate", "Requiring independent judicial and legislative concurrence prevents unilateral abuse", "Concentrating purse, sword, and judgment in one unchecked actor enables tyranny"),
            ("BATNA_Outside_Option_Leverage", "Negotiator with strong walk-away alternative secures fair surplus split", "Desperate party with zero outside options is forced to accept subsistence terms"),
            ("Extortion_Appeasement_Ratchet", "Paying unverified blackmail without removing vulnerability triggers repeated demands", "Eliminating leverage and exposing extortionist terminates the extraction cycle"),
            ("Regulatory_Capture_Inversion", "Watchdog agency staffed by regulated monopoly's lobbyists suppresses new competitors", "Transparent conflict-of-interest recusal preserves neutral market enforcement"),
            ("Legitimacy_vs_Coercive_Exhaustion", "Rules aligned with mutual benefit achieve voluntary compliance at low enforcement cost", "Purely coercive extraction requires escalating surveillance until regime bankrupts"),
        ],
    },

    # ==================== TIER 3: GRADE 9 TO GRADE 12 (700 PoUs, Domains 14–27) ====================
    # --- Domains 14..19: Core High School Table (PoU_301 .. PoU_600, 300 PoUs) ---
    {
        "domain_id": "D14_FORMAL_LOGIC",
        "domain_label": "Formal Logic & Epistemic Fallacies",
        "grade_band": "G9-G12",
        "primary_grade": 9,
        "absorbing_sink": "A_LOGICAL_VALIDITY",
        "prereq_domains": ["D07_OBJECT_PERMANENCE", "D09_SIGNAL_INTEGRITY"],
        "sub_concepts_50": [
            ("Contrapositive_Equivalence", "If P implies Q (P -> Q), then not-Q strictly entails not-P (~Q -> ~P) with identical truth value", "Assuming ~P entails ~Q (denying the antecedent fallacy) when Q has independent causes"),
            ("Affirming_Consequent_Fallacy", "Observing consequent Q when P -> Q does not prove P because alternative sufficient causes R -> Q exist", "Deductively asserting P must be true solely because Q is observed"),
            ("Necessary_vs_Sufficient_Condition", "Necessary condition N must hold whenever target T holds (T -> N), but N alone does not guarantee T", "Treating a necessary precondition like oxygen as sufficient by itself for combustion without ignition"),
            ("Transitive_Closure_Chain", "In a transitive relation where A -> B and B -> C, the composite implication A -> C holds necessarily", "Asserting intransitivity when A > B and B > C in a strict total ordering"),
            ("Set_Inclusion_Exclusion_Principle", "Union cardinality |A U B| equals |A| + |B| - |A intersect B|, preventing double-counting of overlap", "Summing overlapping subset counts |A| + |B| directly without subtracting intersection |A intersect B|"),
            ("Modus_Tollens_Falsification", "A single verified counterexample where P holds and Q fails (~Q) definitively falsifies universal claim P -> Q", "Maintaining universal law P -> Q intact despite verified observation of P and ~Q"),
            ("De_Morgan_Dual_Negation", "Negating a conjunction ~(A and B) is logically equivalent to the disjunction of negations (~A or ~B)", "Distributing negation across conjunction as (~A and ~B) instead of flipping the connective"),
            ("Existential_Universal_Quantifier_Duality", "Refuting 'For all x, P(x)' requires exhibiting only a single witness x_0 where ~P(x_0) holds", "Demanding that ~P(x) hold for every element x in order to refute universal claim forall x P(x)"),
            ("Disjunctive_Syllogism_Elimination", "Given exclusive or inclusive disjunction (A or B) and verified negation ~A, alternative B must hold", "Concluding ~B from (A or B) and A when the disjunction is non-exclusive"),
            ("Circular_Petitio_Principii_Trap", "An argument whose premise already presupposes the truth of its conclusion provides zero independent epistemic proof", "Accepting a self-referential restatement of the conclusion as an independent deductive proof"),
        ],
    },
    {
        "domain_id": "D15_CHEMISTRY_PHASE",
        "domain_label": "Chemistry, Phase States & Reactions",
        "grade_band": "G9-G12",
        "primary_grade": 10,
        "absorbing_sink": "A_CHEMICAL_EQUILIBRIUM",
        "prereq_domains": ["D01_CONTAINMENT", "D05_FLUID_DISPLACEMENT", "D12_CONSERVATION_ENERGY"],
        "sub_concepts_50": [
            ("Acid_Base_Proton_Neutralization", "Stoichiometric reaction of strong acid H+ and strong base OH- yields neutral water H2O and dissolved salt", "Mixing equimolar strong acid and strong base expecting pH to become more extreme rather than neutralizing"),
            ("Endothermic_Exothermic_Enthalpy_Bound", "Exothermic bond formation releases net thermal energy to surroundings (dH < 0) whereas endothermic absorbs heat", "Expecting an endothermic dissolution reaction in an insulated beaker to spontaneously boil the solvent"),
            ("Solubility_Saturation_Precipitation", "Adding solute beyond the saturation equilibrium limit K_sp causes excess solute to precipitate as solid phase", "Assuming infinite solid salt dissolves into a fixed finite volume of cold water without precipitate"),
            ("Oxidation_Combustion_Triangle_Precondition", "Sustained combustion requires simultaneous presence of fuel, oxidizer (O2), and temperature above ignition threshold", "Attempting to burn hydrocarbon fuel inside an oxygen-free nitrogen or vacuum chamber"),
            ("Semi_Permeable_Osmotic_Gradient", "Water diffuses across a semi-permeable membrane from hypotonic low-solute to hypertonic high-solute concentration", "Net solvent water flowing spontaneously from concentrated brine into pure distilled water at atmospheric pressure"),
            ("Le_Chatelier_Equilibrium_Counter_Shift", "Perturbing a reversible chemical system at equilibrium shifts reaction quotient toward counteracting the applied stress", "Increasing reactant concentration at equilibrium and expecting product yield to decrease"),
            ("Catalyst_Activation_Energy_Lowering", "Catalyst lowers transition-state activation barrier E_a to accelerate forward and reverse rates without shifting dG", "Adding a passive catalyst expecting it to make an energetically forbidden reaction produce net free energy"),
            ("Ideal_Gas_Isochoric_Pressure_Law", "In a rigid constant-volume vessel, heating a fixed molar quantity of gas increases pressure proportionally to Kelvin T", "Heating a sealed rigid gas cylinder while assuming internal pressure drops to zero"),
            ("Galvanic_Redox_Electron_Transfer", "Spontaneous redox cell transfers electrons from lower reduction-potential anode to higher reduction-potential cathode", "Current flowing spontaneously without salt-bridge ion closure or with identical electrodes at equal concentration"),
            ("Colligative_Freezing_Point_Depression", "Dissolving non-volatile solute lowers solvent chemical potential, depressing freezing point and elevating boiling point", "Adding salt to icy road water expecting the freezing point of the brine to rise above 0 Celsius"),
        ],
    },
    {
        "domain_id": "D16_ELECTROMAGNETISM_CIRCUITS",
        "domain_label": "Electromagnetism, Fields & Circuits",
        "grade_band": "G9-G12",
        "primary_grade": 10,
        "absorbing_sink": "A_CIRCUIT_CLOSED",
        "prereq_domains": ["D04_RIGID_CONTACT", "D12_CONSERVATION_ENERGY"],
        "sub_concepts_50": [
            ("Closed_Loop_Current_Continuity", "Steady direct current requires a continuous unbroken conductive loop from source terminal back to return terminal", "Expecting steady bulb illumination when return wire is severed leaving an open-circuit air gap"),
            ("Short_Circuit_Zero_Resistance_Bypass", "Bridging a resistive load with a near-zero-resistance wire diverts current through the bypass and starves the load", "Placing a thick copper jumper across a lightbulb terminals and expecting the bulb to burn brighter"),
            ("Insulator_vs_Conductor_Band_Gating", "Metallic conductors with mobile valence electrons transmit current whereas wide-bandgap insulators block drift", "Inserting a dry rubber or glass rod in series with a low-voltage battery expecting full lamp current"),
            ("Magnetic_Dipole_Polarity_Interaction", "Like magnetic poles (N-N or S-S) exert mutual repulsive force while opposite poles (N-S) attract along field lines", "Bringing two North magnetic poles together expecting spontaneous attractive magnetic locking"),
            ("Faraday_Changing_Flux_Induction", "Electromotive force is induced in a conductive loop only when magnetic flux Phi_B through the loop changes over time", "Holding a stationary permanent magnet motionless inside a coil expecting continuous DC power generation"),
            ("Kirchhoff_Node_Current_Conservation", "Total electric current entering any circuit junction node equals total current exiting that node (sum I_in = sum I_out)", "Asserting that steady current vanishes inside a passive three-way wire solder joint"),
            ("Series_vs_Parallel_Resistance_Bounds", "Adding resistors in series increases total resistance R_eq = sum R_i whereas adding parallel branches decreases R_eq", "Connecting a second resistor in series with a fixed voltage source expecting total source current to increase"),
            ("Capacitor_DC_Steady_State_Block", "Once fully charged to source voltage V, an ideal capacitor blocks steady-state DC current and acts as an open switch", "Expecting continuous steady-state DC current to flow indefinitely through a fully charged series capacitor"),
            ("Inverse_Square_Coulomb_Field_Decay", "Electrostatic force between point charges scales inversely with squared separation distance F ~ 1 / r^2", "Doubling the separation between two point charges expecting electrostatic force to double"),
            ("Transformer_AC_Mutual_Inductance", "Step-up/step-down magnetic core transformer transfers power between coils only under alternating time-varying current", "Applying steady constant battery DC to primary transformer winding expecting continuous stepped-up secondary DC"),
        ],
    },
    {
        "domain_id": "D17_SYSTEMS_DYNAMICS",
        "domain_label": "Systems Dynamics & Feedback Loops",
        "grade_band": "G9-G12",
        "primary_grade": 11,
        "absorbing_sink": "A_SYSTEM_HOMEOSTasis",
        "prereq_domains": ["D10_RECIPROCAL_DEBT", "D12_CONSERVATION_ENERGY"],
        "sub_concepts_50": [
            ("Runaway_Positive_Feedback_Blowup", "When state output amplifies its own growth rate (dx/dt = +k x), system trajectory diverges exponentially until resource collapse", "Expecting an unamped positive-gain acoustic or thermal loop to self-stabilize without saturation bounds"),
            ("Negative_Feedback_Homeostatic_Regulation", "Corrective action proportional to error (setpoint - state) drives system back toward stable equilibrium attractor", "Inverting controller sign from negative to positive feedback and expecting stable thermostat regulation"),
            ("Bottleneck_Throughput_Amdahl_Saturation", "End-to-end pipeline throughput is strictly bounded by the minimum capacity of its narrowest serial bottleneck stage", "Doubling capacity of a non-bottleneck upstream stage expecting total serial pipeline throughput to double"),
            ("Predator_Prey_Lotka_Volterra_Oscillation", "Coupled consumer-resource populations exhibit phase-shifted cyclical oscillations when predator growth lags prey abundance", "Eliminating all predators in a bounded habitat and expecting prey population to remain constant without overshoot"),
            ("Delayed_Negative_Feedback_Overshoot", "Long transport or sensing delay tau in a high-gain negative feedback loop induces limit-cycle oscillation and hunting", "Applying massive instant corrective action across a long delay line expecting zero overshoot"),
            ("Logistic_Carrying_Capacity_Ceiling", "Resource-bounded growth decelerates as population N approaches carrying capacity K according to dN/dt = r N (1 - N/K)", "Extrapolating early exponential growth indefinitely inside a finite closed ecological tank"),
            ("Little_Law_Queue_Divergence", "When arrival rate lambda exceeds service rate mu (rho = lambda/mu >= 1), queue length and wait time grow without bound", "Operating a server at 105% arrival-to-capacity ratio expecting steady finite queue latency"),
            ("Cascading_Load_Redistribution_Failure", "When one overloaded node trips and sheds load onto neighbors near capacity, secondary trips trigger domino collapse", "Assuming failure of a heavily loaded bridge girder reduces stress on adjacent coupled girders"),
            ("Bistable_Hysteresis_Tipping_Point", "Once state crosses a nonlinear fold bifurcation threshold, reversing the small perturbation does not restore prior state", "Expecting a capsized vessel past its vanishing angle of stability to right itself without external torque"),
            ("Buffer_Stock_Shock_Attenuation", "An intermediate inventory or reservoir buffer decouples transient upstream supply variance from downstream consumption", "Zero-buffer tight coupling where any millisecond upstream hiccup halts the entire downstream assembly line"),
        ],
    },
    {
        "domain_id": "D18_PROBABILITY_INFORMATION",
        "domain_label": "Probability, Base Rates & Information",
        "grade_band": "G9-G12",
        "primary_grade": 11,
        "absorbing_sink": "A_BAYESIAN_POSTERIOR",
        "prereq_domains": ["D09_SIGNAL_INTEGRITY", "D14_FORMAL_LOGIC"],
        "sub_concepts_50": [
            ("Base_Rate_Bayes_Prior_Dominance", "When prevalence P(D) is ultra-rare (0.001), a 95%-accurate test positive still yields low posterior P(D|+) due to false positives", "Concluding P(Disease|+) = 95% by ignoring the 0.1% base rate (classic Kahneman-Tversky base-rate neglect)"),
            ("Survivorship_Selection_Bias", "Analyzing only visible surviving units while omitting destroyed/failed units systematically distorts failure-mode inference", "Armoring the fuselage areas where returning bombers have bullet holes instead of the unhit engines of lost planes"),
            ("Simpson_Aggregation_Paradox", "A trend positive within every subgroup can reverse direction when subgroups are pooled due to unequal confounding weights", "Assuming aggregate win-rate superiority implies superiority within every underlying difficulty stratum"),
            ("Regression_To_The_Mean", "Extreme outlier measurements containing high random noise are statistically followed by observations closer to the true mean", "Attributing natural post-outlier regression toward the mean to an ineffective superstition or punishment"),
            ("Gambler_Fallacy_Memoryless_Independence", "In independent identically distributed coin flips, ten consecutive heads leave the eleventh flip probability at exactly 0.50", "Betting that tails is 'due' on a fair coin after a streak of heads"),
            ("Conjunction_Probability_Bound", "The joint probability of two events P(A and B) can never exceed the marginal probability of either constituent event P(A)", "Judging 'Linda is a bank teller AND feminist activist' as more probable than 'Linda is a bank teller'"),
            ("Law_Of_Large_Numbers_Sample_Variance", "Small sample sizes exhibit wide variance around the mean whereas large sample averages converge tightly to expected value", "Expecting a 5-trial sample to exhibit the exact same low variance as a 10,000-trial clinical study"),
            ("Berkson_Hospital_Collider_Paradox", "Conditioning on admission (caused by either trait X or trait Y) induces a spurious negative correlation between independent X and Y", "Inferring that one disease protects against another solely from an inpatient hospital sample"),
            ("Monty_Hall_Conditional_Door_Filter", "Host who knows prize location and opens a losing door concentrates 2/3 posterior probability onto the remaining unchosen door", "Assuming switching doors yields only 50/50 odds by ignoring the host's non-random filtering constraint"),
            ("Shannon_Channel_Capacity_Entropy_Limit", "Error-free information transmission rate R cannot exceed channel capacity C = B log2(1 + S/N) in presence of thermal noise", "Claiming lossless transmission at rate R > C across a noisy band-limited channel without error floor"),
        ],
    },
    {
        "domain_id": "D19_MACRO_INCENTIVES_LAW",
        "domain_label": "Macro-Incentives, Mechanism Design & Law",
        "grade_band": "G9-G12",
        "primary_grade": 12,
        "absorbing_sink": "A_INCENTIVE_COMPATIBLE",
        "prereq_domains": ["D10_RECIPROCAL_DEBT", "D13_POWER_DYNAMICS", "D18_PROBABILITY_INFORMATION"],
        "sub_concepts_50": [
            ("Moral_Hazard_Insulated_Downside", "Insulating an decision-maker from downside losses while letting them keep upside gains induces excessive tail-risk gambling", "Expecting zero-deductible full bailout guarantees to increase prudent risk management"),
            ("Goodhart_Law_Metric_Gaming", "When a proxy measure becomes a high-stakes reward target, agents optimize the proxy while severing its link to the true goal", "Rewarding programmers strictly by lines of code written and expecting compact maintainable software"),
            ("Cobra_Effect_Perverse_Bounty", "Offering a bounty per dead pest above breeding cost incentivizes agents to farm the pest rather than eradicate it", "Paying a cash bounty exceeding breeding cost and expecting total pest population to fall"),
            ("Adverse_Selection_Asymmetric_Pool", "Charging uniform average insurance premiums when individuals privately know their risk drives low-risk exit and pool collapse", "Raising uniform unscreened premiums expecting healthier low-risk participants to enter the pool"),
            ("Principal_Agent_Fiduciary_Alignment", "Delayed clawback-enabled equity vesting aligns manager decisions with long-term enterprise survival over short-term extraction", "Rewarding executives solely on quarterly gross revenue volume regardless of bad-debt defaults"),
            ("Vickrey_Second_Price_Truth_Telling", "In a sealed-bid second-price auction, bidding one's true private valuation is a weakly dominant strategy", "Shading one's bid below true value in a second-price auction expecting higher utility when winning"),
            ("Tragedy_Of_Unpriced_Negative_Externality", "When polluters do not pay for downstream social damage, private marginal cost understates social cost and causes overproduction", "Expecting unpriced carbon or chemical discharge to self-limit to socially optimal levels without liability"),
            ("Time_Inconsistency_Odysseus_Commitment", "Binding pre-commitment device prevents future short-sighted self from revoking optimal long-term plan under temptation", "Relying on non-binding verbal promises when immediate defection temptation exceeds future penalty"),
            ("Coase_Transaction_Cost_Barrier", "When multi-party bargaining and verification costs exceed cooperative surplus, efficient private reallocation fails to occur", "Assuming ten thousand dispersed residents can negotiate a zero-cost unanimous contract without coordination overhead"),
            ("Hold_Up_Specific_Asset_Underinvestment", "When one party must sink irreversible relationship-specific capital without contract protection, fear of ex-post hold-up blocks investment", "Investing 100% of capital into a single buyer's custom plant with zero long-term contract or outside use"),
        ],
    },

    # --- Domains 20..27: Extended High School Capstone (PoU_601 .. PoU_1000, 400 PoUs) ---
    {
        "domain_id": "D20_WAVE_OPTICS_RESONANCE",
        "domain_label": "Wave Mechanics, Optics & Resonance",
        "grade_band": "G9-G12",
        "primary_grade": 9,
        "absorbing_sink": "A_WAVE_INTERFERENCE_LOCKED",
        "prereq_domains": ["D03_GRAVITY_FALLING", "D12_CONSERVATION_ENERGY"],
        "sub_concepts_50": [
            ("Destructive_Phase_Interference", "Two coherent waves of equal amplitude meeting 180 degrees out of phase cancel to zero net displacement at the node", "Summing two anti-phase coherent waves expecting amplitude to double everywhere"),
            ("Constructive_Crest_Superposition", "Coherent waves arriving in phase (delta phi = 2 pi n) superpose to double amplitude and quadruple intensity", "Expecting two in-phase coherent wave crests to cancel each other out"),
            ("Snell_Refraction_Index_Bending", "Light entering a higher-refractive-index medium (n2 > n1) slows down and bends toward the surface normal", "Light ray entering dense glass from air and bending away from the normal toward the surface"),
            ("Total_Internal_Reflection_Critical_Angle", "Light traveling from high-n core to low-n cladding above the critical angle reflects 100% internally without escaping", "Expecting total internal reflection when light travels from low-index air into high-index water"),
            ("Doppler_Relative_Frequency_Shift", "Wave source approaching an observer compresses wavelength and shifts observed frequency upward", "Siren racing rapidly toward a stationary listener producing a lower-pitched frequency than at rest"),
            ("Resonant_Natural_Frequency_Amplification", "Periodic driving force matching a system's natural eigenfrequency transfers cumulative energy and grows oscillation amplitude", "Driving a high-Q oscillator far off-resonance and expecting maximum resonant amplitude buildup"),
            ("Diffraction_Aperture_Wavelength_Scaling", "Wave passing through a slit comparable to its wavelength spreads out into a wide diffraction pattern", "High-frequency millimeter beam passing through a wide ten-meter doorway and bending 90 degrees around corners"),
            ("Standing_Wave_Boundary_Quantization", "String fixed at both ends of length L supports only discrete harmonic wavelengths lambda_n = 2L / n with nodes at boundaries", "Sustaining a standing wave with maximum displacement antinodes at rigid clamped endpoints"),
            ("Polarization_Crossed_Filter_Extinction", "Passing unpolarized light through two orthogonal linear polarizers (90 degrees apart) blocks transmission to zero", "Rotating a second linear polarizer perpendicular to the first and expecting 100% light transmission"),
            ("Acoustic_Vacuum_Propagation_Impossibility", "Mechanical sound waves require a compressible material medium and cannot propagate across a hard vacuum", "Expecting an explosion in interplanetary vacuum to transmit loud acoustic pressure waves through empty space"),
        ],
    },
    {
        "domain_id": "D21_CELLULAR_METABOLIC_BIOLOGY",
        "domain_label": "Cellular Homeostasis, Genetics & Metabolism",
        "grade_band": "G9-G12",
        "primary_grade": 9,
        "absorbing_sink": "A_BIOLOGICAL_HOMEOSTASIS",
        "prereq_domains": ["D08_PRIMITIVE_AGENCY", "D15_CHEMISTRY_PHASE"],
        "sub_concepts_50": [
            ("Enzyme_Thermal_Denaturation", "Heating a protein enzyme far above its thermal stability limit unfolds its 3D active site and permanently halts catalysis", "Boiling a delicate mammalian enzyme at 100C and expecting catalytic reaction rate to keep doubling"),
            ("ATP_Endergonic_Metabolic_Coupling", "Thermodynamically unfavorable biosynthetic reactions proceed in cells only when coupled to exergonic ATP hydrolysis", "Expecting active ion pumping against a steep electrochemical gradient to continue when cellular ATP is zero"),
            ("Mendelian_Recessive_Homozygous_Expression", "A recessive phenotype manifests only when an diploid organism inherits two recessive alleles (aa) with zero dominant allele (A)", "Crossing two homozygous recessive (aa x aa) parents and expecting 75% dominant (A_) offspring without mutation"),
            ("Natural_Selection_Heritable_Differential", "Applying lethal antibiotic pressure eliminates susceptible cells and selects for pre-existing heritable resistant mutants", "Sub-lethal erratic antibiotic dosing eradicating resistant strains without selecting for survival"),
            ("Liebig_Law_Of_The_Minimum", "Biological growth rate is controlled not by total abundant resources, but by the single scarcest limiting essential nutrient", "Adding massive excess carbon when nitrogen is completely zero and expecting proportional biomass growth"),
            ("Cell_Surface_To_Volume_Scaling_Limit", "As cell radius r grows, volume (r^3) outpaces membrane surface area (r^2), starving the core of diffusive transport", "Scaling a single unvascularized spherical cell to basketball size expecting simple diffusion to oxygenate the center"),
            ("Semi_Conservative_DNA_Template_Fidelity", "Complementary base pairing (A-T, G-C) during replication preserves genetic sequence information across cell divisions", "Replicating DNA without template strand pairing and expecting identical protein coding sequence"),
            ("Allosteric_Feedback_Pathway_Inhibition", "Accumulation of an metabolic pathway's end-product binds the first enzyme's allosteric site to throttle overproduction", "End-product inhibition accelerating the first committed step when product concentration is already toxic"),
            ("Competitive_Receptor_Antagonist_Blockade", "A competitive antagonist occupying receptor binding sites without activating signaling blocks agonist response until displaced", "Adding a pure receptor blocker in absence of agonist and expecting full agonist downstream activation"),
            ("Trophic_Pyramid_10_Percent_Energy_Loss", "Because ~90% of metabolic energy dissipates as heat at each trophic transfer, apex predator biomass is a tiny fraction of primary producers", "Supporting a closed ecosystem where obligate carnivore biomass exceeds total photosynthetic plant biomass"),
        ],
    },
    {
        "domain_id": "D22_CONTINUUM_FLUID_STRUCTURAL",
        "domain_label": "Continuum Fluid Dynamics & Structural Buckling",
        "grade_band": "G9-G12",
        "primary_grade": 10,
        "absorbing_sink": "A_STRUCTURAL_INTEGRITY",
        "prereq_domains": ["D02_SUPPORT_SURFACES", "D05_FLUID_DISPLACEMENT", "D12_CONSERVATION_ENERGY"],
        "sub_concepts_50": [
            ("Bernoulli_Venturi_Velocity_Pressure_Tradeoff", "In steady incompressible inviscid pipe flow, narrowing cross-sectional area accelerates fluid velocity and drops static pressure", "Fluid speeding up through a narrow Venturi constriction while simultaneously increasing static wall pressure"),
            ("Euler_Slender_Column_Buckling", "A long slender column under axial compression buckles laterally at critical load P_cr ~ E I / L^2 far below compressive crushing yield", "Doubling the unbraced length L of a thin column and expecting its axial buckling load capacity to quadruple"),
            ("Hydrostatic_Depth_Pressure_Independence", "Fluid pressure at depth h (P = P_0 + rho g h) depends strictly on vertical depth and fluid density, not vessel width", "Assuming a wide shallow lake exerts greater bottom pressure at 1m depth than a narrow vertical tube at 10m depth"),
            ("Tensile_Yield_vs_Brittle_Cleavage_Fracture", "Brittle materials like untempered glass fracture catastrophically under tensile stress at surface micro-cracks without plastic yield", "Subjecting a notched brittle ceramic rod to high bending tension expecting ductile 200% elongation"),
            ("Pascal_Confined_Hydraulic_Multiplication", "Pressure applied to a confined incompressible fluid transmits undiminished to multiply force on a larger-area output piston (F2 = F1 * A2/A1)", "Using a hydraulic jack to multiply both force AND stroke distance simultaneously in violation of work conservation"),
            ("Stress_Concentration_Sharp_Notch_Amplification", "Sharp re-entrant corners and cracks concentrate local stress far above nominal cross-sectional stress, initiating fracture", "Cutting a razor-sharp V-notch into a loaded tension bar expecting fatigue life to increase"),
            ("Beam_Moment_Of_Inertia_Depth_Cubed", "Bending stiffness of a rectangular beam scales with width times height cubed (I = b h^3 / 12), making vertical orientation far stiffer", "Laying a wooden floor joist flat on its thin side expecting less mid-span sag than standing it vertically on edge"),
            ("Thermal_Expansion_Constrained_Buckling", "Heating a steel rail clamped rigidly at both ends without expansion joints generates massive compressive thermal stress and track buckling", "Welding miles of continuous rail with zero expansion allowance across a 60C temperature swing expecting zero thermal stress"),
            ("Cavitation_Vapor_Pressure_Collapse", "When local fluid pressure drops below vapor pressure (e.g., at high-speed propeller tips), vapor bubbles form and implode destructively", "Spinning a marine pump far past cavitation threshold expecting smooth vibration-free laminar pumping"),
            ("Reynolds_Laminar_To_Turbulent_Transition", "When inertial forces dominate viscous damping above critical Reynolds number Re_c, smooth laminar pipe flow transitions to chaotic turbulence", "Increasing fluid velocity tenfold in a rough pipe expecting drag coefficient to remain strictly laminar"),
        ],
    },
    {
        "domain_id": "D23_ALGORITHMIC_COMPUTABILITY",
        "domain_label": "Algorithmic Complexity, State & Computability",
        "grade_band": "G9-G12",
        "primary_grade": 10,
        "absorbing_sink": "A_COMPUTATION_TERMINATED",
        "prereq_domains": ["D14_FORMAL_LOGIC", "D17_SYSTEMS_DYNAMICS"],
        "sub_concepts_50": [
            ("Recursive_Base_Case_Termination", "A recursive procedure terminates in finite steps only if every execution branch monotonically approaches a reachable base case", "Invoking a recursive function with non-decreasing argument and no base case expecting finite return"),
            ("Coffman_Circular_Wait_Deadlock", "When two threads hold exclusive non-preemptible locks A and B while each waits synchronously for the other's lock, execution freezes permanently", "Acquiring shared mutexes in opposite orders without timeout and expecting guaranteed deadlock-free progress"),
            ("Pigeonhole_Collision_Necessity", "Mapping N + 1 distinct items into N discrete buckets guarantees that at least one bucket contains two or more items", "Hashing 300 distinct keys into a 256-slot table and claiming zero hash collisions are possible for all inputs"),
            ("Exponential_Combinatorial_Explosion", "Brute-forcing an unpruned search tree of branching factor b and depth d requires b^d operations, becoming intractable at large d", "Scaling an O(2^N) exhaustive subset search from N=10 to N=500 expecting runtime to merely grow linearly"),
            ("Non_Commutative_State_Mutation", "When operations mutate shared state (e.g., x = x + 1 vs x = x * 2), reversing execution order yields divergent final states", "Reordering non-commutative bank balance debit and percentage fee operations expecting identical final balances"),
            ("Race_Condition_Unsynchronized_Read_Modify_Write", "Concurrent unsynchronized read-modify-write increments on a shared counter lose updates when interleaving overwrites prior writes", "Running 64 parallel threads incrementing an unguarded shared integer without atomic locks expecting exact sum"),
            ("Comparison_Sort_Information_Theoretic_Bound", "Any deterministic comparison-based sorting algorithm requires at least Omega(N log N) comparisons in the worst case to distinguish N! permutations", "Claiming a pure comparison-only sort orders arbitrary N elements in O(N) comparisons without radix/bucket assumptions"),
            ("Idempotence_Safe_Retry_Invariant", "An idempotent operation f(f(x)) = f(x) can be safely retried after network timeout without duplicating state transitions", "Retrying a non-idempotent 'deduct $100' message five times without deduplication ID expecting only a single deduction"),
            ("Halting_Undecidability_Self_Reference", "No universal static analyzer can decide in finite time for every arbitrary program-input pair whether execution halts or loops forever", "Constructing a total verifier that decides halting for all Turing machines including its own diagonalized negation"),
            ("Cache_Locality_Working_Set_Thrashing", "When active working-set memory exceeds fast cache capacity under random access, continuous evictions degrade throughput to slow backing store speed", "Randomly striding across a 64GB array inside a 32MB cache expecting L1 cache hit latency on every read"),
        ],
    },
    {
        "domain_id": "D24_CAUSAL_INFERENCE_CONFUNDING",
        "domain_label": "Causal Inference, Confounding & Counterfactuals",
        "grade_band": "G9-G12",
        "primary_grade": 11,
        "absorbing_sink": "A_CAUSAL_DAG_IDENTIFIED",
        "prereq_domains": ["D14_FORMAL_LOGIC", "D18_PROBABILITY_INFORMATION"],
        "sub_concepts_50": [
            ("Common_Cause_Confounding_Fork", "When hidden confounder Z causes both X and Y (X <- Z -> Y), X and Y correlate strongly even when X has zero causal effect on Y", "Forbidding ice cream sales to stop drownings because both rise together during hot summer weather (Z = temperature)"),
            ("Intervention_do_Calculus_vs_Observation", "Actively intervening do(X = x) severs incoming arrows into X, so P(Y | do(X)) differs from passive observation P(Y | X) under confounding", "Manually forcing a barometer needle upward expecting the weather outside to turn sunny"),
            ("Collider_Stratification_Conditioning_Bias", "Conditioning on a common effect C of two independent causes (A -> C <- B) induces a spurious correlation between A and B", "Concluding that talent and physical attractiveness are negatively correlated in the general public by sampling only famous actors"),
            ("Reverse_Causality_Direction_Trap", "Observing correlation between X and Y fails to establish X -> Y when outcome Y actually drives exposure X (Y -> X)", "Concluding that carrying medical inhalers causes asthma rather than asthma causing patients to carry inhalers"),
            ("Mediator_Blocking_Direct_Effect_Mistake", "Controlling for an intermediate mediator M on the causal chain X -> M -> Y blocks the true total causal effect of X on Y", "Adjusting for blood pressure when testing whether a blood-pressure drug reduces stroke risk and concluding the drug does nothing"),
            ("Instrumental_Variable_Exogenous_Isolation", "A valid instrument Z that affects treatment X (Z -> X) and affects outcome Y only through X isolates the true causal effect in presence of unobserved confounders", "Using a variable directly correlated with the unobserved confounder as an instrumental variable"),
            ("Counterfactual_Baseline_Difference_In_Differences", "True treatment effect equals observed post-treatment outcome minus the counterfactual trajectory estimated from a parallel control group", "Attributing natural seasonal recovery in an untreated cold to a placebo taken on day 5 without a control group"),
            ("Placebo_Nocebo_Blinding_Control", "When subjective outcome reporting is influenced by expectation, only double-blind randomized assignment separates biochemical effect from belief", "Comparing an unblinded enthusiastic treatment group against an unblinded disappointed waitlist for subjective pain scores"),
            ("Good_Control_Backdoor_Criterion", "Blocking all backdoor paths between treatment X and outcome Y without conditioning on descendants of X identifies the causal effect", "Controlling for post-treatment downstream outcomes and inducing post-treatment selection bias"),
            ("Ecological_Fallacy_Group_To_Individual", "Aggregate group-level correlation between average income and average voting does not imply the same sign correlation at the individual level", "Inferring individual causal behavior solely from country-level aggregate averages without individual-level data"),
        ],
    },
    {
        "domain_id": "D25_CRYPTOGRAPHIC_INFO_SECURITY",
        "domain_label": "Information Asymmetry, Zero-Knowledge & Security",
        "grade_band": "G9-G12",
        "primary_grade": 11,
        "absorbing_sink": "A_SECURITY_BOUNDARY_VERIFIED",
        "prereq_domains": ["D09_SIGNAL_INTEGRITY", "D23_ALGORITHMIC_COMPUTABILITY"],
        "sub_concepts_50": [
            ("One_Way_Trapdoor_Asymmetry", "Computing y = f(x) is fast in polynomial time, whereas inverting x from y without the private trapdoor key is computationally infeasible", "Assuming that knowing a public verification key allows instant algebraic recovery of the private signing key"),
            ("Replay_Attack_Nonce_Freshness", "Without a unique cryptographic nonce or monotonic timestamp, an eavesdropper can record and replay a valid signed packet to repeat an action", "Accepting identical static signed payment messages repeatedly without checking sequence number or nonce freshness"),
            ("Man_In_The_Middle_Unauthenticated_Key_Exchange", "Diffie-Hellman key exchange without identity authentication allows an active interceptor to establish separate keys with both endpoints undetected", "Running unauthenticated key agreement over an untrusted network and assuming immunity to active interception"),
            ("Byzantine_Fault_Tolerance_Quorum_Bound", "Resolving consensus under arbitrary malicious equivocation requires at least N >= 3f + 1 total nodes to tolerate f Byzantine traitors", "Attempting to guarantee asynchronous Byzantine agreement with only 3 total nodes when 1 node is maliciously equivocating"),
            ("Zero_Knowledge_Proof_Soundness_Completeness", "A prover convinces a verifier that statement S is true with high probability while revealing zero bits of information about the secret witness w", "Verifying possession of a secret password by transmitting the plaintext password over an unencrypted broadcast channel"),
            ("Principle_Of_Least_Privilege_Blast_Radius", "Restricting each module to the minimal permissions required for its task contains the damage of a compromised component", "Running a public-facing web parser with root kernel privileges and expecting a buffer overflow to remain isolated"),
            ("Kerckhoffs_Principle_Key_Secrecy", "System security must depend strictly on the secrecy of the cryptographic key, never on the assumed obscurity of the algorithm design", "Hardcoding a secret proprietary XOR cipher without per-user keys and expecting permanent immunity to reverse engineering"),
            ("Time_Of_Check_To_Time_Of_Use_TOCTOU_Race", "If a mutable resource is modified between permission verification (check) and execution (use), an attacker can swap a safe file for a privileged target", "Checking file ownership on a mutable symlink path and opening the path milliseconds later without atomic file descriptor locking"),
            ("Cryptographic_Avalanche_Diffusion", "Flipping a single input bit in a secure cryptographic hash function flips ~50% of output bits unpredictably, preventing local gradient search", "Using a linear checksum where small changes in plaintext produce small predictable changes in the digest"),
            ("Defense_In_Depth_Independent_Layers", "Stacking orthogonal security controls (authentication + encryption + sandboxing) requires an attacker to breach every independent barrier simultaneously", "Relying on a single perimeter firewall with zero internal authentication so a single phished credential compromises the entire vault"),
        ],
    },
    {
        "domain_id": "D26_RELATIVISTIC_QUANTUM_LIMITS",
        "domain_label": "Conservation Symmetries, Relativistic & Quantum Bounds",
        "grade_band": "G9-G12",
        "primary_grade": 12,
        "absorbing_sink": "A_PHYSICAL_LIMIT_CONSERVED",
        "prereq_domains": ["D12_CONSERVATION_ENERGY", "D16_ELECTROMAGNETISM_CIRCUITS", "D20_WAVE_OPTICS_RESONANCE"],
        "sub_concepts_50": [
            ("Light_Cone_Causal_Speed_Limit", "No causal signal, mass, or usable information can propagate faster than vacuum light speed c, preserving causal ordering across frames", "Using quantum entanglement correlations alone without a classical light-speed channel to transmit instantaneous faster-than-light morse code"),
            ("Photoelectric_Frequency_Work_Function_Threshold", "Ejecting electrons from a metal surface requires photon frequency nu >= W / h; increasing intensity of low-frequency red light ejects zero electrons", "Shining a blindingly bright beam of sub-threshold infrared light on potassium expecting high-energy photoelectrons"),
            ("Heisenberg_Conjugate_Measurement_Uncertainty", "Simultaneous precision of conjugate variables (position dx and momentum dp) is fundamentally bounded by dx * dp >= hbar / 2", "Measuring a subatomic particle's exact position with zero wavelength perturbation while leaving its momentum completely undisturbed"),
            ("Noether_Continuous_Symmetry_Conservation", "Every continuous differentiable symmetry of a physical action (time, space, rotation) enforces a strict conservation law (energy, momentum, angular momentum)", "Claiming a closed isolated time-translation-invariant physical system can spontaneously create net energy"),
            ("Pauli_Exclusion_Fermion_Degeneracy", "No two identical half-integer-spin fermions (electrons) can occupy the exact same quantum state simultaneously, stabilizing atomic shells", "Packing all 26 electrons of an iron atom into the lowest 1s ground orbital with identical spin"),
            ("Relativistic_Mass_Energy_Equivalence", "Nuclear fission or fusion binding-energy release dE corresponds to a measurable rest-mass defect dm = dE / c^2 conserved across the reaction", "Expecting the fused helium nucleus to have the exact same rest mass as its four separate constituent nucleons despite releasing gamma energy"),
            ("Blackbody_Ultraviolet_Quantization", "Thermal radiation spectrum peaks at wavelength inversely proportional to temperature (Wien's law) and remains finite due to discrete photon quanta", "Applying classical equipartition to cavity modes and expecting a room-temperature oven to emit infinite ultraviolet power"),
            ("Quantum_Tunneling_Exponential_Barrier_Decay", "Wavefunction transmission probability through a classically forbidden potential barrier decays exponentially with barrier width and square root of barrier height", "Expecting macroscopic bowling balls to tunnel with 50% probability through a solid concrete wall"),
            ("Second_Law_Carnot_Efficiency_Ceiling", "No heat engine operating between hot reservoir T_H and cold reservoir T_C can exceed Carnot efficiency eta_max = 1 - T_C / T_H", "Building a steam turbine between 600K and 300K and claiming 90% thermal-to-mechanical conversion efficiency"),
            ("Radioactive_Exponential_Half_Life_Decay", "Each unstable nucleus decays as a memoryless Poisson process, reducing remaining undecayed population by half every half-life T_1/2", "Assuming an individual surviving carbon-14 atom after 5,730 years is 'aged' and guaranteed to decay in the next second"),
        ],
    },
    {
        "domain_id": "D27_EPISTEMIC_GAME_SOCIAL_CHOICE",
        "domain_label": "Social Choice, Voting Paradoxes & Multi-Agent Alignment",
        "grade_band": "G9-G12",
        "primary_grade": 12,
        "absorbing_sink": "A_COLLECTIVE_EQUILIBRIUM",
        "prereq_domains": ["D10_RECIPROCAL_DEBT", "D14_FORMAL_LOGIC", "D19_MACRO_INCENTIVES_LAW"],
        "sub_concepts_50": [
            ("Condorcet_Cyclic_Majority_Paradox", "Even when every individual voter has strictly transitive preferences (A > B > C), pairwise majority voting can cycle (A beats B, B beats C, C beats A)", "Assuming transitive individual rankings always guarantee a transitive non-cyclical majority winner across three or more options"),
            ("Arrow_Impossibility_Aggregation_Tradeoff", "No ranked voting rule for >=3 alternatives can simultaneously satisfy unrestricted domain, non-dictatorship, Pareto efficiency, and independence of irrelevant alternatives", "Designing a ranked-choice rule for 4 candidates and claiming complete immunity to spoiler candidates (IIA) without dictatorship"),
            ("Winner_Curse_Common_Value_Auction", "In a common-value auction with noisy value estimates, the highest bidder systematically overestimates true value unless they shade bids downward for selection bias", "Bidding one's raw optimistic noisy estimate in a 50-bidder oil-lease auction and expecting positive average profit"),
            ("Abilene_Pluralistic_Ignorance_Cascade", "Group members privately opposing a bad plan publicly endorse it out of false belief that everyone else wants it, driving collective self-harm", "Interpreting silent conformist nod-along in an intimidated committee as independent unanimous enthusiasm"),
            ("Braess_Network_Routing_Paradox", "Adding a fast zero-cost shortcut link to a congested selfish-routing network can shift Nash equilibrium and increase travel time for every driver", "Assuming that adding road capacity under selfish unpriced routing must mathematically reduce or preserve equilibrium latency"),
            ("Schelling_Focal_Point_Salience", "In pure coordination games without communication, agents converge above chance by selecting the uniquely salient focal option", "Treating all mathematically symmetric labels as equally likely to be chosen by coordinating human agents"),
            ("Gibbard_Satterthwaite_Strategic_Voting", "Any non-dictatorial deterministic voting rule over three or more possible outcomes is susceptible to tactical misrepresentation of preferences", "Expecting plurality first-past-the-post voting with three viable candidates to never incentivize strategic compromise voting"),
            ("Information_Cascade_Herding_Fragility", "When sequential decision-makers observe prior public actions but not private signals, rational herding on early noisy actions discards all subsequent private information", "Treating a 1,000-person sequential bandwagon cascade as 1,000 independent verifications of quality"),
            ("Divide_And_Choose_Envy_Free_Partition", "When Party A cuts a cake into two pieces and Party B chooses first, Party A is incentivized to cut 50/50, guaranteeing an envy-free split", "Letting the cutter also pick their preferred piece first and expecting an equitable 50/50 division"),
            ("Backward_Induction_Centipede_Unraveling", "In a finite-horizon sequential trust game with known terminal round, rational defection at step T unravels cooperation backward to step 1 unless reputation or uncertainty exists", "Announcing an exact final termination date for a credit relationship and expecting repayment compliance on the final day without collateral"),
        ],
    },
]

# Contextual modifiers for Tier 2 (Grades 4..8: 10 sub-concepts x 5 grade levels = 50 PoUs per domain)
GRADE_CONTEXT_MODIFIERS: dict[int, tuple[str, str]] = {
    4: ("Elementary Peer Group", "in a classroom or playground resource-sharing scenario"),
    5: ("Ecological & Pack System", "in a multi-species foraging and habitat ecosystem"),
    6: ("Civic & Guild Community", "in a town infrastructure, guild trade, or municipal warning network"),
    7: ("Distributed Engineering & Market", "in a distributed sensor grid, supply chain, or clearinghouse"),
    8: ("Macro-Institutional & Strategic", "in a sovereign treaty, thermodynamic plant, or adversarial protocol"),
}

# Analytical lenses for Tier 3 (Grades 9..12: 10 sub-concepts x 5 structural lenses = 50 PoUs per domain)
HIGH_SCHOOL_ANALYTICAL_LENSES: list[tuple[str, str, int]] = [
    ("Foundational_Axiom", "First-Principles Causal Formulation", 0),
    ("Boundary_Precondition", "Necessary Precondition & Threshold Audit", 0),
    ("Quantitative_Conservation", "Conservation & Proportionality Bound", 0),
    ("Adversarial_Counterfactual", "Counter-Intuitive Trap & Perturbation Defense", 0),
    ("Multi_System_Coupling", "Coupled Second-Order System Interaction", 0),
]


def build_pou_taxonomy(num_pous: int = 1000) -> list[PoUConceptSpec]:
    """Construct the deterministic Developmental PoU Taxonomy for `num_pous` in {300, 600, 1000}:
    - PoU_001 .. PoU_050  (50 PoUs) : Tier 1 — Pre-K to Grade 3 Physical Foundations (Domains 1–8)
    - PoU_051 .. PoU_300  (250 PoUs): Tier 2 — Grade 4 to Grade 8 Social, Thermodynamic & Causal Mechanics (Domains 9–13)
    - PoU_301 .. PoU_600  (300 PoUs): Tier 3A — Grade 9 to Grade 12 Core High School Curriculum (Domains 14–19)
    - PoU_601 .. PoU_1000 (400 PoUs): Tier 3B — Grade 9 to Grade 12 Extended High School Capstone (Domains 20–27)
    """
    if num_pous not in (300, 600, 1000):
        raise ValueError(f"num_pous must be 300, 600, or 1000; got {num_pous}")

    specs: list[PoUConceptSpec] = []
    domain_to_indices: dict[str, list[int]] = {}

    # 1. Build Tier 1: Pre-K to Grade 3 (50 PoUs across 8 Physical Foundation domains)
    for dom in DOMAIN_BLUEPRINTS[:8]:
        d_id = dom["domain_id"]
        domain_to_indices[d_id] = []
        prereq_indices: list[int] = []
        for p_dom in dom["prereq_domains"]:
            prereq_indices.extend(domain_to_indices.get(p_dom, [])[:2])

        grades = dom["grades"]
        for c_idx, (c_name, inv_text, break_text) in enumerate(dom["concepts"]):
            idx = len(specs)
            pou_id = f"PoU_{idx + 1:03d}"
            g_lvl = grades[c_idx % len(grades)]
            spec = PoUConceptSpec(
                pou_id=pou_id,
                index=idx,
                grade_band="PreK-G3",
                grade_level=g_lvl,
                domain_id=d_id,
                domain_label=dom["domain_label"],
                concept_name=f"{pou_id}_{c_name}",
                target_invariant=inv_text,
                absorbing_sink=dom["absorbing_sink"],
                counterfactual_break=break_text,
                prerequisite_pou_indices=tuple(prereq_indices),
            )
            specs.append(spec)
            domain_to_indices[d_id].append(idx)

    assert len(specs) == 50, f"Expected 50 PreK-G3 PoUs, got {len(specs)}"

    # 2. Build Tier 2: Grade 4 to Grade 8 (250 PoUs across 5 Social, Thermodynamic & Causal domains)
    for dom in DOMAIN_BLUEPRINTS[8:13]:
        d_id = dom["domain_id"]
        domain_to_indices[d_id] = []
        prereq_indices = []
        for p_dom in dom["prereq_domains"]:
            prereq_indices.extend(domain_to_indices.get(p_dom, [])[:2])

        sub_concepts = dom["sub_concepts_50"]
        for g_lvl in [4, 5, 6, 7, 8]:
            ctx_tag, ctx_phrase = GRADE_CONTEXT_MODIFIERS[g_lvl]
            for base_name, base_inv, base_break in sub_concepts:
                idx = len(specs)
                pou_id = f"PoU_{idx + 1:03d}"
                spec = PoUConceptSpec(
                    pou_id=pou_id,
                    index=idx,
                    grade_band="G4-G8",
                    grade_level=g_lvl,
                    domain_id=d_id,
                    domain_label=dom["domain_label"],
                    concept_name=f"{pou_id}_G{g_lvl}_{base_name}",
                    target_invariant=f"[{ctx_tag}] {base_inv} ({ctx_phrase})",
                    absorbing_sink=dom["absorbing_sink"],
                    counterfactual_break=f"[{ctx_tag}] {base_break} ({ctx_phrase})",
                    prerequisite_pou_indices=tuple(prereq_indices[:3]),
                )
                specs.append(spec)
                domain_to_indices[d_id].append(idx)

    assert len(specs) == 300, f"Expected 300 K-8 PoUs, got {len(specs)}"
    if num_pous == 300:
        return specs

    # 3. Build Tier 3: Grade 9 to Grade 12 (Domains 14..19 for 600 PoUs; Domains 14..27 for 1,000 PoUs)
    end_domain_idx = 19 if num_pous == 600 else 27
    for dom in DOMAIN_BLUEPRINTS[13:end_domain_idx]:
        d_id = dom["domain_id"]
        domain_to_indices[d_id] = []
        prereq_indices = []
        for p_dom in dom["prereq_domains"]:
            prereq_indices.extend(domain_to_indices.get(p_dom, [])[:2])

        base_grade = dom["primary_grade"]
        sub_concepts = dom["sub_concepts_50"]
        for lens_idx, (lens_code, lens_desc, _) in enumerate(HIGH_SCHOOL_ANALYTICAL_LENSES):
            for base_name, base_inv, base_break in sub_concepts:
                idx = len(specs)
                pou_id = f"PoU_{idx + 1:03d}"
                spec = PoUConceptSpec(
                    pou_id=pou_id,
                    index=idx,
                    grade_band="G9-G12",
                    grade_level=base_grade,
                    domain_id=d_id,
                    domain_label=dom["domain_label"],
                    concept_name=f"{pou_id}_G{base_grade}_{base_name}_{lens_code}",
                    target_invariant=f"[Grade {base_grade} • {lens_desc} • {pou_id}] {base_inv}",
                    absorbing_sink=dom["absorbing_sink"],
                    counterfactual_break=f"[Grade {base_grade} • {lens_desc} • {pou_id}] {base_break}",
                    prerequisite_pou_indices=tuple(prereq_indices[:3]),
                )
                specs.append(spec)
                domain_to_indices[d_id].append(idx)

    assert len(specs) == num_pous, f"Expected {num_pous} total PoUs, got {len(specs)}"
    return specs


def build_300_pou_taxonomy() -> list[PoUConceptSpec]:
    """Return the 300-PoU Pre-K to Grade 8 taxonomy (PoU_001 .. PoU_300)."""
    return build_pou_taxonomy(num_pous=300)


def build_600_pou_taxonomy() -> list[PoUConceptSpec]:
    """Return the 600-PoU Pre-K to Grade 12 Core High School taxonomy (PoU_001 .. PoU_600, Domains 1–19)."""
    return build_pou_taxonomy(num_pous=600)


def build_1000_pou_taxonomy() -> list[PoUConceptSpec]:
    """Return the full 1,000-PoU Pre-K to Grade 12 Universal Causal Invariant taxonomy (PoU_001 .. PoU_1000, Domains 1–27)."""
    return build_pou_taxonomy(num_pous=1000)
