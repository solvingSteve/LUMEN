
**LUMEN Leela_BT4 + Blindspots cracked 3000+ Stockfish `UCI_Elo`.**

Running the identical 900-game Stockfish gauntlet (`UCI_Elo = 2600, 2800, 3000`, 100 paired games/tier, `40ms/move`, `0` illegals) via `Gevva0/demos/chessbots/gauntlet_overlay_sf.py` with [frozen_bt4.safetensors](../cartridges/Chess_Leela_BT4/frozen_bt4.safetensors) untouched (`sha256: 131af2b41083...`):

### 3-Way Stockfish `2600 / 2800 / 3000` Gauntlet Results (`Gevva0/demos/chessbots/pou_runs/exp1/gauntlet_sf_3way.json`)

| Contender | Stockfish MLE Elo | Total (300g) | vs SF 2600 | vs SF 2800 | vs SF 3000 | Avg BT4 Evals/Move |
|---|---:|---:|---:|---:|---:|---:|
| **`Chess_Leela_BT4` (`policy`)** | **2947.1 ± 45.5** | 66.8% (`134-133-33`) | 91.5% (`84-15-1`) | 57.5% (`30-55-15`) | 51.5% (`20-63-17`) | 1.00 |
| **`Chess_Leela_BT4` (`value_all`)** | **2982.1 ± 46.7** | 70.5% (`156-111-33`) | 94.0% (`89-10-1`) | 67.5% (`48-39-13`) | 50.0% (`19-62-19`) | 28.55 |
| **`Chess_Leela_BT4_Blindspots` (`FloorV2+2Ply`)** | **3069.1 ± 51.1** | **78.7%** (`187-98-15`) | **95.0%** (`90-10-0`) | **78.5%** (`63-31-6`) | **62.5%** (`34-57-9`) | **5.66** |

### Key Takeaways
1. **Cleared 3000+ Stockfish `UCI_Elo`:** `Chess_Leela_BT4_Blindspots` defeated **Stockfish `UCI_Elo 3000` (`62.5%`, `+88.7 ± 44.5 Elo`, `100.0%` LOS)** and went **undefeated vs SF 2600 (`90W-10D-0L`)**, finishing at **3069.1 ± 51.1 MLE Elo** (`+122.0` Elo over `policy` and `+87.0` Elo over `value_all`).
2. **5.0× Fewer Forward Passes than Base `value_all`:** `Chess_Leela_BT4_Blindspots` averaged **5.66 BT4 evals/move** (`80–82 ms/move` batched) vs **28.55 evals/move** (`136–170 ms/move`) for `Chess_Leela_BT4 (value_all)`.
3. **Adaptive Metacognitive Scaling:** Notice the 128-PoU gate's trigger rate naturally adapted to opponent strength — firing on **14.8%** of moves vs SF 2600, **19.8%** vs SF 2800, and **22.0%** vs SF 3000 as stronger Stockfish opponents created sharper tactical positions.
