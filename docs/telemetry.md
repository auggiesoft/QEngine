# Live Expert & Layer Telemetry (`FLASH_TELEM`)

This fork adds optional, CUDA-Graph-safe live telemetry and interactive **2D** (`/viz`), **3D** (`/viz3d`), and **Cyber-Quant HUD** (`/hud`) visualizers for MoE routing, layer depth timing, expert residency, Hyper-Connections norms, and activation steering in QEngine (`Qwen4-35B-A3B` / `Flash-Next`).

## Modes & Measured Overhead

Controlled via `FLASH_TELEM` at startup or switched live without restarting via the UI or `POST /api/telem/mode`:

| Mode | Flag | What Is Captured | Steady-State Overhead (RTX 3090 Ti, DFlash2 + CUDA Graphs) |
|---|---|---|---:|
| **0 (`OFF`)** | `FLASH_TELEM=0` *(default)* | Nothing (no telemetry kernels captured in CUDA Graphs) | **0.00%** |
| **1 (`FAST`)** | `FLASH_TELEM=1` | Top-K routed expert IDs & weights, VRAM/Cache/Host residency, router entropy, shared-expert gate, per-layer GPU `%globaltimer` latency | **−0.36%** (`313.7` vs `314.9 tok/s`) |
| **2 (`FULL`)** | `FLASH_TELEM=2` | Everything in `FAST` + MoE input L2 norm, 4× Hyper-Connection stream norms, and steering vector dot product `⟨x, v⟩` | **−1.79%** (`309.2` vs `314.9 tok/s`) |

Greedy output is 100% bit-identical across all three modes, with zero dropped records.

## Architecture

1. **L2 VRAM Staging + 1-Shot Coalesced Burst Flush (`src/flash/flash_telem.cuh`):**
   - In `FAST` mode, telemetry staging is fused into the tail of `k_route_f` (zero extra kernel launches on layers `0..39`), writing 320-byte records into a 13 KB L2-cached VRAM staging buffer.
   - Once per decode step (at the final layer), `k_telem_flush` streams all 40 records (`12.8 KB = 800 uint4`s) to mapped pinned host RAM with a single `__threadfence_system()`.
   - Multi-GPU (`TP2+`) safe: gated to `rank == 0`.
2. **Vectorized NumPy Collector (`server/telem_collector.py`):**
   - Reads the mapped ring buffer directly with zero-copy `np.frombuffer` structured arrays on a decoupled daemon thread (25 Hz while viewers are connected, 5 Hz idle).
3. **Observatories (`server/visualizer.html`, `server/visualizer3d.html`, `server/visualizer_hud.html`):**
   - **`/viz` (2D Neural Observatory):** Live `40×256` expert matrix (`SPARKS`, `CUMULATIVE`, `THINK vs OUT`, `COLD MISSES`), synaptic top-1 flow spline, per-layer GPU latency & entropy depth profile, 4× Hyper-Connections norms, steering probe, live token stream, and expert-cache residency tracker.
   - **`/viz3d` (WebGL2 3D Expert Manifold):** Interactive rotatable/pannable/zoomable 3D point cloud of all 10,240 experts (`X`: `% of passes used` in log/linear scale, `Y`: rate-normalized `Think : Output` ratio with `1:1` glass equator plane, `Z`: layer depth `L00–L39` with Full-Attention & `L01 PLE` slice frames).
   - **`/hud` (Cyber-Quant Neural Engine HUD):** High-density war-room telemetry wall featuring a 1,650-strand reactive 40-layer MoE Torus, router entropy Z-score walk, Think↔Output phase cone, depth bowtie, live Pareto concentration curve, throughput OHLC candles + Top-7 superstar experts + 4 depth-band strips, live routing event cards with golden Bezier leader, specialization KDE / 5-min power & decode / CUSUM drift / usage histogram, live router trace stream, and 6×22 arrival heat-strip (`16:9` fullscreen default + `4:5` poster toggle).

## HTTP Endpoints (on `--metrics-port`, default `:9393`)

- `GET /viz` (alias `/experts`) — 2D Neural Observatory
- `GET /viz3d` (alias `/3d`) — WebGL2 3D Expert Manifold
- `GET /hud` (aliases `/warroom`, `/flashy`) — Cyber-Quant Neural Engine HUD
- `GET /api/telem/info` — Ring metadata & current mode
- `GET /api/telem/frame?view=heat` — Full 2D observatory JSON snapshot
- `GET /api/telem/stream?view=heat` — 20 Hz SSE stream for `/viz`
- `GET /api/telem/cloud3d` — Compact base64-packed 10,240-expert 3D snapshot
- `GET /api/telem/stream3d` — 10 Hz SSE stream for `/viz3d`
- `POST /api/telem/mode` (`{"mode": 0|1|2}`) — Switch telemetry mode live (invalidates & recaptures CUDA Graphs cleanly)
- `POST /api/telem/reset` — Reset cumulative expert counters

## Usage

```bash
FLASH_TELEM=1 ./server/run.sh 8080 --model /path/to/Qwen4-35B-A3B --metrics-host 0.0.0.0 --metrics-port 19394
```
