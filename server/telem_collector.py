"""Zero-overhead lock-free telemetry collector & SSE streamer for QEngine (Qwen4-35B-A3B).

Uses vectorized NumPy views over the GPU-written mapped pinned host ring buffer
(TelemCtrl + TelemRec[16384]) so draining 1,000+ records takes <0.1 ms with near-zero
Python GIL contention against the scheduler thread.
"""
import base64
import collections
import ctypes
import math
import threading
import time

import numpy as np

TELEM_MAGIC = 0x51544C31  # 'QTL1'
TELEM_MAX_ROWS = 8
TELEM_MAX_K = 8
TELEM_RING_CAP = 16384

FLAG_PREFILL = 1 << 0
FLAG_FULL_ATTN = 1 << 1
FLAG_MTP = 1 << 2
FLAG_STEER = 1 << 3
FLAG_FULL_MODE = 1 << 4
FLAG_PLE = 1 << 5

# Exact 320-byte NumPy structured dtype matching flash::TelemRec (zero-copy view!)
TELEM_REC_DTYPE = np.dtype([
    ("seq", "<u4"),
    ("step", "<u4"),
    ("t_ns", "<u8"),
    ("layer", "<u2"),
    ("rows", "u1"),
    ("flags", "u1"),
    ("m_total", "<u4"),
    ("x_norm", "<f4"),
    ("hc_norm", "<f4", (4,)),
    ("router_ent", "<f4"),
    ("sh_gate", "<f4"),
    ("steer_dot", "<f4"),
    ("top1_wt", "<f4"),
    ("cold_hits", "<u4"),
    ("exp_id", "<u2", (TELEM_MAX_ROWS, TELEM_MAX_K)),
    ("exp_wt", "u1", (TELEM_MAX_ROWS, TELEM_MAX_K)),
    ("exp_res", "u1", (TELEM_MAX_ROWS, TELEM_MAX_K)),
], align=False)
assert TELEM_REC_DTYPE.itemsize == 320, f"TelemRec dtype size mismatch: {TELEM_REC_DTYPE.itemsize}"


class TelemCtrl(ctypes.Structure):
    _fields_ = [
        ("magic", ctypes.c_uint32),
        ("version", ctypes.c_uint32),
        ("layers", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("topk", ctypes.c_uint32),
        ("ple_layer", ctypes.c_uint32),
        ("ring_cap", ctypes.c_uint32),
        ("rec_bytes", ctypes.c_uint32),
        ("mode", ctypes.c_uint32),
        ("write_seq", ctypes.c_uint32),
        ("full_attn_mask_lo", ctypes.c_uint32),
        ("full_attn_mask_hi", ctypes.c_uint32),
        ("steer_loaded", ctypes.c_uint32),
        ("ec_enabled", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32 * 2),
        ("ec_stats", ctypes.c_int64 * 10),
        ("exp_residency", (ctypes.c_uint8 * 512) * 64),
    ]


class TelemetryCollector:
    """Lock-free vectorized NumPy SPSC reader of QEngine's mapped host telemetry ring."""

    def __init__(self, engine, mode_setter=None, metrics=None):
        self.engine = engine
        self.mode_setter = mode_setter
        self.metrics = metrics
        self.lock = threading.Lock()
        self.available = False
        self.ctrl = None
        self.ring_np = None       # zero-copy np.ndarray of TELEM_REC_DTYPE over mapped host RAM
        self.res_np = None        # zero-copy np.ndarray view of ctrl.exp_residency
        self.ring_cap = TELEM_RING_CAP
        self.layers = 40
        self.num_experts = 256
        self.topk = 8
        self.ple_layer = 1
        self.full_attn = [False] * 40
        self.last_seq = 0
        self.dropped_recs = 0
        self.total_recs = 0
        self.total_decode_steps = 0
        self.total_prefill_chunks = 0
        self.active_streams = 0   # SSE clients currently watching (lets us sleep longer when 0!)

        self._phase_lock = threading.Lock()
        self._cur_phase = "idle"
        self._recent_tokens = collections.deque(maxlen=64)
        self._phase_counts = {"think": 0, "answer": 0, "prefill": 0}

        self._bind_ptrs()
        self._reset_arrays()

        self._prev_step_mask = None
        self._jaccard_hist = collections.deque(maxlen=120)
        self._ent_hist = collections.deque(maxlen=120)
        self._cold_hist = collections.deque(maxlen=120)
        self._latency_hist = collections.deque(maxlen=120)
        self._last_active_t = 0.0
        self._heat_nonzero = False

        self._stop = False
        if self.available:
            self._thread = threading.Thread(target=self._poll_loop, daemon=True, name="qe-telem")
            self._thread.start()

    def _bind_ptrs(self):
        lib = getattr(self.engine, "lib", None)
        h = getattr(self.engine, "h", None)
        if lib is None or h is None:
            return
        fn = getattr(lib, "qe_telem_ptrs", None)
        if fn is None:
            return
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        c_ptr = ctypes.c_void_p()
        r_ptr = ctypes.c_void_p()
        if fn(h, ctypes.byref(c_ptr), ctypes.byref(r_ptr)) != 0 or not c_ptr.value or not r_ptr.value:
            return
        ctrl = ctypes.cast(c_ptr, ctypes.POINTER(TelemCtrl)).contents
        if ctrl.magic != TELEM_MAGIC or ctrl.rec_bytes != TELEM_REC_DTYPE.itemsize:
            return
        self.ctrl = ctrl
        self.ring_cap = int(ctrl.ring_cap)
        raw_ring = (ctypes.c_uint8 * (self.ring_cap * TELEM_REC_DTYPE.itemsize)).from_address(r_ptr.value)
        self.ring_np = np.frombuffer(raw_ring, dtype=TELEM_REC_DTYPE)
        self.res_np = np.ctypeslib.as_array(ctrl.exp_residency)
        self.layers = int(ctrl.layers)
        self.num_experts = int(ctrl.num_experts)
        self.topk = int(ctrl.topk)
        self.ple_layer = int(ctrl.ple_layer)
        fmask = int(ctrl.full_attn_mask_lo) | (int(ctrl.full_attn_mask_hi) << 32)
        self.full_attn = [bool((fmask >> i) & 1) for i in range(self.layers)]
        self.last_seq = int(ctrl.write_seq)
        self.available = True

    def _reset_arrays(self):
        L, E = self.layers, self.num_experts
        self.heat = np.zeros((L, E), dtype=np.float32)
        self.cum_hits = np.zeros((L, E), dtype=np.uint32)
        self.cum_wsum = np.zeros((L, E), dtype=np.float32)
        self.think_hits = np.zeros((L, E), dtype=np.uint32)
        self.answer_hits = np.zeros((L, E), dtype=np.uint32)
        self.prefill_hits = np.zeros((L, E), dtype=np.uint32)
        self.cold_hits = np.zeros((L, E), dtype=np.uint32)
        self.last_picks = np.zeros((L + 1, 8), dtype=np.int32)
        self.last_wts = np.zeros((L + 1, 8), dtype=np.uint8)
        self.last_res = np.full((L + 1, 8), 2, dtype=np.uint8)
        self.layer_lat_us = np.zeros(L + 1, dtype=np.float32)
        self.layer_ent = np.zeros(L + 1, dtype=np.float32)
        self.layer_sh_gate = np.zeros(L + 1, dtype=np.float32)
        self.layer_x_norm = np.zeros(L + 1, dtype=np.float32)
        self.layer_hc_norm = np.zeros((L + 1, 4), dtype=np.float32)
        self.layer_steer_dot = np.zeros(L + 1, dtype=np.float32)
        self.layer_top1_wt = np.zeros(L + 1, dtype=np.float32)
        self.layer_cold_ema = np.zeros(L + 1, dtype=np.float32)
        self.step_rows_last = 0
        self.step_total_us = 0.0
        self.loop_score = 0.0
        self.total_decode_steps = 0
        self.total_prefill_chunks = 0
        self.dropped_recs = 0
        self._heat_nonzero = False

    def reset(self):
        with self.lock:
            self._reset_arrays()
            self._jaccard_hist.clear()
            self._ent_hist.clear()
            self._cold_hist.clear()
            self._latency_hist.clear()
            self._prev_step_mask = None
        with self._phase_lock:
            self._recent_tokens.clear()
            self._phase_counts = {"think": 0, "answer": 0, "prefill": 0}

    def note_tokens(self, slot, text, in_think, n_toks, step_ms=0.0):
        phase = "think" if in_think else "answer"
        now = time.time()
        with self._phase_lock:
            self._cur_phase = phase
            self._phase_counts[phase] = self._phase_counts.get(phase, 0) + n_toks
            self._recent_tokens.append({
                "t": round(now, 3),
                "slot": int(slot),
                "text": text,
                "phase": phase,
                "n": int(n_toks),
                "ms": round(step_ms, 2),
            })

    def note_prefill(self, n_toks):
        with self._phase_lock:
            self._cur_phase = "prefill"
            self._phase_counts["prefill"] = self._phase_counts.get("prefill", 0) + int(n_toks)

    def set_mode(self, mode):
        mode = max(0, min(2, int(mode)))
        if not self.available:
            return {"ok": False, "error": "telemetry not available in loaded engine", "mode": 0}
        if self.mode_setter is not None:
            actual = self.mode_setter(mode)
            return {"ok": True, "mode": int(actual)}
        return {"ok": False, "error": "no mode setter bound", "mode": int(self.ctrl.mode)}

    def _poll_loop(self):
        while not self._stop:
            try:
                self._drain_ring()
            except Exception:
                pass
            # 25 Hz when a viewer is watching /viz, 5 Hz background housekeeping when no viewer open!
            time.sleep(0.04 if self.active_streams > 0 else 0.20)

    def _drain_ring(self):
        ctrl = self.ctrl
        cap = self.ring_cap
        mask = cap - 1
        L, E = self.layers, self.num_experts
        tk = min(self.topk, TELEM_MAX_K)

        wseq = int(ctrl.write_seq)
        if wseq == self.last_seq:
            if self._heat_nonzero:
                with self.lock:
                    self.heat *= 0.82
                    if float(self.heat.max()) < 0.002:
                        self.heat.fill(0.0)
                        self._heat_nonzero = False
            if time.time() - self._last_active_t > 1.5:
                with self._phase_lock:
                    self._cur_phase = "idle"
            return

        delta = (wseq - self.last_seq) & 0xFFFFFFFF
        if delta > cap:
            with self.lock:
                self.dropped_recs += (delta - cap)
            self.last_seq = (wseq - cap) & 0xFFFFFFFF
            delta = cap

        n = min(delta, 4096)
        start_idx = self.last_seq & mask
        # Copy contiguous slice(s) from mapped host RAM in C-speed memcpy (releases GIL!)
        if start_idx + n <= cap:
            batch = self.ring_np[start_idx:start_idx + n].copy()
        else:
            p1 = cap - start_idx
            batch = np.concatenate((self.ring_np[start_idx:], self.ring_np[:n - p1]))

        # Verify sequence monotonicity (all valid published slots)
        expected = (np.arange(1, n + 1, dtype=np.uint64) + self.last_seq) & 0xFFFFFFFF
        valid_mask = (batch["seq"] == expected.astype(np.uint32))
        if not np.all(valid_mask):
            first_bad = int(np.argmin(valid_mask))
            if first_bad == 0:
                return
            batch = batch[:first_bad]
            n = first_bad

        self.last_seq = (self.last_seq + n) & 0xFFFFFFFF

        with self._phase_lock:
            phase = self._cur_phase

        layers = batch["layer"].astype(np.int32)
        flags = batch["flags"]
        is_pf = (flags & FLAG_PREFILL) != 0
        is_full_m = (flags & FLAG_FULL_MODE) != 0
        trunk_m = layers < L
        dec_m = trunk_m & (~is_pf)
        pf_m = trunk_m & is_pf

        now = time.time()
        with self.lock:
            self._last_active_t = now
            self.total_recs += n
            self.heat *= 0.84
            self._heat_nonzero = True

            # Vectorized expert hit / weight / cold / heat accumulation (C-speed!)
            if np.any(trunk_m):
                t_b = batch[trunk_m]
                t_l = layers[trunk_m]
                # Use row 0 for super fast vectorized aggregation (plus all rows if m <= 8 via reshape)
                # Row 0..rm-1: mask out padded rows beyond rec.rows
                rows_arr = np.minimum(t_b["rows"].astype(np.int32), TELEM_MAX_ROWS)
                row_idx = np.arange(TELEM_MAX_ROWS, dtype=np.int32)[None, :] < rows_arr[:, None]  # (B, 8)
                eids = t_b["exp_id"][:, :, :tk]  # (B, 8, tk)
                ewts = t_b["exp_wt"][:, :, :tk].astype(np.float32) * (1.0 / 255.0)
                eres = t_b["exp_res"][:, :, :tk]

                # Broadcast layer indices to (B, 8, tk) and filter active rows
                m3 = np.broadcast_to(row_idx[:, :, None], eids.shape)
                ll = np.broadcast_to(t_l[:, None, None], eids.shape)[m3]
                ee = np.clip(eids[m3].astype(np.int32), 0, E - 1)
                ww = ewts[m3]
                rr = eres[m3]
                pf3 = np.broadcast_to(is_pf[trunk_m][:, None, None], eids.shape)[m3]

                # Heat (recent burst phosphor)
                np.add.at(self.heat, (ll, ee), 0.45 + 0.95 * ww)
                np.minimum(self.heat, 1.6, out=self.heat)

                # Decode vs prefill hits
                dm = ~pf3
                if np.any(dm):
                    dl, de, dw = ll[dm], ee[dm], ww[dm]
                    np.add.at(self.cum_hits, (dl, de), 1)
                    np.add.at(self.cum_wsum, (dl, de), dw)
                    if phase == "think":
                        np.add.at(self.think_hits, (dl, de), 1)
                    else:
                        np.add.at(self.answer_hits, (dl, de), 1)
                if np.any(pf3):
                    np.add.at(self.prefill_hits, (ll[pf3], ee[pf3]), 1)

                cm = rr == 0
                if np.any(cm):
                    np.add.at(self.cold_hits, (ll[cm], ee[cm]), 1)

            # Update per-layer latest scalars from the most recent occurrence of each layer in this batch
            # (Reverse scan over unique layers: at most 41 layers -> <0.02 ms!)
            valid_l = layers <= L
            if np.any(valid_l):
                vb = batch[valid_l]
                vl = layers[valid_l]
                # Take last occurrence per layer
                rev_l = vl[::-1]
                _, first_rev = np.unique(rev_l, return_index=True)
                last_idx = (len(vl) - 1) - first_rev
                lb = vb[last_idx]
                ll_u = vl[last_idx]

                self.last_picks[ll_u] = lb["exp_id"][:, 0, :8]
                self.last_wts[ll_u] = lb["exp_wt"][:, 0, :8]
                self.last_res[ll_u] = lb["exp_res"][:, 0, :8]
                self.layer_ent[ll_u] = np.nan_to_num(lb["router_ent"], nan=0.0)
                self.layer_sh_gate[ll_u] = np.nan_to_num(lb["sh_gate"], nan=0.0)
                self.layer_top1_wt[ll_u] = np.nan_to_num(lb["top1_wt"], nan=0.0)
                fm_u = (lb["flags"] & FLAG_FULL_MODE) != 0
                if np.any(fm_u):
                    fl_u = ll_u[fm_u]
                    fb_u = lb[fm_u]
                    self.layer_x_norm[fl_u] = np.nan_to_num(fb_u["x_norm"], nan=0.0)
                    self.layer_hc_norm[fl_u] = np.nan_to_num(fb_u["hc_norm"], nan=0.0)
                    self.layer_steer_dot[fl_u] = np.nan_to_num(fb_u["steer_dot"], nan=0.0)
                self.step_rows_last = int(lb["m_total"][-1])

            # Per-layer GPU %globaltimer deltas for decode steps (consecutive layers li-1 -> li)
            if np.any(dec_m):
                db = batch[dec_m]
                dl = layers[dec_m]
                dt_ns = db["t_ns"]
                self.total_decode_steps += int(np.sum(dl == 0))
                if len(dl) >= 2:
                    consec = (dl[1:] == dl[:-1] + 1) & (dt_ns[1:] > dt_ns[:-1])
                    if np.any(consec):
                        du = (dt_ns[1:][consec] - dt_ns[:-1][consec]).astype(np.float64) * 1e-3
                        cl = dl[1:][consec]
                        ok = (du > 5.0) & (du < 10000.0)
                        if np.any(ok):
                            du = du[ok]
                            cl = cl[ok]
                            # Average per layer in this batch and EMA smooth
                            for li in np.unique(cl):
                                val = float(np.median(du[cl == li]))
                                old = float(self.layer_lat_us[li])
                                self.layer_lat_us[li] = val if old == 0.0 else (0.85 * old + 0.15 * val)
                            if self.layer_lat_us[2] > 0.0:
                                self.layer_lat_us[0] = self.layer_lat_us[2]
                # Full-step duration from last complete L00..L39 pair
                i0s = np.where(dl == 0)[0]
                i39s = np.where(dl == L - 1)[0]
                if len(i0s) > 0 and len(i39s) > 0:
                    # Pair last L39 with preceding L00
                    k39 = int(i39s[-1])
                    prev0 = i0s[i0s < k39]
                    if len(prev0) > 0:
                        k0 = int(prev0[-1])
                        if k39 - k0 == L - 1 and dt_ns[k39] > dt_ns[k0]:
                            tot_us = float(dt_ns[k39] - dt_ns[k0]) * 1e-3
                            if 500.0 < tot_us < 200000.0:
                                self.step_total_us = tot_us if self.step_total_us == 0.0 else (0.85 * self.step_total_us + 0.15 * tot_us)
                                self._latency_hist.append(round(tot_us / 1000.0, 2))
                                self._ent_hist.append(round(float(np.mean(db["router_ent"][k0:k39 + 1])), 4))
                                self._cold_hist.append(int(np.sum(db["cold_hits"][k0:k39 + 1])))
                                # Routing Jaccard similarity vs previous step (fast boolean mask!)
                                step_mask = np.zeros((L, E), dtype=np.bool_)
                                step_e = np.clip(db["exp_id"][k0:k39 + 1, 0, :tk].astype(np.int32), 0, E - 1)
                                step_mask[np.arange(L)[:, None], step_e] = True
                                if self._prev_step_mask is not None:
                                    inter = int(np.count_nonzero(step_mask & self._prev_step_mask))
                                    union = int(np.count_nonzero(step_mask | self._prev_step_mask))
                                    jacc = inter / union if union > 0 else 0.0
                                    self.loop_score = 0.85 * self.loop_score + 0.15 * jacc
                                    self._jaccard_hist.append(round(jacc, 4))
                                self._prev_step_mask = step_mask

            if np.any(pf_m):
                self.total_prefill_chunks += int(np.sum(layers[pf_m] == 0))

    def info(self):
        return {
            "available": self.available,
            "mode": int(self.ctrl.mode) if self.available else 0,
            "layers": self.layers,
            "num_experts": self.num_experts,
            "topk": self.topk,
            "ple_layer": self.ple_layer,
            "full_attn": self.full_attn,
            "steer_loaded": bool(self.ctrl.steer_loaded) if self.available else False,
            "ec_enabled": bool(self.ctrl.ec_enabled) if self.available else False,
            "ring_cap": self.ring_cap,
            "rec_bytes": TELEM_REC_DTYPE.itemsize,
        }

    def frame(self, view="heat", include_residency=False):
        L, E = self.layers, self.num_experts
        with self.lock:
            if view == "heat":
                arr = np.clip(self.heat * 185.0, 0, 255).astype(np.uint8)
                vmax = 1.38
            elif view == "cum":
                mx = int(self.cum_hits.max())
                arr = (np.log1p(self.cum_hits) * (255.0 / math.log1p(max(mx, 1)))).astype(np.uint8)
                vmax = max(mx, 1)
            elif view == "think":
                mx = int(self.think_hits.max())
                arr = (np.log1p(self.think_hits) * (255.0 / math.log1p(max(mx, 1)))).astype(np.uint8)
                vmax = max(mx, 1)
            elif view == "answer":
                mx = int(self.answer_hits.max())
                arr = (np.log1p(self.answer_hits) * (255.0 / math.log1p(max(mx, 1)))).astype(np.uint8)
                vmax = max(mx, 1)
            elif view == "diff":
                ft = self.think_hits.astype(np.float32) / max(int(self.think_hits.sum()), 1)
                fa = self.answer_hits.astype(np.float32) / max(int(self.answer_hits.sum()), 1)
                s = ft + fa
                d = np.where(s > 0.0, (ft - fa) / np.maximum(s, 1e-12), 0.0)
                arr = np.clip(128.0 + d * 127.0, 0, 255).astype(np.uint8)
                vmax = 1.0
            elif view == "cold":
                mx = int(self.cold_hits.max())
                arr = (np.log1p(self.cold_hits) * (255.0 / math.log1p(max(mx, 1)))).astype(np.uint8)
                vmax = max(mx, 1)
            else:
                arr = np.clip(self.heat * 185.0, 0, 255).astype(np.uint8)
                vmax = 1.38

            sparks = np.clip(self.heat * 200.0, 0, 255).astype(np.uint8)
            res_b64 = None
            if include_residency and self.available:
                res_b64 = base64.b64encode(self.res_np[:L, :E].tobytes()).decode("ascii")

            top_exp = []
            flat_hits = self.cum_hits.ravel()
            if self.total_recs > 0 and flat_hits.max() > 0:
                top_idx = np.argpartition(flat_hits, -12)[-12:]
                top_idx = top_idx[np.argsort(flat_hits[top_idx])[::-1]]
                for idx in top_idx:
                    h = int(flat_hits[idx])
                    if h == 0:
                        break
                    li, e = divmod(int(idx), E)
                    rc = int(self.res_np[li, e]) if self.available else 2
                    top_exp.append({
                        "l": li, "e": e, "hits": h,
                        "w": round(float(self.cum_wsum[li, e]) / max(h, 1), 3),
                        "cold": int(self.cold_hits[li, e]), "res": rc,
                    })

            ec = {}
            if self.available:
                s = [int(self.ctrl.ec_stats[i]) for i in range(10)]
                dec_hit_pct = 100.0 * (1.0 - s[2] / s[1]) if s[1] > 0 else 100.0
                pf_hit_pct = 100.0 * (1.0 - s[9] / s[8]) if s[8] > 0 else 100.0
                ec = {
                    "enabled": bool(self.ctrl.ec_enabled),
                    "dec_steps": s[0], "dec_touch": s[1], "dec_miss": s[2],
                    "dec_hit_pct": round(dec_hit_pct, 2),
                    "misses_per_step": round(s[2] / s[0], 2) if s[0] > 0 else 0.0,
                    "copies": s[3], "resident_groups": s[4], "cold_groups": s[5],
                    "live_slots": s[6], "slots": s[7], "pf_hit_pct": round(pf_hit_pct, 2),
                }

            payload = {
                "t": round(time.time(), 3),
                "available": self.available,
                "mode": int(self.ctrl.mode) if self.available else 0,
                "view": view,
                "vmax": vmax,
                "seq": self.last_seq,
                "recs": self.total_recs,
                "dropped": self.dropped_recs,
                "steps": self.total_decode_steps,
                "pf_chunks": self.total_prefill_chunks,
                "step_rows": self.step_rows_last,
                "step_us": round(self.step_total_us, 1),
                "loop_score": round(self.loop_score, 4),
                "steer_loaded": bool(self.ctrl.steer_loaded) if self.available else False,
                "matrix_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
                "sparks_b64": base64.b64encode(sparks.tobytes()).decode("ascii"),
                "layers": {
                    "lat_us": [round(float(v), 1) for v in self.layer_lat_us],
                    "ent": [round(float(v), 3) for v in self.layer_ent],
                    "sh_gate": [round(float(v), 3) for v in self.layer_sh_gate],
                    "x_norm": [round(float(v), 2) for v in self.layer_x_norm],
                    "hc_norm": [[round(float(x), 2) for x in row] for row in self.layer_hc_norm],
                    "steer_dot": [round(float(v), 3) for v in self.layer_steer_dot],
                    "top1_wt": [round(float(v), 3) for v in self.layer_top1_wt],
                    "cold_rate": [round(float(v), 3) for v in self.layer_cold_ema],
                    "picks": self.last_picks.tolist(),
                    "wts": self.last_wts.tolist(),
                    "res": self.last_res.tolist(),
                },
                "hist": {
                    "jaccard": list(self._jaccard_hist)[-80:],
                    "ent": list(self._ent_hist)[-80:],
                    "cold": list(self._cold_hist)[-80:],
                    "lat_ms": list(self._latency_hist)[-80:],
                },
                "top_experts": top_exp,
                "ec": ec,
            }
            if res_b64 is not None:
                payload["residency_b64"] = res_b64

        with self._phase_lock:
            payload["phase"] = self._cur_phase
            payload["phase_counts"] = dict(self._phase_counts)
            payload["tokens"] = list(self._recent_tokens)[-32:]

        if self.metrics is not None:
            try:
                snap = self.metrics.snapshot()
                payload["rate"] = snap.get("rate", {})
                payload["gpus"] = snap.get("gpus", [])
                payload["active_jobs"] = len(snap.get("jobs", []))
                payload["steering"] = snap.get("steering", {})
                payload["graphs"] = snap.get("graphs", {})
            except Exception:
                pass

        return payload

    def cloud3d(self):
        """Compact 3D manifold snapshot for all L*E experts:
        X = % of passes expert used [0..100], Y = Think vs Output ratio [-1..+1], Z = Layer [0..L-1].
        """
        L, E = self.layers, self.num_experts
        tk = float(max(1, self.topk))
        with self.lock:
            ch = self.cum_hits.astype(np.float32)       # (L, E)
            th = self.think_hits.astype(np.float32)     # (L, E)
            an = self.answer_hits.astype(np.float32)    # (L, E)
            cw = self.cum_wsum                          # (L, E)

            # True per-layer pass counts (exact denominator even under DFlash2 multi-row steps)
            tot_passes = np.maximum(ch.sum(axis=1, keepdims=True) / tk, 1.0)
            th_passes = np.maximum(th.sum(axis=1, keepdims=True) / tk, 1.0)
            an_passes = np.maximum(an.sum(axis=1, keepdims=True) / tk, 1.0)

            pct_used = np.clip(100.0 * ch / tot_passes, 0.0, 100.0)  # X: 0..100%
            r_th = th / th_passes
            r_an = an / an_passes
            r_sum = r_th + r_an
            # Y in [-1, +1]: +1 = 100% THINK, 0 = exact 1:1 rate parity, -1 = 100% OUTPUT
            y_bias = np.where(r_sum > 0.0, (r_th - r_an) / np.maximum(r_sum, 1e-12), 0.0)
            mean_w = np.where(ch > 0.0, cw / np.maximum(ch, 1.0), 0.0)

            # Pack tightly into typed arrays for instant WebGL2 upload
            x_u16 = np.clip(np.round(pct_used * 655.35), 0, 65535).astype("<u2")
            y_i16 = np.clip(np.round(y_bias * 32767.0), -32767, 32767).astype("<i2")
            w_u8 = np.clip(np.round(mean_w * 255.0), 0, 255).astype(np.uint8)
            h_u8 = np.clip(np.round(self.heat * 200.0), 0, 255).astype(np.uint8)
            hits_u32 = self.cum_hits.astype("<u4")
            th_u16 = np.clip(np.round(r_th * 65535.0), 0, 65535).astype("<u2")
            an_u16 = np.clip(np.round(r_an * 65535.0), 0, 65535).astype("<u2")
            res_u8 = self.res_np[:L, :E].copy() if self.available else np.full((L, E), 2, dtype=np.uint8)

            # Active Top-1 expert per layer (for 3D synaptic flow spine!)
            top1_e = self.last_picks[:L, 0].tolist()
            top1_w = self.last_wts[:L, 0].tolist()

            max_pct = float(pct_used.max()) if pct_used.size else 10.0
            active_count = int(np.count_nonzero(self.cum_hits > 0))
            think_spec = int(np.count_nonzero((self.cum_hits > 0) & (y_bias > 0.25)))
            out_spec = int(np.count_nonzero((self.cum_hits > 0) & (y_bias < -0.25)))

            payload = {
                "t": round(time.time(), 3),
                "available": self.available,
                "mode": int(self.ctrl.mode) if self.available else 0,
                "layers": L,
                "num_experts": E,
                "ple_layer": self.ple_layer,
                "full_attn": self.full_attn,
                "recs": self.total_recs,
                "steps": self.total_decode_steps,
                "step_us": round(self.step_total_us, 1),
                "max_pct": round(max(max_pct, 1.0), 2),
                "active_experts": active_count,
                "think_specialists": think_spec,
                "out_specialists": out_spec,
                "top1_e": top1_e,
                "top1_w": top1_w,
                "x_u16_b64": base64.b64encode(x_u16.tobytes()).decode("ascii"),
                "y_i16_b64": base64.b64encode(y_i16.tobytes()).decode("ascii"),
                "w_u8_b64": base64.b64encode(w_u8.tobytes()).decode("ascii"),
                "h_u8_b64": base64.b64encode(h_u8.tobytes()).decode("ascii"),
                "hits_u32_b64": base64.b64encode(hits_u32.tobytes()).decode("ascii"),
                "th_u16_b64": base64.b64encode(th_u16.tobytes()).decode("ascii"),
                "an_u16_b64": base64.b64encode(an_u16.tobytes()).decode("ascii"),
                "res_u8_b64": base64.b64encode(res_u8.tobytes()).decode("ascii"),
            }

        with self._phase_lock:
            payload["phase"] = self._cur_phase
            payload["phase_counts"] = dict(self._phase_counts)

        if self.metrics is not None:
            try:
                snap = self.metrics.snapshot()
                payload["rate"] = snap.get("rate", {})
                payload["gpus"] = snap.get("gpus", [])
            except Exception:
                pass
        return payload
