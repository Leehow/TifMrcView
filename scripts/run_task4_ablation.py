#!/usr/bin/env python3
"""Task 4: Joint Gemini 4 Neon Extra High x Codex Astra Math & GPU Systems A/B Suite.

Runs on the live Google Colab NVIDIA A100-SXM4-80GB in three clean phases:
  Phase 1 (GPU Systems Profile & Speedup Verification, ~5 min):
    - G0_r7_fp16          : Wave-7 baseline with TMV_D1_STEP_PROFILE=1 (exact per-phase ms/step)
    - G1_wgrad_split_1m   : TMV_CONV_WGRAD_SPLIT_K=1048576 (Astra S5: single wgrad launch on 4x64^3)
    - G2_skip_split_0     : TMV_CONV_SKIP_SPLIT=0 (Astra S6: single wider decoder conv)
    - G3_bf16_amp         : TMV_CONV_AMP=bf16 (Gemini+Astra S1: native BF16, zero LossScaler/all_finite sync)
    - G4_bf16_combo       : BF16 + best of G1/G2 + TMV_D1_SETTLE_EVERY=50
    - G5_bin1_residency   : TS_01 bin1 (927x959x480) verifying S2 CUDA VolStore on_gpu=true (+ BF16)

  Phase 2 (Gate A — phantom_shapes_128 Zero-Hallucination & Recovery, paired seeds 1,2):
    - A0_baseline         : Wave-7 baseline (M5 Nyquist sym)
    - A1_M1_proj_target   : + TMV_D1_PROJECT_TARGET=1 (Astra M1: project residual onto T before taper)
    - A2_M2_refill_proj   : + TMV_D1_REFILL_PROJECTED=1 (Parseval-exact projected refill noise budget)
    - A3_M4_split_bn      : + TMV_D1_SPLIT_HALF_BN=1 (Zero cross-half Noise2Noise BN leakage)
    - A4_bf16_parity      : + TMV_CONV_AMP=bf16 (Numerical & accuracy parity check vs FP16)
    - A5_M1_M2_combo      : Combined M1 + M2 (and/or M4 if positive)

  Phase 3 (Gate B — Real EMPIAR-10164 TS_01 bin4 + Gate C — TS_01 bin1 M3 Wiener Skip):
    - B0_ts01_base        : Real TS_01 bin4 Wave-7 baseline (3000 steps)
    - B1_ts01_M1          : + TMV_D1_PROJECT_TARGET=1
    - B2_ts01_M2          : + TMV_D1_REFILL_PROJECTED=1
    - B3_ts01_M4          : + TMV_D1_SPLIT_HALF_BN=1
    - B4_ts01_best_combo  : Winning math + winning GPU stack
    - C1_bin1_M3_wiener   : Real TS_01 bin1 (3000 steps) comparing SkipKind::Off vs forced SkipKind::Wiener (M3)
"""
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


class GpuTelemetry:
    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.utils, self.powers, self.vrams = [], [], []
        self._stop = threading.Event()
        self._t = None

    def _loop(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip().splitlines()[0]
                u, p, m = [float(x.strip()) for x in out.split(",")]
                self.utils.append(u)
                self.powers.append(p)
                self.vrams.append(m)
            except Exception:
                pass
            self._stop.wait(self.interval)

    def __enter__(self):
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        if self._t:
            self._t.join(timeout=2.0)

    def summary(self) -> dict:
        if not self.utils:
            return {"gpu_util_mean": None, "power_w_mean": None, "peak_vram_mib": None}
        # Trim first 20% warmup samples for steady-state utilization
        k = max(0, len(self.utils) // 5)
        u_ss = self.utils[k:] or self.utils
        p_ss = self.powers[k:] or self.powers
        return {
            "gpu_util_mean": round(sum(u_ss) / len(u_ss), 1),
            "power_w_mean": round(sum(p_ss) / len(p_ss), 1),
            "peak_vram_mib": int(max(self.vrams)),
        }


def parse_log_extras(log_txt: str) -> dict:
    out = {}
    for line in log_txt.splitlines():
        if "step_profile[" in line:
            out["step_profile"] = line.strip()
        elif "cont_crop:" in line:
            out["cont_crop"] = line.strip()
        elif "wiener_skip:" in line:
            out["wiener_skip"] = line.strip()
        elif "skip_auto:" in line:
            out["skip_auto"] = line.strip()
        elif "radial_spec:" in line:
            out["radial_spec"] = line.strip()
        elif "refill_projected:" in line:
            out["refill_projected"] = line.strip()
    return out


def base_wave7_env(out_dir: str) -> dict:
    env = os.environ.copy()
    env.update({
        "CUDA_PATH": "/usr/local/cuda",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:" + env.get("LD_LIBRARY_PATH", ""),
        "TMV_GPU": "cuda",
        "TMV_D1_MODE": "a",
        "TMV_D1_CUBE": "64",
        "TMV_D1_BASE": "16",
        "TMV_D1_LEVELS": "3",
        "TMV_D1_CONVS": "3",
        "TMV_D1_BATCH": "4",
        "TMV_D1_LR": "4e-4",
        "TMV_D1_OMEGA": "2.0",
        "TMV_D1_REFILL": "1",
        "TMV_D1_SIGNAL": "1",
        "TMV_D1_MASK": "tilts",
        "TMV_D1_TAPER": "1",
        "TMV_D1_NORM": "bn",
        "TMV_D1_SLOPE": "0.01",
        "TMV_D1_WD": "0.01",
        "TMV_D1_SPECIMEN_MASK": "0",
        "TMV_D1_FREQ_WEIGHT": "-1.0",
        "TMV_D1_COLOR_NOISE": "1",
        "TMV_D1_CONT_CROP": "1",
        "TMV_D1_STRATIFIED": "1",
        "TMV_D1_EMA": "0.995",
        "TMV_D1_CUT_REFILL": "1",
        "TMV_D1_OCT": "1",
        "TMV_D1_TTA": "4",
        "TMV_D1_SKIP": "2",
        "TMV_D1_SSDU_P": "0.05",
        "TMV_D1_SSDU_V2": "1",
        "TMV_D1_SSDU_CTX": "1",
        "TMV_D1_DROP_ZKEPT": "1",
        "TMV_D1_ALLOW_GOLD_CONT": "1",
        "TMV_D1_PROBE": "0",
        "TMV_D1_SAVE_WIENER": "0",
        "TMV_D1_OUT": out_dir,
    })
    return env


def run_arm(tag: str, wedge_bin: str, out_root: str, extra_env: dict, drive_bak: str) -> dict:
    gdir = os.path.join(out_root, tag)
    os.makedirs(gdir, exist_ok=True)
    meta_p = os.path.join(gdir, "meta.json")
    if os.path.exists(meta_p):
        print(f"[SKIP cached] {tag}", flush=True)
        return json.load(open(meta_p))

    env = base_wave7_env(gdir)
    env.update({k: str(v) for k, v in extra_env.items()})
    log_p = os.path.join(gdir, "run.log")
    print(f"\n>>> [TASK4] {tag} extra={extra_env}", flush=True)
    t0 = time.perf_counter()
    with GpuTelemetry(0.25) as tel:
        with open(log_p, "w") as lf:
            proc = subprocess.run([wedge_bin], env=env, stdout=lf, stderr=subprocess.STDOUT)
    wall_s = time.perf_counter() - t0
    log_txt = open(log_p, errors="replace").read()
    if proc.returncode != 0:
        print(f"!!! [TASK4 FAILED] {tag} rc={proc.returncode}:\n{log_txt[-1500:]}", flush=True)
        meta = {"tag": tag, "failed": True, "rc": proc.returncode, "wall_s": round(wall_s, 1), "tail": log_txt[-1000:]}
        json.dump(meta, open(meta_p, "w"), indent=2)
        return meta

    rows = []
    jsonl_p = os.path.join(gdir, "d1.jsonl")
    if os.path.exists(jsonl_p):
        for ln in open(jsonl_p):
            r = json.loads(ln)
            if r.get("mode") == "a":
                rows.append(r)

    # Aggregate mean across seeds
    agg = {}
    if rows:
        keys = list(rows[0].get("measures", {}).keys())
        for k in keys:
            vals = [r["measures"][k] for r in rows if k in r.get("measures", {}) and r["measures"][k] is not None]
            if vals:
                agg[k] = round(sum(vals) / len(vals), 5)
        step_ms = [r["measures"].get("step_s", 0.0) * 1000.0 for r in rows]
        agg["step_ms_mean"] = round(sum(step_ms) / len(step_ms), 2)

    meta = {
        "tag": tag,
        "wall_s": round(wall_s, 1),
        "telemetry": tel.summary(),
        "extra_env": extra_env,
        "extras": parse_log_extras(log_txt),
        "n_seeds": len(rows),
        "measures_mean": agg,
        "rows": rows,
    }
    json.dump(meta, open(meta_p, "w"), indent=2)
    if drive_bak:
        bsub = os.path.join(drive_bak, tag)
        os.makedirs(bsub, exist_ok=True)
        for fn in ["meta.json", "d1.jsonl", "run.log"]:
            sp = os.path.join(gdir, fn)
            if os.path.exists(sp):
                shutil.copy2(sp, os.path.join(bsub, fn))

    print(
        f"<<< [TASK4] {tag:<22} step={agg.get('step_ms_mean')}ms util={meta['telemetry']['gpu_util_mean']}% "
        f"pwr={meta['telemetry']['power_w_mean']}W vram={meta['telemetry']['peak_vram_mib']}MiB | "
        f"held={agg.get('held_frc')} miss_c={agg.get('missing_corr')} rods_unrel={agg.get('rods_unrelated_power')} "
        f"used={agg.get('used_frc')}",
        flush=True,
    )
    if "step_profile" in meta["extras"]:
        print(f"    {meta['extras']['step_profile']}", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wedge-bin", default="/content/wedge_d1_task4")
    ap.add_argument("--ts01-bin4-dir", default="/content/data/empiar10164_5tomo/TS_01")
    ap.add_argument("--ts01-bin1-dir", default="/content/data/ts01_bin1")
    ap.add_argument("--out-root", default="/content/task4_ablation_out")
    ap.add_argument("--drive-backup", default="")
    ap.add_argument("--phases", default="1,2,3")
    args = ap.parse_args()

    phases = {p.strip() for p in args.phases.split(",") if p.strip()}
    os.makedirs(args.out_root, exist_ok=True)
    audit_p = os.path.join(args.out_root, "task4_ablation_audit.json")
    audit = json.load(open(audit_p)) if os.path.exists(audit_p) else {"phase1_gpu": {}, "phase2_phantom": {}, "phase3_real": {}}
    audit["_hardware_provenance"] = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": platform.platform(),
        "gpu_smi": sh("nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap,power.limit --format=csv,noheader"),
        "nvcc": sh("nvcc --version 2>/dev/null | tail -n 1"),
        "tifmrcview_commit": sh("git -C /content/tifmrcview rev-parse HEAD 2>/dev/null"),
        "wedge_bin": args.wedge_bin,
    }

    def save_audit():
        json.dump(audit, open(audit_p, "w"), indent=2)
        if args.drive_backup:
            os.makedirs(args.drive_backup, exist_ok=True)
            shutil.copy2(audit_p, os.path.join(args.drive_backup, "task4_ablation_audit.json"))

    save_audit()

    # Common TS_01 bin4 env
    ts01_bin4 = {
        "TMV_D1_DATA": "stacks",
        "TMV_D1_EVEN_STACK": os.path.join(args.ts01_bin4_dir, "aligned_even.mrc"),
        "TMV_D1_ODD_STACK": os.path.join(args.ts01_bin4_dir, "aligned_odd.mrc"),
        "TMV_D1_TLT": os.path.join(args.ts01_bin4_dir, "tilts.tlt"),
        "TMV_D1_THICKNESS": "240",
        "TMV_D1_HOLD": "40,62",
    }
    ts01_bin1 = {
        "TMV_D1_DATA": "stacks",
        "TMV_D1_EVEN_STACK": os.path.join(args.ts01_bin1_dir, "aligned_even.mrc"),
        "TMV_D1_ODD_STACK": os.path.join(args.ts01_bin1_dir, "aligned_odd.mrc"),
        "TMV_D1_TLT": os.path.join(args.ts01_bin1_dir, "tilts.tlt"),
        "TMV_D1_THICKNESS": "480",
        "TMV_D1_HOLD": "40,62",
    }

    # --- PHASE 1: GPU SYSTEMS PROFILING & SPEEDUP VERIFICATION ---
    if "1" in phases:
        p1_base = {**ts01_bin4, "TMV_D1_SEEDS": "1", "TMV_D1_STEPS": "220", "TMV_D1_TTA": "1"}
        p1_arms = [
            ("G0_r7_fp16_prof",     {**p1_base, "TMV_D1_STEP_PROFILE": "1"}),
            ("G0_r7_fp16_clean",    {**p1_base}),
            ("G1_wgrad_split_1m",   {**p1_base, "TMV_CONV_WGRAD_SPLIT_K": "1048576"}),
            ("G2_skip_split_0",     {**p1_base, "TMV_CONV_SKIP_SPLIT": "0"}),
            ("G3_bf16_amp_prof",    {**p1_base, "TMV_CONV_AMP": "bf16", "TMV_D1_STEP_PROFILE": "1"}),
            ("G3_bf16_amp_clean",   {**p1_base, "TMV_CONV_AMP": "bf16"}),
            ("G4_bf16_settle50",    {**p1_base, "TMV_CONV_AMP": "bf16", "TMV_D1_SETTLE_EVERY": "50", "TMV_CONV_WGRAD_SPLIT_K": "1048576"}),
            ("G5_bin1_gpu_fp16",    {**ts01_bin1, "TMV_D1_SEEDS": "1", "TMV_D1_STEPS": "220", "TMV_D1_TTA": "1"}),
            ("G6_bin1_gpu_bf16",    {**ts01_bin1, "TMV_D1_SEEDS": "1", "TMV_D1_STEPS": "220", "TMV_D1_TTA": "1", "TMV_CONV_AMP": "bf16", "TMV_D1_SETTLE_EVERY": "50", "TMV_CONV_WGRAD_SPLIT_K": "1048576"}),
        ]
        for tag, xenv in p1_arms:
            if tag not in audit["phase1_gpu"]:
                audit["phase1_gpu"][tag] = run_arm(tag, args.wedge_bin, args.out_root, xenv, args.drive_backup)
                save_audit()

    # --- PHASE 2: GATE A — phantom_shapes_128 PAIRED-SEED MATH A/B ---
    if "2" in phases:
        ph_base = {
            "TMV_D1_DATA": "phantom_shapes",
            "TMV_D1_PHANTOM_N": "128",
            "TMV_D1_SEEDS": "1,2",
            "TMV_D1_STEPS": "2000",
            "TMV_D1_SSDU_P": "0.05",
        }
        p2_arms = [
            ("A0_phantom_base",      {**ph_base}),
            ("A1_phantom_M1_proj",   {**ph_base, "TMV_D1_PROJECT_TARGET": "1"}),
            ("A2_phantom_M2_refill", {**ph_base, "TMV_D1_REFILL_PROJECTED": "1"}),
            ("A3_phantom_M4_splitbn",{**ph_base, "TMV_D1_SPLIT_HALF_BN": "1"}),
            ("A4_phantom_bf16",      {**ph_base, "TMV_CONV_AMP": "bf16"}),
            ("A5_phantom_M1_M2",     {**ph_base, "TMV_D1_PROJECT_TARGET": "1", "TMV_D1_REFILL_PROJECTED": "1"}),
        ]
        for tag, xenv in p2_arms:
            if tag not in audit["phase2_phantom"]:
                audit["phase2_phantom"][tag] = run_arm(tag, args.wedge_bin, args.out_root, xenv, args.drive_backup)
                save_audit()

    # --- PHASE 3: GATE B — REAL EMPIAR-10164 TS_01 bin4 & GATE C — bin1 M3 WIENER SKIP ---
    if "3" in phases:
        b_base = {**ts01_bin4, "TMV_D1_SEEDS": "1", "TMV_D1_STEPS": "3000", "TMV_D1_SAVE_HALVES": "1"}
        c_base = {**ts01_bin1, "TMV_D1_SEEDS": "1", "TMV_D1_STEPS": "3000", "TMV_D1_SAVE_HALVES": "1"}
        p3_arms = [
            ("B0_ts01_base_3k",       {**b_base}),
            ("B1_ts01_M1_proj_3k",    {**b_base, "TMV_D1_PROJECT_TARGET": "1"}),
            ("B2_ts01_M2_refill_3k",  {**b_base, "TMV_D1_REFILL_PROJECTED": "1"}),
            ("B3_ts01_M4_splitbn_3k", {**b_base, "TMV_D1_SPLIT_HALF_BN": "1"}),
            ("B4_ts01_M1_M2_bf16_3k", {**b_base, "TMV_D1_PROJECT_TARGET": "1", "TMV_D1_REFILL_PROJECTED": "1", "TMV_CONV_AMP": "bf16", "TMV_D1_SETTLE_EVERY": "50"}),
            ("C0_bin1_skip_off_3k",   {**c_base, "TMV_D1_SKIP": "0"}),
            ("C1_bin1_M3_wiener_3k",  {**c_base, "TMV_D1_SKIP": "3"}),
        ]
        for tag, xenv in p3_arms:
            if tag not in audit["phase3_real"]:
                audit["phase3_real"][tag] = run_arm(tag, args.wedge_bin, args.out_root, xenv, args.drive_backup)
                save_audit()

    print("\n=== TASK4_ABLATION_ALL_DONE ===", audit_p, flush=True)


if __name__ == "__main__":
    main()
