"""Per-epoch evidence (REM, chin EMG, CTX LAMF) to CSV, plus signal checks and a ranked list of R candidates.

usage: python scripts/export_features.py <edf> <map: sample_psg|t03_seeg> [top_n]

Loads and filters the file once. Writes SLEEP_OUTPUT_DIR/<edf name>/<edf name>_features.csv 
so thresholds can be explored without reloading the EDF. 
Prints:
  CTX checks : night range of slot RMS and theta/delta ,
               LAMF pass rate in slots near REMs vs away from them (eye-movement leakage),
               correlation with R - L and between contacts (0.5-8 Hz)
  EMG checks : night range of the tonic level (median 1-s RMS), epochs with a 1-s burst
  candidates : epochs with REMs and no EMG burst, ranked by REM density, LAMF away from REMs,
               REM count and tonic EMG
"""
import csv
import os
import sys
import warnings
from datetime import timedelta
from pathlib import Path

import numpy as np
from scipy import signal as ss
from dotenv import load_dotenv

from sleep_event_sweeper import config
from sleep_event_sweeper.edf_io import load
from sleep_event_sweeper.preprocess import apply_filters
from sleep_event_sweeper.detectors import rapid_eye_movements, chin_emg_level, lamf_measure
from sleep_event_sweeper.scoring import score_rem_entry

REPO = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)   # empty trailing epoch
load_dotenv(REPO / ".env")

BURST_DB = 6.0        # ranking aid: 1-s EMG RMS this far above the night floor counts as a burst
DENSITY_HALF = 2      # REM density = epochs with REMs within +/- 2 epochs (5-epoch window)


def folder(var: str) -> Path:
    value = os.environ.get(var)
    if not value:
        sys.exit(f"{var} is not set: make sure .env is in {REPO} and set up correctly")
    return Path(value)


if len(sys.argv) not in (3, 4):
    sys.exit(__doc__)
edf_arg, mapname = sys.argv[1:3]
top_n = int(sys.argv[3]) if len(sys.argv) == 4 else 40
maps = {"sample_psg": config.SAMPLE_PSG, "t03_seeg": config.T03_SEEG}
if mapname not in maps:
    sys.exit(f"unknown map {mapname!r}; choose from {list(maps)}")
cmap = maps[mapname]
edf = Path(edf_arg)
if not edf.is_absolute():
    edf = folder("SLEEP_DATA_DIR") / edf
if not edf.is_file():
    sys.exit(f"EDF not found: {edf}")
outdir = folder("SLEEP_OUTPUT_DIR") / edf.stem.strip()
outdir.mkdir(parents=True, exist_ok=True)
out = outdir / f"{edf.stem.strip()}_features.csv"

tune, manual, rules = config.tuning_for(cmap), config.ManualCriteria(), config.RemRules()
rec = load(str(edf), cmap)
for k, v in rec.labels.items():
    print(f"  {k:18s} <- {v}")
if mapname == "t03_seeg" and rec.labels["chin_emg"] != "POL EMG (#215) - POL EMG (#216)":
    sys.exit(f"chin EMG picked by index is {rec.labels['chin_emg']!r}, not the two POL EMG signals: check this file's map")
sig = apply_filters(rec)
fs, E = rec.fs, config.EPOCH_S

# REM events
rems, eye_info = rapid_eye_movements(sig["eog_right"], sig["eog_left"], fs, tune, manual)
emg_rms, emg_pct = chin_emg_level(sig["chin_emg"], fs, E)
n_ep = len(emg_rms)
by_ep = [[] for _ in range(n_ep)]
for ev in rems:
    i = int(ev.onset_s // E)
    if i < n_ep:
        by_ep[i].append(ev)
sigma = eye_info["sigma_uv"]
has_rem = np.array([len(b) > 0 for b in by_ep])

# chin EMG: 1-s RMS -> tonic (median) and burst (max) per epoch, dB above the night floor (5th pct of tonic)
n1, per = int(round(fs)), int(round(E))
x = sig["chin_emg"]
s = len(x) // n1
sec = np.sqrt(np.mean(x[:s * n1].reshape(s, n1) ** 2, axis=1))
sec = np.concatenate([sec, np.full(n_ep * per - s, np.nan)]).reshape(n_ep, per)
ok = ~np.all(np.isnan(sec), axis=1)
tonic, burst = np.full(n_ep, np.nan), np.full(n_ep, np.nan)
tonic[ok], burst[ok] = np.nanmedian(sec[ok], axis=1), np.nanmax(sec[ok], axis=1)
floor = np.nanpercentile(tonic, 5)
tonic_db, burst_db = 20 * np.log10(tonic / floor), 20 * np.log10(burst / floor)

# CTX LAMF per contact, plus counts that leave out slots whose window holds a REM onset
FRONTAL = ("eeg_frontal_right", "eeg_frontal_left", "eeg_frontal")
contacts = {rec.labels[k].split(" - ")[0].removeprefix("POL "): k for k in FRONTAL if k in sig}
lamf = {c: lamf_measure(sig[k], fs, E, tune, manual) for c, k in contacts.items()}
slots_per_ep = int(round(E / tune.lamf_slot_s))
n_slots = n_ep * slots_per_ep
near_rem = np.zeros(n_slots, bool)
margin = (tune.lamf_win_s - tune.lamf_slot_s) / 2                     # 1 s each side of the slot
for ev in rems:                                                       # slot j window: [2j - 1, 2j + 3] s
    lo = int(np.ceil((ev.onset_s - tune.lamf_slot_s - margin) / tune.lamf_slot_s))
    hi = int(np.floor((ev.onset_s + margin) / tune.lamf_slot_s))
    near_rem[max(lo, 0):min(hi, n_slots - 1) + 1] = True

ep_lamf = {}
for c, lr in lamf.items():
    valid = ~np.isnan(lr.rms_uv)
    keep = valid & ~near_rem
    shape = (n_ep, slots_per_ep)
    n_keep = keep.reshape(shape).sum(1)
    n_keep_lamf = (lr.is_lamf & keep).reshape(shape).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac_away = np.where(n_keep >= 5, n_keep_lamf / n_keep, np.nan)
    ep_lamf[c] = {
        "lamf_n": lr.n_lamf, "valid_n": lr.n_valid, # slots per epoch
        "away_lamf_n": n_keep_lamf, "away_valid_n": n_keep, "away_frac": frac_away, # slots away from REMs
        "rms_pct": np.nanmedian(lr.rms_pct.reshape(shape), axis=1), # night percentile of slot RMS
        "ent_pct": np.nanmedian(lr.entropy_pct.reshape(shape), axis=1),# night percentile of slot spectral entropy
        "td_pct": np.nanmedian(lr.theta_delta_pct.reshape(shape), axis=1),  # night percentile of slot theta/delta
    }

results = score_rem_entry(rems, emg_rms, emg_pct, lamf, E, tune, manual, rules)
density = np.array([has_rem[max(0, i - DENSITY_HALF):i + DENSITY_HALF + 1].sum() for i in range(n_ep)])

# CSV 
cols = ["epoch", "clock", "elapsed", "score", "unsure", "n_rem", "rem_max_uv", "rem_max_sigma", "rem_density5",
        "emg_rms_uv", "emg_pct", "emg_tonic_uv", "emg_tonic_db", "emg_burst_db"]
for c in lamf:
    cols += [f"{c}_{k}" for k in ("lamf_n", "valid_n", "away_lamf_n", "away_valid_n", "away_frac",
                                  "rms_pct", "ent_pct", "td_pct")]
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(cols)
    for i in range(n_ep):
        b = by_ep[i]
        amax = max((e.values["amp_uv"] for e in b), default=np.nan)
        row = [i + 1, (rec.start + timedelta(seconds=i * E)).strftime("%H:%M:%S"), str(timedelta(seconds=int(i * E))),
               results[i].score, results[i].unsure, len(b), amax, amax / sigma if b else np.nan, density[i],
               emg_rms[i], emg_pct[i], tonic[i], tonic_db[i], burst_db[i]]
        for c in lamf:
            d = ep_lamf[c]
            row += [d["lamf_n"][i], d["valid_n"][i], d["away_lamf_n"][i], d["away_valid_n"][i], d["away_frac"][i],
                    d["rms_pct"][i], d["ent_pct"][i], d["td_pct"][i]]
        w.writerow([f"{v:.3f}" if isinstance(v, (float, np.floating)) else v for v in row])
print(f"\nwrote {out}")


# checks
def bp_100hz(v):
    q = max(1, int(round(fs / 100)))
    v = ss.decimate(v, q, ftype="iir", zero_phase=True) if q > 1 else v
    return ss.sosfiltfilt(ss.butter(2, [0.5, 8.0], "bandpass", fs=fs / q, output="sos"), v)

print(f"\nREM: {len(rems)} events in {int(has_rem.sum())}/{n_ep} epochs; eye noise sigma {sigma} uV, "
      f"min size {eye_info['min_amp_uv']} uV ({tune.rem_min_amp_sigma} sigma)")
t5, t95 = np.nanpercentile(tonic, [5, 95])
print(f"EMG tonic (median 1-s RMS): p5 {t5:.3f} uV, p95 {t95:.3f} uV -> range {20 * np.log10(t95 / t5):.1f} dB "
      f"(< 3 dB: tone not resolvable); epochs with a burst >= {BURST_DB:g} dB: {int(np.nansum(burst_db >= BURST_DB))}")
eye_diff = bp_100hz(sig["eog_right"] - sig["eog_left"])
ctx_bp = {}
for c, k in contacts.items():
    lr = lamf[c]
    valid = ~np.isnan(lr.rms_uv)
    r5, r95 = np.nanpercentile(lr.rms_uv, [5, 95])
    d5, d95 = np.nanpercentile(lr.theta_delta[valid & np.isfinite(lr.theta_delta)], [5, 95])
    near, away = lr.is_lamf[valid & near_rem], lr.is_lamf[valid & ~near_rem]
    ctx_bp[c] = bp_100hz(sig[k])
    r_eye = np.corrcoef(ctx_bp[c], eye_diff)[0, 1]
    print(f"CTX {c}: slot RMS range {20 * np.log10(r95 / r5):.1f} dB, theta/delta range {10 * np.log10(d95 / d5):.1f} dB | "
          f"LAMF pass near REMs {near.mean():.2f} ({near.size} slots) vs away {away.mean():.2f} ({away.size}) | "
          f"r with R-L {r_eye:+.2f}")
if len(ctx_bp) == 2:
    a, b = ctx_bp.values()
    print(f"CTX contacts r with each other (0.5-8 Hz): {np.corrcoef(a, b)[0, 1]:+.2f}")

# candidates: REMs, no EMG burst; rank by REM density, LAMF away from REMs (weakest contact), REM count, tonic EMG
cand = [i for i in range(n_ep) if has_rem[i] and not (burst_db[i] >= BURST_DB)]
def lamf_min(i):
    v = [ep_lamf[c]["away_frac"][i] for c in lamf]
    v = [x for x in v if not np.isnan(x)]
    return min(v) if v else -1.0
cand.sort(key=lambda i: (-density[i], -lamf_min(i), -len(by_ep[i]), tonic_db[i]))
print(f"\nR candidates: {len(cand)} epochs with REMs and no EMG burst; top {min(top_n, len(cand))}:")
hdr = f"{'epoch':>5s} {'clock':>8s} {'nREM':>4s} {'maxσ':>5s} {'dens':>4s} {'tonic dB':>8s} {'burst dB':>8s}  " + \
      "  ".join(f"{c + ' away':>12s}" for c in lamf) + "  score"
print(hdr)
for i in cand[:top_n]:
    b = by_ep[i]
    amax = max(e.values["amp_uv"] for e in b)
    lam = "  ".join(f"{ep_lamf[c]['away_lamf_n'][i]:>5d}/{ep_lamf[c]['away_valid_n'][i]:<2d} {ep_lamf[c]['away_frac'][i]:4.2f}"
                    if not np.isnan(ep_lamf[c]["away_frac"][i]) else f"{'n/a':>12s}" for c in lamf)
    print(f"{i + 1:5d} {(rec.start + timedelta(seconds=i * E)).strftime('%H:%M:%S'):>8s} {len(b):4d} "
          f"{amax / sigma:5.1f} {density[i]:4d} {tonic_db[i]:8.1f} {burst_db[i]:8.1f}  {lam}  "
          f"{results[i].score or results[i].unsure or '-'}")