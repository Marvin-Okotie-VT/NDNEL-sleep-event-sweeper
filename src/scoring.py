"""Per-epoch scoring.

Rule R.A (entry): REMs + low chin EMG, with frontal LAMF as a supporting check. K-complex/spindle
checks, continuation and look-back are not implemented yet, so epochs of R without REMs are not scored.
"""
from dataclasses import dataclass, field

from .config import DetectorTuning, ManualCriteria, RemRules


@dataclass
class EpochResult:
    epoch: int                 
    start_s: float             # seconds from recording start
    rems: list = field(default_factory=list)   # REM events whose onset falls in this epoch
    emg_rms_uv: float = 0.0
    emg_pct: float = 0.0
    emg_status: str = ""       # low | borderline | not low
    lamf: dict = field(default_factory=dict)   # contact -> (LAMF slots, slots with data, status)
    lamf_status: str = ""      # yes | borderline | no ("" = not checked: no frontal channel or no data)
    score: str = ""
    unsure: str = ""
    rem_text: str = ""         
    emg_text: str = ""
    lamf_text: str = ""
    notes: str = ""


def _ordinal(x: float) -> str:
    n = int(round(x))
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _rem_text(rems, epoch_start_s, max_listed=5):
    parts = [f"{e.onset_s - epoch_start_s:.1f}s ({e.values['amp_uv']:.0f}uV, {e.values['rise_ms']}ms)"
             for e in rems[:max_listed]]
    more = f" +{len(rems) - max_listed} more" if len(rems) > max_listed else ""
    return f"{len(rems)}: " + ", ".join(parts) + more


def _contact_status(n_lamf: int, n_valid: int, tune: DetectorTuning, manual: ManualCriteria) -> str:
    """yes = LAMF in more than half the slots; borderline = up to lamf_unsure_slots short."""
    if n_valid == 0:
        return "no data"
    need = int(manual.majority * n_valid) + 1          # strictly more than half: 8 of 15
    if n_lamf >= need:
        return "yes"
    if n_lamf >= need - tune.lamf_unsure_slots:
        return "borderline"
    return "no"


def _epoch_status(statuses: list) -> str:
    """yes = every contact yes; borderline = one contact yes, or every contact at least borderline."""
    if not statuses:
        return ""
    if all(s == "yes" for s in statuses):
        return "yes"
    if "yes" in statuses or all(s == "borderline" for s in statuses):
        return "borderline"
    return "no"


def score_rem_entry(rem_events, emg_rms, emg_pct, lamf: dict, epoch_s, tune=DetectorTuning(),
                    manual=ManualCriteria(), rules=RemRules()):
    """One result per epoch

    lamf: contact name -> LamfResult (empty dict = no frontal channel, LAMF not checked)

    Score "R"         : >= 1 REM, chin EMG low, LAMF yes (or not checked)
    Unsure_Score "R?" : >= 1 REM, chin EMG low or borderline, and chin EMG borderline or LAMF not yes
                        (LAMF no -> not R instead when rules.lamf_fail_blocks_r)
    blank             : no REMs, or REMs with chin EMG not low (REMs with normal/high chin EMG = W)
    Chin EMG and CTX LAMF text is filled for every epoch; REM text only where there are REMs.
    """
    n = len(emg_rms)
    for name, lr in lamf.items():
        if len(lr.lamf) != n:
            raise ValueError(f"LAMF for {name} has {len(lr.lamf)} epochs, chin EMG has {n}")
    results = [EpochResult(i + 1, i * epoch_s, emg_rms_uv=float(emg_rms[i]), emg_pct=float(emg_pct[i]))
               for i in range(n)]

    for ev in rem_events:
        i = int(ev.onset_s // epoch_s)
        if i < n:
            results[i].rems.append(ev)

    for r in results:
        i = r.epoch - 1
        if r.emg_pct <= tune.emg_low_pct:
            r.emg_status = "low"
        elif r.emg_pct <= tune.emg_unsure_pct:
            r.emg_status = "borderline"
        else:
            r.emg_status = "not low"
        r.emg_text = f"{r.emg_rms_uv:.2f}uV ({_ordinal(r.emg_pct)} pct), {r.emg_status}"

        for name, lr in lamf.items():
            a, b = int(lr.n_lamf[i]), int(lr.n_valid[i])
            r.lamf[name] = (a, b, _contact_status(a, b, tune, manual))
        r.lamf_status = _epoch_status([s for _, _, s in r.lamf.values() if s != "no data"])
        if len(r.lamf) == 1:
            name, (a, b, _) = next(iter(r.lamf.items()))
            r.lamf_text = f"{r.lamf_status or 'no data'}: {name} {a}/{b}"
        elif r.lamf:
            r.lamf_text = f"{r.lamf_status or 'no data'}: " + ", ".join(
                f"{name} {a}/{b} {s}" for name, (a, b, s) in r.lamf.items())

        if not r.rems:
            continue
        r.rem_text = _rem_text(r.rems, r.start_s)
        if r.emg_status == "not low":
            continue                                          # REMs with normal/high chin EMG = W
        lamf_ok = not rules.lamf_in_score or r.lamf_status in ("yes", "")
        if rules.lamf_in_score and rules.lamf_fail_blocks_r and r.lamf_status == "no":
             continue
        if r.emg_status == "low" and lamf_ok:
            r.score = "R"
        else:
            r.unsure = "R?"
    return results