"""
The ZI demographic models, as demes graphs.

Same definitions as in exploratory/constant_size_test.py and exploratory/size_change_test.py.
The ghost models are fit (scripts in exploratory/) in ghost_migration_test.py, ghost_pulse_test.py, ghost_size_change_test.py,
ghost_pulse_size_change_test.py, ghost_pulse_mig_test.py and
ghost_pulse_mig_size_change_test.py. Kept here
too so other scripts (e.g. sfs_fit.py) can build the models without running
the LD fitting scripts.
"""
from typing import Dict, Optional

import demes


def constant_size_model(sampled: Dict[str, float], cfg: Optional[Dict] = None) -> demes.Graph:
    """One population that stays the same size forever. Only parameter: N_ANC."""
    b = demes.Builder()
    b.add_deme("ZI", epochs=[dict(start_size=float(sampled["N_ANC"]), end_time=0)])
    return b.resolve()


def size_change_model(sampled: Dict[str, float], cfg: Optional[Dict] = None) -> demes.Graph:
    """Size N_ANC until T_change generations ago, then size N_recent until today."""
    b = demes.Builder()
    b.add_deme("ZI", epochs=[
        dict(start_size=float(sampled["N_ANC"]), end_time=float(sampled["T_change"])),
        dict(start_size=float(sampled["N_recent"]), end_time=0),
    ])
    return b.resolve()


def ghost_migration_model(sampled: Dict[str, float], cfg: Optional[Dict] = None) -> demes.Graph:
    """
    ZI stays at size N_ANC the whole time. T_split generations ago an unsampled
    "ghost" population of size N_ghost splits off from ZI, and from then until today
    a fraction m of ZI's genes each generation come from the ghost (ghost -> ZI only).
    """
    T_split = float(sampled["T_split"])
    b = demes.Builder(time_units="generations")
    b.add_deme("ZI", epochs=[dict(start_size=float(sampled["N_ANC"]), end_time=0)])
    b.add_deme("ghost", ancestors=["ZI"], start_time=T_split,
               epochs=[dict(start_size=float(sampled["N_ghost"]), end_time=0)])
    b.add_migration(source="ghost", dest="ZI", rate=float(sampled["m"]),
                    start_time=T_split, end_time=0)
    return b.resolve()


def ghost_size_change_model(sampled: Dict[str, float], cfg: Optional[Dict] = None) -> demes.Graph:
    """
    The ghost-migration model, plus one size change in ZI: ZI has size N_ANC until
    T_change generations ago, then N_recent until today. T_split generations ago a
    ghost of size N_ghost splits off from ZI and sends ZI a fraction m of its genes
    each generation until today (ghost -> ZI only). T_change and T_split are separate:
    the size change can be before or after the split.
    """
    T_split = float(sampled["T_split"])
    b = demes.Builder(time_units="generations")
    b.add_deme("ZI", epochs=[
        dict(start_size=float(sampled["N_ANC"]), end_time=float(sampled["T_change"])),
        dict(start_size=float(sampled["N_recent"]), end_time=0),
    ])
    b.add_deme("ghost", ancestors=["ZI"], start_time=T_split,
               epochs=[dict(start_size=float(sampled["N_ghost"]), end_time=0)])
    b.add_migration(source="ghost", dest="ZI", rate=float(sampled["m"]),
                    start_time=T_split, end_time=0)
    return b.resolve()


def ghost_pulse_model(sampled: Dict[str, float], cfg: Optional[Dict] = None) -> demes.Graph:
    """
    ZI stays at size N_ANC the whole time. T_split generations ago a ghost of size
    N_ghost splits off from ZI. At one moment, T_pulse = u * T_split generations ago,
    a fraction f of ZI's genes are replaced by ghost genes (one pulse, ghost -> ZI).
    No continuous migration. u (0 to 1) keeps the pulse after the split: the pulse is
    a fraction u of the way back from today to the split.
    """
    T_split = float(sampled["T_split"])
    b = demes.Builder(time_units="generations")
    b.add_deme("ZI", epochs=[dict(start_size=float(sampled["N_ANC"]), end_time=0)])
    b.add_deme("ghost", ancestors=["ZI"], start_time=T_split,
               epochs=[dict(start_size=float(sampled["N_ghost"]), end_time=0)])
    b.add_pulse(sources=["ghost"], dest="ZI", time=float(sampled["u"]) * T_split,
                proportions=[float(sampled["f"])])
    return b.resolve()


def ghost_pulse_size_change_model(sampled: Dict[str, float], cfg: Optional[Dict] = None) -> demes.Graph:
    """
    The ghost-pulse model, plus one size change in ZI: ZI has size N_ANC until
    T_change generations ago, then N_recent until today. T_split generations ago a
    ghost of size N_ghost splits off from ZI; at T_pulse = u * T_split generations ago
    a fraction f of ZI's genes are replaced by ghost genes (one pulse, ghost -> ZI).
    No continuous migration. T_change is separate from T_split and T_pulse.
    """
    T_split = float(sampled["T_split"])
    b = demes.Builder(time_units="generations")
    b.add_deme("ZI", epochs=[
        dict(start_size=float(sampled["N_ANC"]), end_time=float(sampled["T_change"])),
        dict(start_size=float(sampled["N_recent"]), end_time=0),
    ])
    b.add_deme("ghost", ancestors=["ZI"], start_time=T_split,
               epochs=[dict(start_size=float(sampled["N_ghost"]), end_time=0)])
    b.add_pulse(sources=["ghost"], dest="ZI", time=float(sampled["u"]) * T_split,
                proportions=[float(sampled["f"])])
    return b.resolve()


def ghost_pulse_mig_size_change_model(sampled: Dict[str, float], cfg: Optional[Dict] = None) -> demes.Graph:
    """
    The ghost pulse + size-change model, plus continuous migration: ZI has size N_ANC
    until T_change generations ago, then N_recent until today. T_split generations ago
    a ghost of size N_ghost splits off from ZI. From then until today a fraction m of
    ZI's genes each generation come from the ghost, and at T_pulse = u * T_split
    generations ago a fraction f of ZI's genes are replaced by ghost genes in one
    pulse (all ghost -> ZI).
    """
    T_split = float(sampled["T_split"])
    b = demes.Builder(time_units="generations")
    b.add_deme("ZI", epochs=[
        dict(start_size=float(sampled["N_ANC"]), end_time=float(sampled["T_change"])),
        dict(start_size=float(sampled["N_recent"]), end_time=0),
    ])
    b.add_deme("ghost", ancestors=["ZI"], start_time=T_split,
               epochs=[dict(start_size=float(sampled["N_ghost"]), end_time=0)])
    b.add_migration(source="ghost", dest="ZI", rate=float(sampled["m"]),
                    start_time=T_split, end_time=0)
    b.add_pulse(sources=["ghost"], dest="ZI", time=float(sampled["u"]) * T_split,
                proportions=[float(sampled["f"])])
    return b.resolve()


# Earliest allowed pulse time (generations ago) in the w version below. 100 keeps the
# SFS fit's pulse (477 gens) inside the range, and is still 2 generations in a SLiM run
# scaled by Q = 50 (a pulse is instantaneous, so that is enough).
T_PULSE_FLOOR = 100.0


def pulse_time_from_w(w: float, T_split: float) -> float:
    """
    T_pulse for the w version: w = 0 puts the pulse at T_PULSE_FLOOR, w = 1 at the split,
    spread evenly on a log scale in between:
        log(T_pulse) = log(T_PULSE_FLOOR) + w * (log(T_split) - log(T_PULSE_FLOOR))
    Every w in [0, 1] gives a valid pulse (after the split), so nothing has to be rejected.
    Needs T_split > T_PULSE_FLOOR.
    """
    return T_PULSE_FLOOR * (float(T_split) / T_PULSE_FLOOR) ** float(w)


def ghost_pulse_mig_size_change_w_model(sampled: Dict[str, float], cfg: Optional[Dict] = None) -> demes.Graph:
    """
    Same history as ghost_pulse_mig_size_change_model, but the pulse time is set by w
    instead of u: T_pulse = pulse_time_from_w(w, T_split), so the earliest allowed pulse
    is a fixed T_PULSE_FLOOR generations ago, whatever T_split is.
    """
    T_split = float(sampled["T_split"])
    b = demes.Builder(time_units="generations")
    b.add_deme("ZI", epochs=[
        dict(start_size=float(sampled["N_ANC"]), end_time=float(sampled["T_change"])),
        dict(start_size=float(sampled["N_recent"]), end_time=0),
    ])
    b.add_deme("ghost", ancestors=["ZI"], start_time=T_split,
               epochs=[dict(start_size=float(sampled["N_ghost"]), end_time=0)])
    b.add_migration(source="ghost", dest="ZI", rate=float(sampled["m"]),
                    start_time=T_split, end_time=0)
    b.add_pulse(sources=["ghost"], dest="ZI", time=pulse_time_from_w(sampled["w"], T_split),
                proportions=[float(sampled["f"])])
    return b.resolve()


def two_pulse_model(sampled: Dict[str, float], cfg: Optional[Dict] = None) -> demes.Graph:
    """
    Nate's two-pulse ghost model (ghost_ld/ghost_models.py, ghost_2pulse_nate), with ZI
    as the sampled population and N_ZI for his N_CO. ZI has size N_ANC until the ghost
    splits off at T_split, then N_ZI until today; the ghost has size N_ghost. Two pulses
    from the ghost into ZI: the recent one, fraction f at T1 = u * T_split, and an older
    one, fraction f2 at T2 = T1 + v * (T_split - T1) (between the recent pulse and the
    split, so the two can't swap). No continuous migration.
    """
    T_split = float(sampled["T_split"])
    T1 = float(sampled["u"]) * T_split
    T2 = T1 + float(sampled["v"]) * (T_split - T1)
    b = demes.Builder(time_units="generations")
    b.add_deme("ZI", epochs=[dict(start_size=float(sampled["N_ANC"]), end_time=T_split),
                             dict(start_size=float(sampled["N_ZI"]), end_time=0)])
    b.add_deme("ghost", ancestors=["ZI"], start_time=T_split,
               epochs=[dict(start_size=float(sampled["N_ghost"]), end_time=0)])
    b.add_pulse(sources=["ghost"], dest="ZI", time=T2, proportions=[float(sampled["f2"])])
    b.add_pulse(sources=["ghost"], dest="ZI", time=T1, proportions=[float(sampled["f"])])
    return b.resolve()


def ghost_pulse_mig_model(sampled: Dict[str, float], cfg: Optional[Dict] = None) -> demes.Graph:
    """
    ZI stays at size N_ANC the whole time. T_split generations ago a ghost of size
    N_ghost splits off from ZI. From then until today a fraction m of ZI's genes each
    generation come from the ghost, and at T_pulse = u * T_split generations ago a
    fraction f of ZI's genes are replaced by ghost genes in one pulse (all ghost -> ZI).
    The pulse + migration + size-change model without the size change.
    """
    T_split = float(sampled["T_split"])
    b = demes.Builder(time_units="generations")
    b.add_deme("ZI", epochs=[dict(start_size=float(sampled["N_ANC"]), end_time=0)])
    b.add_deme("ghost", ancestors=["ZI"], start_time=T_split,
               epochs=[dict(start_size=float(sampled["N_ghost"]), end_time=0)])
    b.add_migration(source="ghost", dest="ZI", rate=float(sampled["m"]),
                    start_time=T_split, end_time=0)
    b.add_pulse(sources=["ghost"], dest="ZI", time=float(sampled["u"]) * T_split,
                proportions=[float(sampled["f"])])
    return b.resolve()


# name used in results/<name>/  ->  (model function, parameter order; N_ANC first)
MODELS = {
    "constant_size": (constant_size_model, ["N_ANC"]),
    "size_change": (size_change_model, ["N_ANC", "N_recent", "T_change"]),
    "ghost_migration": (ghost_migration_model, ["N_ANC", "N_ghost", "T_split", "m"]),
    "ghost_pulse": (ghost_pulse_model, ["N_ANC", "N_ghost", "T_split", "u", "f"]),
    "ghost_pulse_size_change": (ghost_pulse_size_change_model,
                                ["N_ANC", "N_recent", "T_change", "N_ghost", "T_split", "u", "f"]),
    "ghost_pulse_mig_size_change": (ghost_pulse_mig_size_change_model,
                                    ["N_ANC", "N_recent", "T_change", "N_ghost", "T_split", "u", "f", "m"]),
    "ghost_pulse_mig_size_change_w": (ghost_pulse_mig_size_change_w_model,
                                      ["N_ANC", "N_recent", "T_change", "N_ghost", "T_split", "w", "f", "m"]),
    "two_pulse": (two_pulse_model, ["N_ANC", "N_ZI", "N_ghost", "T_split", "u", "f", "f2", "v"]),
    "ghost_pulse_mig": (ghost_pulse_mig_model, ["N_ANC", "N_ghost", "T_split", "u", "f", "m"]),
    "ghost_size_change": (ghost_size_change_model,
                          ["N_ANC", "N_recent", "T_change", "N_ghost", "T_split", "m"]),
}
