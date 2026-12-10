# src/demes_models.py
"""
Demes demographic models
Defined as functions that accept a dict of sampled parameters (float) and return a demes.Graph.
"""

from __future__ import annotations
import math
from typing import Dict, Optional
import demes
import numpy as np

"""
Just ensure before each demes model that all the params are in the dict.
We could be passing in parameters that are named differently. 
"""


def bottleneck_model(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:

    b = demes.Builder()
    b.add_deme(
        "ANC",
        epochs=[
            dict(
                start_size=float(sampled["N0"]),
                end_time=float(sampled["t_bottleneck_start"]),
            ),
            dict(
                start_size=float(sampled["N_bottleneck"]),
                end_time=float(sampled["t_bottleneck_end"]),
            ),
            dict(start_size=float(sampled["N_recover"]), end_time=0),
        ],
    )
    return b.resolve()


def IM_symmetric_model(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    """
    Split + symmetric migration (YRI/CEU), but *no separate ancestral-only deme*.
    YRI carries the ancestral epoch pre-split; CEU branches off at T_split.

    This keeps the first deme ("YRI") extant at time 0 => pop0 is extant after msprime.from_demes().
    """

    required_keys = ["N_anc", "N_YRI", "N_CEU", "m", "T_split"]
    for k in required_keys:
        assert k in sampled, f"Missing required key: {k}"

    N0 = float(sampled["N_anc"])
    N1 = float(sampled["N_YRI"])
    N2 = float(sampled["N_CEU"])
    T = float(sampled["T_split"])
    m = float(sampled["m"])

    assert T > 0, "T_split must be > 0"

    b = demes.Builder(time_units="generations", generation_time=1)

    # Root extant deme YRI:
    #   - from present back to T: size N1
    #   - older than T: ancestral size N0
    b.add_deme(
        "YRI",
        epochs=[
            dict(start_size=N0, end_time=T),  # older epoch (ancestral)
            dict(start_size=N1, end_time=0),  # recent epoch (modern)
        ],
    )

    # CEU branches off at split time
    b.add_deme(
        "CEU",
        ancestors=["YRI"],
        start_time=T,
        epochs=[dict(start_size=N2, end_time=0)],
    )

    # Symmetric migration AFTER split (times when both exist: [0, T])
    if m > 0:
        b.add_migration(source="YRI", dest="CEU", rate=m, start_time=T, end_time=0)
        b.add_migration(source="CEU", dest="YRI", rate=m, start_time=T, end_time=0)

    return b.resolve()


def IM_asymmetric_model(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    """
    Split + asymmetric migration (two rates), but *no separate ancestral-only deme*.
    YRI carries the ancestral epoch pre-split; CEU branches off at T_split.

    This keeps the first deme ("YRI") extant at time 0 => pop0 is extant after msprime.from_demes().

    Required keys (preferred):
      - N_anc, N_YRI, N_CEU, T_split, m_YRI_CEU, m_CEU_YRI

    Backward-compatible aliases are supported (see parsing below).
    """

    # ---- parameter parsing (with aliases) ----
    N0 = float(sampled.get("N_anc", sampled.get("N0")))
    N1 = float(sampled.get("N_YRI", sampled.get("N1")))
    N2 = float(sampled.get("N_CEU", sampled.get("N2")))

    T = float(sampled.get("T_split", sampled.get("t_split")))

    # directional migration rates
    m12 = float(sampled.get("m_YRI_CEU", sampled.get("m12", 0.0)))  # YRI -> CEU
    m21 = float(sampled.get("m_CEU_YRI", sampled.get("m21", 0.0)))  # CEU -> YRI

    assert T > 0, "T_split must be > 0"
    assert N0 > 0 and N1 > 0 and N2 > 0, "Population sizes must be > 0"
    assert m12 >= 0 and m21 >= 0, "Migration rates must be >= 0"

    # ---- build demes graph (IM_symmetric-style: no 'ANC' deme) ----
    b = demes.Builder(time_units="generations", generation_time=1)

    # Root extant deme YRI:
    #   - from present back to T: size N1
    #   - older than T: ancestral size N0
    b.add_deme(
        "YRI",
        epochs=[
            dict(start_size=N0, end_time=T),  # ancestral epoch (older than split)
            dict(start_size=N1, end_time=0),  # modern epoch
        ],
    )

    # CEU branches off at split time
    b.add_deme(
        "CEU",
        ancestors=["YRI"],
        start_time=T,
        epochs=[dict(start_size=N2, end_time=0)],
    )

    # Asymmetric migration AFTER split only (when both demes exist: [0, T])
    if m12 > 0:
        b.add_migration(source="YRI", dest="CEU", rate=m12, start_time=T, end_time=0)
    if m21 > 0:
        b.add_migration(source="CEU", dest="YRI", rate=m21, start_time=T, end_time=0)

    return b.resolve()


def drosophila_three_epoch(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    """
    Demes equivalent of stdpopsim OutOfAfrica_2L06 (Li & Stephan 2006),
    using your parameter names.

    Matches msprime events:
      - AFR: size AFR from 0..T_AFR_expansion, then size N0 older than T_AFR_expansion.
      - EUR: size EUR_recover from 0..T_EUR_expansion, then size EUR_bottleneck from
             T_EUR_expansion..T_split, then merges into AFR at T_split.
    """

    # AFR sizes — accept both current names (N_ANC, N_AFR) and legacy short names (N0, AFR)
    N0 = float(sampled.get("N_ANC", sampled.get("N0")))
    AFR = float(sampled.get("N_AFR", sampled.get("AFR")))

    # EUR sizes — accept both current names and legacy short names
    EUR_bottleneck = float(
        sampled.get("N_EUR_bottleneck", sampled.get("EUR_bottleneck"))
    )
    EUR_recover = float(sampled.get("N_EUR_recover", sampled.get("EUR_recover")))

    # Times (backward, generations) — names unchanged between versions
    T_AFR_expansion = float(sampled["T_AFR_expansion"])
    T_split = float(sampled["T_AFR_EUR_split"])
    T_EUR_exp = float(sampled["T_EUR_expansion"])

    if not (T_AFR_expansion > T_split > T_EUR_exp > 0):
        raise ValueError(
            "Need T_AFR_expansion > T_AFR_EUR_split > T_EUR_expansion > 0, got: "
            f"{T_AFR_expansion=}, {T_split=}, {T_EUR_exp=}"
        )

    b = demes.Builder()

    # IMPORTANT: epochs are oldest -> youngest, and youngest must end_time=0.
    b.add_deme(
        "CO",
        epochs=[
            dict(start_size=N0, end_time=T_AFR_expansion),
            dict(start_size=AFR, end_time=0),
        ],
    )

    b.add_deme(
        "FR",
        ancestors=["CO"],
        start_time=T_split,
        epochs=[
            dict(start_size=EUR_bottleneck, end_time=T_EUR_exp),
            dict(start_size=EUR_recover, end_time=0),
        ],
    )

    return b.resolve()


def IM_FR_grows_model(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    """
    CO trunk carries the ancestral epoch implicitly, then splits to FR at time T.
    Migration between CO and FR (forward-time rates), with optional growth in FR.

    Deme names: 'CO' and 'FR'.

    Parameters (preferred names):
    - N_CO:    CO size (0..T), constant.
    - N_FR1:   FR size at present (time 0).
    - G_FR:    FR growth rate (if provided); used to infer N_FR0 at time T.
              If G_FR not provided, you can provide N_FR0 explicitly, else no growth.
    - N_ANC:   ancestral size (older than T; the trunk before split).
    - m_CO_FR: migration CO -> FR (forward time).
    - m_FR_CO: migration FR -> CO (forward time).
    - T:       split time (generations ago, backward-time).
    """

    # --- pull params with your fallbacks ---
    N_CO = float(sampled.get("N_CO", sampled.get("N1")))
    N_FR1 = float(sampled.get("N_FR1", sampled.get("N2")))
    N_ANC = float(sampled.get("N_ANC", sampled.get("N0")))
    m_CO_FR = float(sampled.get("m_CO_FR", 0.0))
    m_FR_CO = float(sampled.get("m_FR_CO", 0.0))
    T = float(sampled.get("T", sampled.get("T_split")))

    # --- basic validation (helps catch silent weirdness) ---
    if not (T > 0):
        raise ValueError(f"Need T > 0 (generations ago). Got {T=}.")
    for name, val in [("N_CO", N_CO), ("N_FR1", N_FR1), ("N_ANC", N_ANC)]:
        if not (val > 0):
            raise ValueError(f"Need {name} > 0. Got {val}.")
    for name, val in [("m_CO_FR", m_CO_FR), ("m_FR_CO", m_FR_CO)]:
        if val < 0:
            raise ValueError(f"Need {name} >= 0. Got {val}.")

    # --- handle FR growth ---
    # Need N_FR0 = size at split time T (backward-time). Present size is N_FR1 at time 0.
    if "G_FR" in sampled:
        G_FR = float(sampled["G_FR"])
        # If forward-time growth rate is G_FR, then going backward T gens:
        # N_FR0 = N_FR1 * exp(-G_FR * T)
        N_FR0 = N_FR1 * np.exp(-G_FR * T)
    elif "N_FR0" in sampled:
        N_FR0 = float(sampled["N_FR0"])
    else:
        N_FR0 = N_FR1

    if not (N_FR0 > 0):
        raise ValueError(f"Need N_FR0 > 0 (inferred or provided). Got {N_FR0=}.")

    b = demes.Builder()

    # CO is the trunk population:
    # - older than T: size N_ANC
    # - from T to present: size N_CO
    #
    # IMPORTANT: epochs are ordered oldest -> youngest; youngest must end_time=0.
    b.add_deme(
        "CO",
        epochs=[
            dict(start_size=N_ANC, end_time=T),  # older trunk (implicit ANC)
            dict(start_size=N_CO, end_time=0),  # CO after split to present
        ],
    )

    # FR splits off at time T from CO (so CO is the ancestor).
    # If FR has growth, encode via start_size at T and end_size at 0.
    b.add_deme(
        "FR",
        ancestors=["CO"],
        start_time=T,
        epochs=[dict(start_size=N_FR0, end_size=N_FR1, end_time=0)],
    )

    # Migration (forward-time semantics in demes)
    # Only applies when both demes exist (i.e., after split).
    if m_CO_FR > 0:
        b.add_migration(source="CO", dest="FR", rate=m_CO_FR)
    if m_FR_CO > 0:
        b.add_migration(source="FR", dest="CO", rate=m_FR_CO)

    return b.resolve()


def IM_both_grow_model(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    """
    CO trunk carries the ancestral epoch implicitly, then splits to FR at time T.
    Migration between CO and FR (forward-time rates), with optional exponential
    growth in both CO and FR after the split.

    Deme names: 'CO' and 'FR'.

    Parameters:
    - N_CO1:   CO size at present (time 0).
    - G_CO:    CO forward-time growth rate (optional); infers N_CO0 = N_CO1 * exp(-G_CO * T).
               If absent, provide N_CO0 explicitly, else CO is constant post-split.
    - N_CO0:   CO size at split time T (explicit alternative to G_CO).
    - N_FR1:   FR size at present (time 0).
    - G_FR:    FR forward-time growth rate (optional); infers N_FR0 = N_FR1 * exp(-G_FR * T).
               If absent, provide N_FR0 explicitly, else FR is constant post-split.
    - N_FR0:   FR size at split time T (explicit alternative to G_FR).
    - N_ANC:   ancestral size (older than T; the trunk before split).
    - m_CO_FR: migration CO -> FR (forward time).
    - m_FR_CO: migration FR -> CO (forward time).
    - T:       split time (generations ago, backward-time).
    """

    N_CO1 = float(sampled.get("N_CO1", sampled.get("N_CO", sampled.get("N1"))))
    N_FR1 = float(sampled.get("N_FR1", sampled.get("N2")))
    N_ANC = float(sampled.get("N_ANC", sampled.get("N0")))
    m_CO_FR = float(sampled.get("m_CO_FR", 0.0))
    m_FR_CO = float(sampled.get("m_FR_CO", 0.0))
    T = float(sampled.get("T", sampled.get("T_split")))

    if not (T > 0):
        raise ValueError(f"Need T > 0 (generations ago). Got {T=}.")
    for name, val in [("N_CO1", N_CO1), ("N_FR1", N_FR1), ("N_ANC", N_ANC)]:
        if not (val > 0):
            raise ValueError(f"Need {name} > 0. Got {val}.")
    for name, val in [("m_CO_FR", m_CO_FR), ("m_FR_CO", m_FR_CO)]:
        if val < 0:
            raise ValueError(f"Need {name} >= 0. Got {val}.")

    # CO growth: N_CO0 = size at split (backward), N_CO1 = size at present
    if "G_CO" in sampled:
        G_CO = float(sampled["G_CO"])
        N_CO0 = N_CO1 * np.exp(-G_CO * T)
    elif "N_CO0" in sampled:
        N_CO0 = float(sampled["N_CO0"])
    else:
        N_CO0 = N_CO1

    if not (N_CO0 > 0):
        raise ValueError(f"Need N_CO0 > 0 (inferred or provided). Got {N_CO0=}.")

    # FR growth: N_FR0 = size at split (backward), N_FR1 = size at present
    if "G_FR" in sampled:
        G_FR = float(sampled["G_FR"])
        N_FR0 = N_FR1 * np.exp(-G_FR * T)
    elif "N_FR0" in sampled:
        N_FR0 = float(sampled["N_FR0"])
    else:
        N_FR0 = N_FR1

    if not (N_FR0 > 0):
        raise ValueError(f"Need N_FR0 > 0 (inferred or provided). Got {N_FR0=}.")

    b = demes.Builder()

    # CO trunk:
    # - older than T: size N_ANC
    # - from T to present: grows from N_CO0 -> N_CO1
    b.add_deme(
        "CO",
        epochs=[
            dict(start_size=N_ANC, end_time=T),
            dict(start_size=N_CO0, end_size=N_CO1, end_time=0),
        ],
    )

    # FR splits off at time T from CO; grows from N_FR0 -> N_FR1
    b.add_deme(
        "FR",
        ancestors=["CO"],
        start_time=T,
        epochs=[dict(start_size=N_FR0, end_size=N_FR1, end_time=0)],
    )

    if m_CO_FR > 0:
        b.add_migration(source="CO", dest="FR", rate=m_CO_FR)
    if m_FR_CO > 0:
        b.add_migration(source="FR", dest="CO", rate=m_FR_CO)

    return b.resolve()


def IM_both_grow_from_ancestor_model(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    """
    Same as IM_both_grow_model, except CO starts at the ancestral size: CO is
    the ancestral population continuing through the split, growing
    exponentially from N_ANC (at time T) to N_CO1 (present). No N_CO0 parameter.

    Deme names: 'CO' and 'FR'.

    Parameters:
    - N_ANC:   ancestral size (older than T), and CO's size at the split.
    - N_CO1:   CO size at present (time 0).
    - N_FR0:   FR size at split time T.
    - N_FR1:   FR size at present (time 0).
    - m_CO_FR: migration CO -> FR (forward time).
    - m_FR_CO: migration FR -> CO (forward time).
    - T:       split time (generations ago, backward-time).
    """
    if "N_CO0" in sampled or "G_CO" in sampled:
        raise ValueError("IM_both_grow_from_ancestor has no N_CO0/G_CO: CO starts at N_ANC.")
    N_ANC = float(sampled.get("N_ANC", sampled.get("N0")))
    return IM_both_grow_model({**sampled, "N_CO0": N_ANC}, cfg)


def IM_ZI_FR_model(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    """
    IM_both_grow_from_ancestor for Zambia (ZI) and France (FR) instead of CO/FR.
    Same shape: ZI is the ancestral population continuing through the split,
    growing exponentially from N_ANC (at time T) to N_ZI1 (present); FR splits
    off ZI at time T and grows from N_FR0 to N_FR1; migration both ways.

    Deme names: 'ZI' and 'FR'.

    Parameters:
    - N_ANC:   ancestral size (older than T), and ZI's size at the split.
    - N_ZI1:   ZI size at present (time 0).
    - N_FR0:   FR size at split time T.
    - N_FR1:   FR size at present (time 0).
    - m_ZI_FR: migration ZI -> FR (forward time).
    - m_FR_ZI: migration FR -> ZI (forward time).
    - T:       split time (generations ago, backward-time).
    """
    N_ANC = float(sampled["N_ANC"])
    N_ZI1 = float(sampled["N_ZI1"])
    N_FR0 = float(sampled["N_FR0"])
    N_FR1 = float(sampled["N_FR1"])
    m_ZI_FR = float(sampled.get("m_ZI_FR", 0.0))
    m_FR_ZI = float(sampled.get("m_FR_ZI", 0.0))
    T = float(sampled["T"])

    if not (T > 0):
        raise ValueError(f"Need T > 0 (generations ago). Got {T=}.")
    for name, val in [("N_ANC", N_ANC), ("N_ZI1", N_ZI1), ("N_FR0", N_FR0), ("N_FR1", N_FR1)]:
        if not (val > 0):
            raise ValueError(f"Need {name} > 0. Got {val}.")
    for name, val in [("m_ZI_FR", m_ZI_FR), ("m_FR_ZI", m_FR_ZI)]:
        if val < 0:
            raise ValueError(f"Need {name} >= 0. Got {val}.")

    b = demes.Builder()
    # ZI trunk: N_ANC before T, then grows N_ANC -> N_ZI1 from T to present
    b.add_deme(
        "ZI",
        epochs=[
            dict(start_size=N_ANC, end_time=T),
            dict(start_size=N_ANC, end_size=N_ZI1, end_time=0),
        ],
    )
    # FR splits off ZI at time T; grows N_FR0 -> N_FR1
    b.add_deme(
        "FR",
        ancestors=["ZI"],
        start_time=T,
        epochs=[dict(start_size=N_FR0, end_size=N_FR1, end_time=0)],
    )
    if m_ZI_FR > 0:
        b.add_migration(source="ZI", dest="FR", rate=m_ZI_FR)
    if m_FR_ZI > 0:
        b.add_migration(source="FR", dest="ZI", rate=m_FR_ZI)
    return b.resolve()


# Old names, still imported by the godambe_correction_LRT/ side analysis.
split_migration_growth_model = IM_FR_grows_model
split_migration_growth_both_model = IM_both_grow_model


def OOA_three_pop_model_simplified(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    """
    Minimal three-pop Out-of-Africa model (YRI–CEU–CHB), Gutenkunst-style.

    Deme names:
      - 'YRI' : African population (YRI-like)
      - 'CEU' : European population
      - 'CHB' : East Asian population
      - internal ancestor demes: 'ANC', 'OOA'

    Parameters expected in `sampled` (all in generations/Ne units):
      - N_anc     / N0        : ancestral size
      - N_YRI     / N1        : present-day YRI size
      - N_OOA                 : size of the out-of-Africa bottleneck pop
      - N_CEU     / N2        : present-day CEU size
      - N_CHB                 : present-day CHB size
      - T_AFR_OOA / T1        : time of AFR vs OOA split (YRI vs non-African)
      - T_OOA_EU_AS / T2      : time of OOA -> (CEU, CHB) split

    Any missing parameters fall back to simple, reasonable defaults.
    """

    # --- sizes ---
    N_anc = float(sampled.get("N_anc", sampled.get("N0", 10_000.0)))
    N_YRI = float(sampled.get("N_YRI", sampled.get("N1", 14_000.0)))
    N_OOA = float(sampled.get("N_OOA", 2_000.0))
    N_CEU = float(sampled.get("N_CEU", sampled.get("N2", 5_000.0)))
    N_CHB = float(sampled.get("N_CHB", 5_000.0))

    # --- times (generations backwards from present) ---
    T_africa_ooa = float(
        sampled.get("T_AFR_OOA", sampled.get("T1", 2_000.0))
    )  # AFR vs OOA split
    T_ooa_eu_as = float(
        sampled.get("T_OOA_EU_AS", sampled.get("T2", 1_000.0))
    )  # CEU vs CHB split from OOA

    if not (T_africa_ooa > T_ooa_eu_as >= 0):
        raise ValueError(
            "Require T_AFR_OOA > T_OOA_EU_AS >= 0 for OutOfAfrica_3G09 model."
        )

    b = demes.Builder(time_units="generations", generation_time=1)

    # Ancestral deme up to AFR/OOA split
    b.add_deme(
        "ANC",
        epochs=[dict(start_size=N_anc, end_time=T_africa_ooa)],
    )

    # YRI (African) splits from ANC at T_africa_ooa and persists to present
    b.add_deme(
        "YRI",
        ancestors=["ANC"],
        epochs=[dict(start_size=N_YRI, end_time=0)],
    )

    # OOA deme (non-African ancestor) from AFR/OOA split to EU/AS split
    b.add_deme(
        "OOA",
        ancestors=["ANC"],
        epochs=[dict(start_size=N_OOA, end_time=T_ooa_eu_as)],
    )

    # CEU and CHB descend from OOA at T_ooa_eu_as and persist to present
    b.add_deme(
        "CEU",
        ancestors=["OOA"],
        epochs=[dict(start_size=N_CEU, end_time=0)],
    )
    b.add_deme(
        "CHB",
        ancestors=["OOA"],
        epochs=[dict(start_size=N_CHB, end_time=0)],
    )

    return b.resolve()


def OOA_three_pop_Gutenkunst(
    sampled: Dict[str, float], cfg: Optional[Dict] = None
) -> demes.Graph:
    cfg = cfg or {}

    def getf(*keys: str, default: float) -> float:
        for k in keys:
            if k in sampled and sampled[k] is not None:
                return float(sampled[k])
        return float(default)

    # ---------------- sizes ----------------
    N_AFR_ancient = getf("N_AFR_ancient", "N_A", default=7300)
    N_AFR_recent = getf("N_AFR_recent", "N_AF", default=12300)
    N_OOA = getf("N_OOA", "N_B", default=2100)

    # Endpoint parameterization (NO growth rates)
    N_CEU_founder = getf("N_CEU_founder", "N_EU0", default=1000)
    N_CHB_founder = getf("N_CHB_founder", "N_AS0", default=510)

    N_CEU_present = getf("N_CEU_present", "N_CEU", default=29725)
    N_CHB_present = getf("N_CHB_present", "N_CHB", default=54090)

    # ---------------- times ----------------
    T_AFR_ancient_change = getf("T_AFR_ancient_change", "T_AF", default=220e3 / 25)
    T_AFR_OOA = getf("T_AFR_OOA", "T_B", default=140e3 / 25)
    T_OOA_EU_AS = getf("T_OOA_EU_AS", "T_EU_AS", default=21.2e3 / 25)

    if not (T_AFR_ancient_change > T_AFR_OOA > T_OOA_EU_AS >= 0):
        raise ValueError("Require T_AF > T_B > T_EU_AS >= 0")

    # ---------------- migration ----------------
    m_YRI_OOA = getf("m_YRI_OOA", "m_AF_B", default=25e-5)
    m_YRI_CEU = getf("m_YRI_CEU", "m_AF_EU", default=3e-5)
    m_YRI_CHB = getf("m_YRI_CHB", "m_AF_AS", default=1.9e-5)
    m_CEU_CHB = getf("m_CEU_CHB", "m_EU_AS", default=9.6e-5)

    b = demes.Builder(time_units="generations", generation_time=1)

    # ---------------- ancestor ----------------
    b.add_deme(
        "ANC",
        epochs=[dict(start_size=N_AFR_ancient, end_time=T_AFR_ancient_change)],
    )

    # ---------------- YRI ----------------
    b.add_deme(
        "YRI",
        ancestors=["ANC"],
        epochs=[
            dict(start_size=N_AFR_ancient, end_time=T_AFR_OOA),
            dict(start_size=N_AFR_recent, end_time=0),
        ],
    )

    # ---------------- OOA bottleneck ----------------
    b.add_deme(
        "OOA",
        ancestors=["YRI"],
        start_time=T_AFR_OOA,
        epochs=[dict(start_size=N_OOA, end_time=T_OOA_EU_AS)],
    )

    # ---------------- CEU / CHB (exponential via endpoints) ----------------
    b.add_deme(
        "CEU",
        ancestors=["OOA"],
        start_time=T_OOA_EU_AS,
        epochs=[
            dict(
                start_size=N_CEU_founder,
                end_size=N_CEU_present,
                end_time=0,
                size_function="exponential",
            )
        ],
    )

    b.add_deme(
        "CHB",
        ancestors=["OOA"],
        start_time=T_OOA_EU_AS,
        epochs=[
            dict(
                start_size=N_CHB_founder,
                end_size=N_CHB_present,
                end_time=0,
                size_function="exponential",
            )
        ],
    )

    # ---------------- migration ----------------
    b.add_migration(
        demes=["YRI", "CEU"], rate=m_YRI_CEU, start_time=T_OOA_EU_AS, end_time=0
    )
    b.add_migration(
        demes=["YRI", "CHB"], rate=m_YRI_CHB, start_time=T_OOA_EU_AS, end_time=0
    )
    b.add_migration(
        demes=["CEU", "CHB"], rate=m_CEU_CHB, start_time=T_OOA_EU_AS, end_time=0
    )

    b.add_migration(
        demes=["YRI", "OOA"],
        rate=m_YRI_OOA,
        start_time=T_AFR_OOA,
        end_time=T_OOA_EU_AS,
    )

    return b.resolve()
