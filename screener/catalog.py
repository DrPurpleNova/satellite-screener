"""Load a CelesTrak OMM JSON catalog into SGP4 satellite records."""

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, SatrecArray, jday
from sgp4 import omm

DEFAULT_PATH = Path("data/active.json")

# sgp4 stores the catalog number in the TLE "Alpha-5" format, which tops out
# at 339999 ("Z9999"). Since July 2026 CelesTrak assigns 6-digit numbers, so
# we keep the real id from the record and give sgp4 a placeholder above that
# limit (satnum is only a label: it does not affect the propagation).
SGP4_MAX_SATNUM = 339_999


@dataclass
class Catalog:
    """Valid satellites; all arrays are aligned (index i = same object)."""

    sats: SatrecArray       # all satellites at once (vectorized propagation)
    satrecs: list[Satrec]   # the same satellites one by one (single-object work)
    norad_ids: np.ndarray   # int64, shape (n,)
    names: np.ndarray       # str, shape (n,)
    epochs_jd: np.ndarray   # float64, shape (n,), element epoch as Julian date
    n_read: int             # records found in the file
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (name, reason)

    def __len__(self) -> int:
        return len(self.norad_ids)


def load_catalog(path: str | Path = DEFAULT_PATH) -> Catalog:
    """Read an OMM JSON file and build one Satrec per valid object."""
    with open(path, encoding="utf-8") as f:
        records = json.load(f)

    sats, ids, names, epochs = [], [], [], []
    skipped: list[tuple[str, str]] = []

    for rec in records:
        name = str(rec.get("OBJECT_NAME", "?")).strip()
        sat = Satrec()
        try:
            norad_id = int(rec["NORAD_CAT_ID"])
            if norad_id > SGP4_MAX_SATNUM:
                rec = {**rec, "NORAD_CAT_ID": 0}
            omm.initialize(sat, rec)
        except (KeyError, ValueError, TypeError) as exc:
            skipped.append((name, f"{type(exc).__name__}: {exc}"))
            continue
        if sat.error != 0:
            skipped.append((name, f"sgp4 init error {sat.error}"))
            continue
        sats.append(sat)
        ids.append(norad_id)  # not sat.satnum: see SGP4_MAX_SATNUM
        names.append(name)
        epochs.append(sat.jdsatepoch + sat.jdsatepochF)

    return Catalog(
        sats=SatrecArray(sats),
        satrecs=sats,
        norad_ids=np.array(ids, dtype=np.int64),
        names=np.array(names, dtype=str),
        epochs_jd=np.array(epochs, dtype=np.float64),
        n_read=len(records),
        skipped=skipped,
    )


def datetime_to_jd(t: datetime) -> float:
    """UTC datetime as a Julian date. A naive datetime is taken as UTC."""
    if t.tzinfo is not None:
        t = t.astimezone(timezone.utc)
    jd, fr = jday(t.year, t.month, t.day, t.hour, t.minute,
                  t.second + t.microsecond / 1e6)
    return jd + fr


def parse_utc(text: str) -> float:
    """ISO 8601 time such as "2026-11-27T13:00" (UTC if no offset) as a Julian date."""
    return datetime_to_jd(datetime.fromisoformat(text))


def now_jd() -> float:
    """Current UTC instant as a Julian date."""
    return datetime_to_jd(datetime.now(timezone.utc))


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PATH
    cat = load_catalog(path)

    print(f"File:    {path}")
    print(f"Read:    {cat.n_read}")
    print(f"Valid:   {len(cat)}")
    print(f"Skipped: {len(cat.skipped)}")
    for name, reason in cat.skipped[:10]:
        print(f"  - {name}: {reason}")

    if len(cat):
        age = now_jd() - cat.epochs_jd  # days since each element set epoch
        print(f"Element age (days): min {age.min():.2f}, "
              f"median {np.median(age):.2f}, max {age.max():.2f}")


if __name__ == "__main__":
    main()
