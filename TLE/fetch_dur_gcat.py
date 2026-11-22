#!/usr/bin/env python3
"""Resolve per-object LAUNCH/DECAY durations for a fleet selected by
fetch_tles_gcat.py, from GCAT satcat - no Space-Track login needed.

Same output signature as fetch_dur.py's Space-Track satcat version:

    { "<norad_id>": { "launch": "YYYY-MM-DD",
                      "decay":  "YYYY-MM-DD" | null,
                      "duration_days": int }, ... }

  duration = (DECAY or today) - LAUNCH, exactly as before.

GCAT dates are sometimes partial ('1957 Oct 04', '1957 Oct', '1957');
missing month/day parts default to 01, so a few old objects may have
durations off by up to ~a month. Objects with no LAUNCH date are
skipped with a warning (same behavior as the Space-Track version).

Usage:
    python fetch_dur_gcat.py \\
        --meta TLE/real_sats.tle.meta.json \\
        --output TLE/real_sats.tle.durations.json
"""
import argparse
import json
import re
import sys
from datetime import date

from fetch_tles_gcat import (ensure_gcat_tsv, load_gcat_satcat,
                              resolve_col, parse_gcat_date)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--meta", required=True,
                   help="meta.json from fetch_tles_gcat.py")
    p.add_argument("--output", default=None,
                   help="Output path (default: <meta>.durations.json)")
    p.add_argument("--gcat-tsv", default="satcat.tsv",
                   help="Local cache path for GCAT satcat.tsv")
    p.add_argument("--refresh-gcat", action="store_true")
    args = p.parse_args()

    with open(args.meta) as f:
        records = json.load(f)
    norad_ids = sorted({str(rec["NORAD_CAT_ID"]) for rec in records
                        if "NORAD_CAT_ID" in rec})
    print(f"Resolving durations for {len(norad_ids)} objects from {args.meta}")

    tsv = ensure_gcat_tsv(args.gcat_tsv, refresh=args.refresh_gcat)
    rows = load_gcat_satcat(tsv)
    norad_col = resolve_col(rows[0].keys(), ["Satcat"])
    ldate_col = resolve_col(rows[0].keys(), ["LDate"])
    ddate_col = resolve_col(rows[0].keys(), ["DDate"])
    if not all([norad_col, ldate_col, ddate_col]):
        sys.exit("satcat.tsv: missing Satcat/LDate/DDate columns")

    by_norad = {}
    for row in rows:
        raw = (row.get(norad_col) or "").strip()
        if re.match(r"^\d+$", raw):
            by_norad.setdefault(str(int(raw)), row)  # first match wins

    today = date.today()
    durations = {}
    for nid in norad_ids:
        row = by_norad.get(nid)
        if row is None:
            print(f"  WARNING: NORAD {nid} not found in GCAT satcat")
            continue
        launch = parse_gcat_date(row.get(ldate_col))
        decay = parse_gcat_date(row.get(ddate_col))
        if launch is None:
            print(f"  WARNING: NORAD {nid} has no LAUNCH date in GCAT "
                  f"- it will need a fallback duration when merged")
            continue
        end = decay if decay is not None else today
        durations[nid] = {
            "launch": launch.isoformat(),
            "decay": decay.isoformat() if decay else None,
            "duration_days": max(0, (end - launch).days),
        }

    out_path = args.output or (
        args.meta.replace(".meta.json", "") + ".durations.json")
    with open(out_path, "w") as f:
        json.dump(durations, f, indent=2)
    missing = len(norad_ids) - len(durations)
    if missing:
        print(f"WARNING: {missing} objects unresolved - they'll need a "
              f"fallback duration when merged")
    print(f"Saved durations for {len(durations)} objects to {out_path}")


if __name__ == "__main__":
    main()