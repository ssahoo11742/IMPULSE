#!/usr/bin/env python3
"""Resolve per-object LAUNCH/DECAY durations for the passive fleet from
GCAT satcat - no Space-Track login needed. Self-contained: the GCAT
helpers are inlined because the passive fetcher (fetch_tles_gcat.py)
no longer provides them.

Same output signature as fetch_dur.py's Space-Track satcat version:

    { "<norad_id>": { "launch": "YYYY-MM-DD",
                      "decay":  "YYYY-MM-DD" | null,
                      "duration_days": int }, ... }

  duration = (DECAY or today) - LAUNCH, exactly as before.

GCAT dates are sometimes partial ('1957 Oct 04', '1957 Oct', '1957') or
carry a time / trailing '?'; missing parts default to 01, so a few old
objects may have durations off by up to ~a month. Objects with no
LAUNCH date are skipped with a warning (same behavior as before).

Usage:
    python -m TLE.fetch_dur_gcat \
        --meta TLE/passive_objects.tle.meta.json \
        --output TLE/passive_objects.tle.durations.json
"""
import argparse
import json
import os
import re
import sys
from datetime import date

import requests

GCAT_SATCAT_URL = 'https://planet4589.org/space/gcat/tsv/cat/satcat.tsv'
MONTHS = {m: i + 1 for i, m in enumerate(
    ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
     'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'])}


def ensure_gcat_tsv(path, refresh=False):
    """Download GCAT satcat.tsv if not already cached."""
    if os.path.exists(path) and not refresh:
        print(f'Using cached GCAT satcat: {path}')
        return path
    print(f'Downloading {GCAT_SATCAT_URL} ...')
    r = requests.get(GCAT_SATCAT_URL, timeout=180)
    r.raise_for_status()
    with open(path, 'wb') as f:
        f.write(r.content)
    print(f'Saved {len(r.content) / 1e6:.1f} MB to {path}')
    return path


def _tokens(line):
    return [t.strip() for t in line.strip().lstrip('#').strip().split('\t')]


def _is_header(tokens):
    low = [t.lower() for t in tokens]
    return 'jcat' in low and 'type' in low


def load_gcat_satcat(path):
    """Parse GCAT satcat.tsv into a list of dicts (header line = the '#'
    line whose tokens include JCAT and Type; other '#' lines skipped)."""
    cols = None
    rows = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            if not line.strip():
                continue
            toks = _tokens(line)
            if cols is None and _is_header(toks):
                cols = toks
                continue
            if cols is None or line.lstrip().startswith('#'):
                continue
            rows.append(dict(zip(cols, toks)))
    if cols is None:
        raise ValueError(f'{path}: column-name header line not found')
    print(f'Loaded {len(rows)} GCAT objects with {len(cols)} columns')
    return rows


def resolve_col(cols, candidates):
    """Find the actual satcat column name; exact match first, then
    case-insensitive substring, so small header renames don't break it."""
    for c in candidates:
        if c in cols:
            return c
    for c in candidates:
        cl = c.lower()
        for a in cols:
            if cl in a.lower():
                return a
    return None


def parse_gcat_date(s):
    """'1957 Oct 04', '1957 Oct  1 1000?', '1957 Oct', '1957' -> date."""
    s = (s or '').strip().rstrip('?').strip()
    m = re.match(r'^(\d{4})(?:\s+([A-Za-z]{3}))?(?:\s+(\d{1,2})(?:\s+\d{4})?)?', s)
    if not m:
        return None
    y = int(m.group(1))
    mo = MONTHS.get(m.group(2)[:3].capitalize(), 1) if m.group(2) else 1
    dy = int(m.group(3)) if m.group(3) else 1
    try:
        return date(y, mo, dy)
    except ValueError:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--meta', required=True,
                   help='meta.json from the passive fetcher')
    p.add_argument('--output', default=None,
                   help='Output path (default: <meta>.durations.json)')
    p.add_argument('--gcat-tsv', default='satcat.tsv',
                   help='Local cache path for GCAT satcat.tsv')
    p.add_argument('--refresh-gcat', action='store_true')
    args = p.parse_args()

    with open(args.meta) as f:
        records = json.load(f)
    norad_ids = sorted({str(rec['NORAD_CAT_ID']) for rec in records
                        if 'NORAD_CAT_ID' in rec})
    print(f'Resolving durations for {len(norad_ids)} objects from {args.meta}')

    tsv = ensure_gcat_tsv(args.gcat_tsv, refresh=args.refresh_gcat)
    rows = load_gcat_satcat(tsv)
    norad_col = resolve_col(rows[0].keys(), ['Satcat'])
    ldate_col = resolve_col(rows[0].keys(), ['LDate'])
    ddate_col = resolve_col(rows[0].keys(), ['DDate'])
    if not all([norad_col, ldate_col, ddate_col]):
        sys.exit('satcat.tsv: missing Satcat/LDate/DDate columns')

    by_norad = {}
    for row in rows:
        raw = (row.get(norad_col) or '').strip()
        if re.match(r'^\d+$', raw):
            by_norad.setdefault(str(int(raw)), row)  # first match wins

    today = date.today()
    durations = {}
    for nid in norad_ids:
        row = by_norad.get(nid)
        if row is None:
            print(f'  WARNING: NORAD {nid} not found in GCAT satcat')
            continue
        launch = parse_gcat_date(row.get(ldate_col))
        decay = parse_gcat_date(row.get(ddate_col))
        if launch is None:
            print(f'  WARNING: NORAD {nid} has no LAUNCH date in GCAT '
                  f'- it will need a fallback duration when merged')
            continue
        end = decay if decay is not None else today
        durations[nid] = {
            'launch': launch.isoformat(),
            'decay': decay.isoformat() if decay else None,
            'duration_days': max(0, (end - launch).days),
        }

    out_path = args.output or (
        args.meta.replace('.meta.json', '') + '.durations.json')
    with open(out_path, 'w') as f:
        json.dump(durations, f, indent=2)
    missing = len(norad_ids) - len(durations)
    if missing:
        print(f'WARNING: {missing} objects unresolved - they will need a '
              f'fallback duration when merged')
    print(f'Saved durations for {len(durations)} objects to {out_path}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, requests.RequestException) as exc:
        sys.exit(str(exc))