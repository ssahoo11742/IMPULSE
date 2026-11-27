#!/usr/bin/env python3
"""Fetch nonoperational payloads, rocket bodies and tracked debris.

Requires requests. Uses CelesTrak SATCAT classifications and actual TLEs.

Bulk first, then individuals only for the holes:
  1. Load SATCAT (cached) and select the same candidate set as before.
  2. Download a few large GP GROUP files once (default: the debris clouds
     that actually live in the 700-1000 km band) and index them by NORAD ID.
     Group files are kept on disk and reused for 6 hours so a rerun does
     not trip CelesTrak's one-download-per-update rule.
  3. The JSONL resume cache is still authoritative. A cached TLE or a cached
     404 is never requested again.
  4. A candidate that is neither cached nor in a group file is fetched with
     one CATNR query, then appended to the cache.

Output is unchanged: real two-line elements in <output>, and the same
<meta>.json records.

Rocket bodies and nonoperational payloads are not in those debris groups.
They still need individual queries. Run this from a machine that can open
https://celestrak.org — a firewalled IP cannot download the groups either.
"""
import argparse
import csv
import io
import json
import math
import os
import sys
import time
from datetime import datetime, timedelta, timezone
import requests

SATCAT_URL = 'https://celestrak.org/pub/satcat.csv'
GP_URL = 'https://celestrak.org/NORAD/elements/gp.php'
# Debris clouds whose bulk is in or near the default 700-1000 km band.
DEFAULT_GROUPS = (
    'fengyun-1c-debris',
    'iridium-33-debris',
    'cosmos-2251-debris',
    'cosmos-1408-debris',
)
INC_BIN_EDGES_DEG = [0, 10, 20, 28, 40, 51, 65, 74, 82, 90, 97, 98, 100, 110, 120, 150, 180]
MU = 398600.4418
R_EARTH = 6378.137
GROUP_MAX_AGE_S = 6 * 3600


def category(row):
    kind = row.get('OBJECT_TYPE', '').strip()
    if kind == 'PAY' and row.get('OPS_STATUS_CODE', '').strip() == '-':
        return 'NONOPERATIONAL_PAYLOAD'
    return {'R/B': 'ROCKET_BODY', 'DEB': 'DEBRIS'}.get(kind)


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


class StopFetching(RuntimeError):
    """CelesTrak refused the connection or returned 403/429. Do not continue."""


def get(session, url, params=None):
    """GET with a few retries. None on 404.
    403/429 aborts immediately — CelesTrak's policy is to stop, not back off
    into the firewall.
    """
    last = None
    for attempt in range(3):
        try:
            r = session.get(url, params=params, timeout=90)
            if r.status_code in (403, 429):
                raise StopFetching(
                    f'HTTP {r.status_code} from {url}. Stopped. '
                    'Wait, or use a machine whose IP is not blocked, then rerun.'
                )
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except StopFetching:
            raise
        except requests.RequestException as exc:
            last = exc
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise last


def _one_tle(name, line1, line2):
    try:
        norad = int(line1[2:7])
        if int(line2[2:7]) != norad:
            return None
        for line in (line1, line2):
            if len(line) < 69:
                return None
            checksum = sum(int(c) if c.isdigit() else 1 if c == '-' else 0 for c in line[:68]) % 10
            if checksum != int(line[68]):
                return None
        yy = int(line1[18:20])
        epoch = (datetime(1900 + yy if yy >= 57 else 2000 + yy, 1, 1, tzinfo=timezone.utc)
                 + timedelta(days=float(line1[20:32]) - 1))
        e = float('0.' + line2[26:33].strip())
        n = float(line2[52:63])
        if n <= 0 or not 0 <= e < 1:
            return None
        axis = (MU / (n * 2 * math.pi / 86400) ** 2) ** (1 / 3)
        return {
            'NORAD_CAT_ID': norad,
            'OBJECT_NAME': name,
            'EPOCH': epoch.isoformat(timespec='microseconds').replace('+00:00', ''),
            'INCLINATION': float(line2[8:16]),
            'ECCENTRICITY': e,
            'PERIAPSIS': axis * (1 - e) - R_EARTH,
            'APOAPSIS': axis * (1 + e) - R_EARTH,
            'TLE_LINE1': line1,
            'TLE_LINE2': line2,
        }
    except (ValueError, OverflowError):
        return None


def parse_tle_catalog(text):
    """Every valid 3LE/2LE set in a CelesTrak group file. norad -> record."""
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    found = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith('1 ') and i + 1 < len(lines) and lines[i + 1].startswith('2 '):
            name = ''
            if i > 0 and not lines[i - 1].startswith(('1 ', '2 ')):
                name = lines[i - 1].removeprefix('0 ').strip()
            rec = _one_tle(name, line, lines[i + 1])
            if rec is not None and rec['NORAD_CAT_ID'] <= 99999:
                found[rec['NORAD_CAT_ID']] = rec
            i += 2
            continue
        i += 1
    return found


def load_cache(path):
    """norad -> (line1, line2) or None for a cached 404."""
    cache = {}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get('nogp'):
                        cache[int(rec['norad'])] = None
                    else:
                        cache[int(rec['norad'])] = (rec['line1'], rec['line2'])
                except (ValueError, KeyError, TypeError):
                    continue
    return cache


def cache_record(pair):
    if pair is None:
        return None
    return parse_tle_catalog(pair[0] + '\n' + pair[1]).get(int(pair[0][2:7]))


def load_group(session, name, cache_dir, refresh):
    """Return TLE text for one GROUP, from a fresh local file when possible."""
    path = os.path.join(cache_dir, name + '.tle')
    if os.path.exists(path) and not refresh:
        age = time.time() - os.path.getmtime(path)
        if age < GROUP_MAX_AGE_S and os.path.getsize(path) > 0:
            print(f'Group {name}: local file, {age / 60:.0f} min old')
            with open(path, encoding='utf-8') as f:
                return f.read()
    print(f'Group {name}: downloading')
    try:
        resp = get(session, GP_URL, {'GROUP': name, 'FORMAT': 'TLE'})
    except (StopFetching, requests.RequestException) as exc:
        if os.path.exists(path) and os.path.getsize(path) > 0:
            print(f'Group {name}: download failed ({exc}); using the local file')
            with open(path, encoding='utf-8') as f:
                return f.read()
        raise
    if resp is None or not resp.text.strip():
        raise ValueError(f'Group {name} came back empty')
    os.makedirs(cache_dir, exist_ok=True)
    tmp = path + '.download'
    with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
        f.write(resp.text)
    os.replace(tmp, path)
    return resp.text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alt-min', type=float, default=700)
    p.add_argument('--alt-max', type=float, default=1000)
    p.add_argument('--output', default='TLE/passive_objects.tle')
    p.add_argument('--limit', type=int, default=2000, help='Maximum accepted records; 0 means all')
    p.add_argument('--ops-csv', default='celestrak_satcat.csv')
    p.add_argument('--reuse-ops-cache', action='store_true')
    p.add_argument('--sleep', type=float, default=5.0,
                   help='Seconds between individual GP requests (default 5). Group downloads are not paced by this.')
    p.add_argument('--max-age-days', type=float, default=None)
    p.add_argument('--cache', default=None, help='GP resume cache (default: <output>.cache.jsonl)')
    p.add_argument('--groups', default=','.join(DEFAULT_GROUPS),
                   help='Comma-separated CelesTrak GROUP names downloaded in bulk. Empty string skips bulk.')
    p.add_argument('--group-dir', default='TLE/gp_groups',
                   help='Where bulk GROUP files are stored between runs')
    p.add_argument('--refresh-groups', action='store_true',
                   help='Redownload group files even if the local copies are under 6 hours old')
    p.add_argument('--no-individuals', action='store_true',
                   help='Do not fall back to per-object queries. Objects missing from the groups are skipped.')
    args = p.parse_args()

    if not 0 <= args.alt_min <= args.alt_max or args.limit < 0 or args.sleep < 0:
        p.error('Require 0 <= alt-min <= alt-max, limit >= 0, sleep >= 0')
    if args.max_age_days is not None and args.max_age_days <= 0:
        p.error('max-age-days must be positive')

    groups = [g.strip() for g in args.groups.split(',') if g.strip()]
    cache_path = args.cache or (args.output + '.cache.jsonl')
    cache = load_cache(cache_path)
    if cache:
        print(f'Resuming: {len(cache)} cached GP entries (incl. no-GP verdicts) in {cache_path}')

    records = []
    fetched_any = False

    with requests.Session() as session:
        session.headers.update({
            'User-Agent': 'DRIFTS-passive-fleet/4.0 (research; group download then lookup)',
            'Accept': 'text/plain, */*',
            'Accept-Encoding': 'gzip, deflate',
        })

        if args.reuse_ops_cache and os.path.exists(args.ops_csv):
            print(f'Using cached SATCAT: {args.ops_csv}')
            with open(args.ops_csv, encoding='utf-8-sig', newline='') as f:
                text = f.read()
        else:
            resp = get(session, SATCAT_URL)
            if resp is None:
                raise ValueError('SATCAT fetch returned 404 - check the URL or retry later')
            text = resp.content.decode('utf-8-sig')

        reader = csv.DictReader(io.StringIO(text))
        required = {'NORAD_CAT_ID', 'OBJECT_TYPE', 'OPS_STATUS_CODE', 'DECAY_DATE',
                    'PERIGEE', 'APOGEE', 'INCLINATION'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Invalid SATCAT header: {reader.fieldnames}')
        catalog = [{k: (v or '').strip() for k, v in row.items() if k is not None} for row in reader]
        if not catalog:
            raise ValueError('Empty SATCAT')
        if not (args.reuse_ops_cache and os.path.exists(args.ops_csv)):
            os.makedirs(os.path.dirname(args.ops_csv) or '.', exist_ok=True)
            with open(args.ops_csv + '.download', 'w', encoding='utf-8', newline='') as f:
                f.write(text)
            os.replace(args.ops_csv + '.download', args.ops_csv)

        candidates = []
        seen = set()
        unsupported = 0
        for row in catalog:
            cat = category(row)
            if cat is None or row['DECAY_DATE'] not in ('', '-'):
                continue
            if row.get('ORBIT_CENTER', 'EA') not in ('', 'EA') or row.get('ORBIT_TYPE', 'ORB') not in ('', 'ORB'):
                continue
            peri, apo, inc = (number(row[k]) for k in ('PERIGEE', 'APOGEE', 'INCLINATION'))
            if None in (peri, apo, inc) or not args.alt_min <= peri <= apo <= args.alt_max:
                continue
            raw = row['NORAD_CAT_ID']
            if not raw.isdigit() or int(raw) <= 0:
                continue
            norad = int(raw)
            if norad > 99999:
                unsupported += 1
                continue
            if norad not in seen:
                seen.add(norad)
                candidates.append((inc, norad, row, cat))
        candidates.sort(key=lambda t: t[0])
        print(f'{len(catalog)} catalog objects -> {len(candidates)} in-band eligible candidates; '
              f'{unsupported} skipped above TLE catalog-number limit')

        bulk = {}
        if groups:
            for name in groups:
                body = load_group(session, name, args.group_dir, args.refresh_groups)
                parsed = parse_tle_catalog(body)
                added = 0
                for norad, rec in parsed.items():
                    if norad not in bulk:
                        added += 1
                    bulk[norad] = rec
                print(f'Group {name}: {len(parsed)} TLEs, {added} new to the lookup')
            wanted = {norad for _, norad, _, _ in candidates}
            print(f'Bulk lookup covers {len(wanted & bulk.keys())}/{len(wanted)} candidates')

        now = datetime.now(timezone.utc)
        catalog_time = datetime.fromtimestamp(os.path.getmtime(args.ops_csv), timezone.utc).isoformat()
        missing = outband = stale = notfound = from_bulk = from_cache = from_net = 0

        cache_file = open(cache_path, 'a', encoding='utf-8')
        try:
            for idx, (_, norad, row, cat) in enumerate(candidates, 1):
                source = None
                resp_missing = False
                gp = None
                if norad in cache:
                    source = 'cache'
                    pair = cache[norad]
                    if pair is None:
                        resp_missing = True
                    else:
                        gp = _one_tle('', pair[0], pair[1])
                elif norad in bulk:
                    source = 'bulk'
                    gp = bulk[norad]
                    cache_file.write(json.dumps({
                        'norad': norad,
                        'line1': gp['TLE_LINE1'],
                        'line2': gp['TLE_LINE2'],
                    }) + '\n')
                    cache_file.flush()
                    cache[norad] = (gp['TLE_LINE1'], gp['TLE_LINE2'])
                elif args.no_individuals:
                    resp_missing = True
                    source = 'skipped'
                else:
                    if fetched_any:
                        time.sleep(args.sleep)
                    try:
                        resp = get(session, GP_URL, {'CATNR': str(norad), 'FORMAT': 'TLE'})
                    except requests.RequestException:
                        print(f'\nCelesTrak unreachable at NORAD {norad}; '
                              f'progress is cached in {cache_path} - rerun the same command to resume.')
                        raise
                    fetched_any = True
                    source = 'net'
                    resp_missing = resp is None
                    gp = parse_tle_catalog(resp.text).get(norad) if resp is not None else None
                    if gp is not None:
                        cache_file.write(json.dumps({
                            'norad': norad,
                            'line1': gp['TLE_LINE1'],
                            'line2': gp['TLE_LINE2'],
                        }) + '\n')
                        cache_file.flush()
                        cache[norad] = (gp['TLE_LINE1'], gp['TLE_LINE2'])
                    elif resp is None:
                        cache_file.write(json.dumps({'norad': norad, 'nogp': True}) + '\n')
                        cache_file.flush()
                        cache[norad] = None

                if source == 'cache':
                    from_cache += 1
                elif source == 'bulk':
                    from_bulk += 1
                elif source == 'net':
                    from_net += 1

                if resp_missing:
                    notfound += 1
                elif gp is None:
                    missing += 1
                elif not (args.alt_min <= gp['PERIAPSIS'] <= gp['APOAPSIS'] <= args.alt_max
                          and gp['ECCENTRICITY'] < 0.25):
                    outband += 1
                elif (args.max_age_days is not None and
                      (now - datetime.fromisoformat(gp['EPOCH']).replace(tzinfo=timezone.utc)).total_seconds()
                      > args.max_age_days * 86400):
                    stale += 1
                else:
                    gp = dict(gp)
                    gp.update({
                        'OBJECT_NAME': gp['OBJECT_NAME'] or row.get('OBJECT_NAME', ''),
                        'OBJECT_TYPE': {'PAY': 'PAY', 'R/B': 'ROCKET BODY', 'DEB': 'DEBRIS'}[row['OBJECT_TYPE']],
                        'POPULATION_CATEGORY': cat,
                        'SATCAT_OBJECT_TYPE': row['OBJECT_TYPE'],
                        'OPS_STATUS_CODE': row['OPS_STATUS_CODE'],
                        'OPERATIONAL_STATUS': 'NONOPERATIONAL' if cat == 'NONOPERATIONAL_PAYLOAD' else None,
                        'LAUNCH_DATE': row.get('LAUNCH_DATE') or None,
                        'DECAY_DATE': None,
                        'CATALOG_SOURCE': SATCAT_URL,
                        'OPS_STATUS_SOURCE': SATCAT_URL,
                        'CATALOG_MTIME_UTC': catalog_time,
                        'FETCH_TIME_UTC': now.isoformat(),
                    })
                    gp['PERIAPSIS'] = round(gp['PERIAPSIS'], 6)
                    gp['APOAPSIS'] = round(gp['APOAPSIS'], 6)
                    records.append(gp)

                if idx % 25 == 0 or idx == len(candidates) or (args.limit and len(records) >= args.limit):
                    print(f'[{idx}/{len(candidates)}] {len(records)} kept; {missing} missing/invalid TLE; '
                          f'{notfound} no GP; {outband} outside band; {stale} stale '
                          f'(cache {from_cache}, bulk {from_bulk}, net {from_net})')
                if args.limit and len(records) >= args.limit:
                    break
        finally:
            cache_file.close()

    if not records:
        raise ValueError('No qualifying TLEs; existing outputs left unchanged')

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w', encoding='utf-8', newline='\n') as f:
        for rec in records:
            f.write(rec['TLE_LINE1'] + '\n' + rec['TLE_LINE2'] + '\n')
    with open(args.output + '.meta.json', 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2)

    print(f'Saved {len(records)} TLEs to {args.output} and companion metadata')
    print(f'Sources: {from_cache} from resume cache, {from_bulk} from group files, {from_net} individual queries')
    if notfound:
        print(f'{notfound} candidates had no current CelesTrak GP (404) and were skipped')
    for cat in ('NONOPERATIONAL_PAYLOAD', 'ROCKET_BODY', 'DEBRIS'):
        print(f'{cat}: {sum(r["POPULATION_CATEGORY"] == cat for r in records)}')
    print(f"\n{'inclination bin':>20} {'count':>8}")
    for lo, hi in zip(INC_BIN_EDGES_DEG, INC_BIN_EDGES_DEG[1:]):
        count = sum(lo <= r['INCLINATION'] < hi for r in records)
        print(f'{lo:>8}-{hi:<8}deg {count:>8}')
    unbinned = sum(not 0 <= r['INCLINATION'] < 180 for r in records)
    if unbinned:
        print(f"{'unbinned/missing':>20} {unbinned:>8}")


if __name__ == '__main__':
    try:
        main()
    except (ValueError, StopFetching, OSError, requests.RequestException) as exc:
        sys.exit(str(exc))
