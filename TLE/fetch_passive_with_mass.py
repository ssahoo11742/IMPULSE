#!/usr/bin/env python3
"""Run the existing passive fleet fetcher, then enrich its metadata with GCAT
mass and size fields (length, diameter, span).

Keep the passive fetcher alongside this module as TLE/fetch_tles_gcat.py.
Usage: python -m TLE.fetch_passive_with_mass [fetcher options] [--refresh-gcat]

The base fetcher skips objects with no current CelesTrak GP (HTTP 404);
they are counted, not fatal.

Mass proxy policy (never silent invention):
  1) GCAT DryMass
  2) GCAT Mass (launch mass) if dry is missing
  3) Cylinder volume from Length x Diameter x density x fill factor
  4) null

Optional --mass-relative-uncertainty is a USER ASSUMPTION, not measured sigma.
Dimension-based proxies always record density/fill assumptions and a high
relative uncertainty floor.
"""
import argparse
import csv
import importlib
import json
import math
import os
import re
import sys
from datetime import datetime, timezone
import requests

GCAT_URL = 'https://planet4589.org/space/gcat/tsv/cat/satcat.tsv'
DOC_URL = 'https://planet4589.org/space/gcat/web/cat/cols.html'

# Conservative structural densities (kg/m^3) and fill fractions for
# dimension-based mass estimates when tabulated mass is absent.
# Fill < 1 models hollow tanks / sparse structure.
DEFAULT_DENSITY_KG_M3 = {
    'ROCKET_BODY': 150.0,
    'NONOPERATIONAL_PAYLOAD': 200.0,
    'DEBRIS': 120.0,
}
DEFAULT_FILL = {
    'ROCKET_BODY': 0.15,
    'NONOPERATIONAL_PAYLOAD': 0.35,
    'DEBRIS': 0.50,
}


def norm(s):
    return re.sub(r'[^a-z0-9]', '', s.lstrip('\ufeff#').lower())


def positive(s):
    try:
        n = float(str(s).strip().rstrip('?'))
        return n if math.isfinite(n) and n > 0 else None
    except (ValueError, TypeError):
        return None


def load_gcat(path):
    """Index GCAT satcat.tsv by NORAD SATCAT number.

    Returns dict[int, list[dict]] of raw rows (normalized column keys).
    One NORAD can map to several JCAT rows.
    """
    cols = None
    index = {}
    with open(path, encoding='utf-8-sig', newline='') as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            vals = [v.strip() for v in next(csv.reader([line.rstrip('\r\n')], delimiter='\t'))]
            if cols is None:
                candidate = [norm(v) for v in vals]
                if 'jcat' in candidate and 'type' in candidate:
                    cols = candidate
                continue
            if line.lstrip().startswith('#'):
                continue
            if len(vals) != len(cols):
                raise ValueError(f'{path}:{lineno}: inconsistent field count')
            row = dict(zip(cols, vals))
            raw = row.get('satcat', '')
            if raw.isdigit() and int(raw) > 0:
                index.setdefault(int(raw), []).append(row)
    needed = {
        'jcat', 'satcat', 'mass', 'massflag', 'drymass', 'dryflag',
        'totmass', 'totflag', 'length', 'lflag', 'diameter', 'dflag',
        'span', 'spanflag',
    }
    if cols is None or not needed.issubset(cols):
        raise ValueError(f'Missing GCAT mass/size columns; header: {cols}')
    return index


def volume_cylinder_m3(length_m, diameter_m):
    if length_m is None or diameter_m is None:
        return None
    r = diameter_m * 0.5
    return math.pi * r * r * length_m


def mass_from_dimensions(length_m, diameter_m, category, density_map, fill_map):
    vol = volume_cylinder_m3(length_m, diameter_m)
    if vol is None or vol <= 0:
        return None, None, None
    dens = density_map.get(category, density_map.get('DEBRIS', 120.0))
    fill = fill_map.get(category, fill_map.get('DEBRIS', 0.5))
    m = vol * dens * fill
    if not math.isfinite(m) or m <= 0:
        return None, None, None
    return m, dens, fill


def pick_row(matches):
    """Prefer a unique row; if several, pick the one with the most useful data."""
    if not matches:
        return {}, 'NOT_FOUND'
    if len(matches) == 1:
        return matches[0], 'MATCHED'

    def score(row):
        return (
            4 if positive(row.get('drymass')) else 0,
            2 if positive(row.get('mass')) else 0,
            1 if positive(row.get('length')) else 0,
            1 if positive(row.get('diameter')) else 0,
        )

    best = max(matches, key=score)
    return best, 'AMBIGUOUS'


def enrich(rec, matches, assumed_relative=None,
           density_map=None, fill_map=None):
    density_map = density_map or DEFAULT_DENSITY_KG_M3
    fill_map = fill_map or DEFAULT_FILL
    row, status = pick_row(matches)

    rec['GCAT_MATCH_STATUS'] = status
    rec['GCAT_MATCH_COUNT'] = len(matches)
    rec['JCAT'] = row.get('jcat')
    rec['GCAT_NAME'] = row.get('name')
    rec['MASS_SOURCE'] = GCAT_URL
    rec['MASS_DOCUMENTATION'] = DOC_URL

    details = {}
    for key, field, flagfield, meaning in [
        ('MASS_KG', 'mass', 'massflag',
         'Object launch mass, excluding attached objects'),
        ('DRYMASS_KG', 'drymass', 'dryflag',
         'Dry mass; proxy for post-operational mass'),
        ('TOTMASS_KG', 'totmass', 'totflag',
         'Launch total including attached objects; not current object mass'),
    ]:
        raw = row.get(field)
        mass = positive(raw)
        flag = row.get(flagfield) if row else None
        rec[key] = mass
        rec[key.replace('_KG', '_FLAG')] = flag
        details[key] = {
            'raw_value': raw,
            'raw_flag': flag,
            'meaning': meaning,
            'source_rough_accuracy_fraction': (
                0.20 if mass is not None and flag == '?' else None),
            'accuracy_note': (
                'GCAT says hopefully good to about 20 percent; '
                'not a confidence interval or standard deviation'
                if mass is not None and flag == '?'
                else 'No numeric uncertainty inferred'),
            'sigma_kg': None,
        }
    rec['MASS_DETAILS'] = details

    length_m = positive(row.get('length'))
    diameter_m = positive(row.get('diameter'))
    span_m = positive(row.get('span'))
    rec['GCAT_LENGTH_M'] = length_m
    rec['GCAT_LENGTH_FLAG'] = row.get('lflag') if row else None
    rec['GCAT_DIAMETER_M'] = diameter_m
    rec['GCAT_DIAMETER_FLAG'] = row.get('dflag') if row else None
    rec['GCAT_SPAN_M'] = span_m
    rec['GCAT_SPAN_FLAG'] = row.get('spanflag') if row else None
    rec['GCAT_SHAPE'] = (row.get('shape') or '').strip() or None
    rec['GCAT_VOLUME_CYLINDER_M3'] = volume_cylinder_m3(length_m, diameter_m)

    rec['CURRENT_MASS_PROXY_KG'] = None
    rec['CURRENT_MASS_PROXY_BASIS'] = None
    rec['CURRENT_MASS_PROXY_NOTE'] = None
    rec['MASS_PROXY_DENSITY_KG_M3'] = None
    rec['MASS_PROXY_FILL_FACTOR'] = None
    rec['CURRENT_MASS_SIGMA_KG'] = None
    rec['ORBIT_COVARIANCE'] = None
    rec['ORBIT_UNCERTAINTY_STATUS'] = 'NOT_PROVIDED_BY_TLE_FETCHER'
    rec['USER_ASSUMED_MASS_RELATIVE_UNCERTAINTY'] = assumed_relative
    rec['USER_ASSUMED_MASS_UNCERTAINTY_KG'] = None
    rec['USER_ASSUMED_MASS_UNCERTAINTY_NOTE'] = None

    if rec['DRYMASS_KG'] is not None:
        proxy = rec['DRYMASS_KG']
        rec['CURRENT_MASS_PROXY_KG'] = proxy
        rec['CURRENT_MASS_PROXY_BASIS'] = 'GCAT_DRYMASS'
        rec['CURRENT_MASS_PROXY_NOTE'] = (
            'Dry mass is not a measurement of current mass; '
            'residual propellant and subsequent changes are not modeled')
    elif rec['MASS_KG'] is not None:
        proxy = rec['MASS_KG']
        rec['CURRENT_MASS_PROXY_KG'] = proxy
        rec['CURRENT_MASS_PROXY_BASIS'] = 'GCAT_MASS'
        rec['CURRENT_MASS_PROXY_NOTE'] = (
            'Launch mass used because dry mass is absent; '
            'overstates mass for spent stages and depleted spacecraft')
    else:
        cat = rec.get('POPULATION_CATEGORY') or 'DEBRIS'
        proxy, dens, fill = mass_from_dimensions(
            length_m, diameter_m, cat, density_map, fill_map)
        if proxy is not None:
            rec['CURRENT_MASS_PROXY_KG'] = round(proxy, 3)
            rec['CURRENT_MASS_PROXY_BASIS'] = 'GCAT_DIMENSIONS'
            rec['CURRENT_MASS_PROXY_NOTE'] = (
                'Cylinder volume from GCAT length x diameter, times '
                f'density={dens} kg/m^3 and fill={fill}; not a measurement')
            rec['MASS_PROXY_DENSITY_KG_M3'] = dens
            rec['MASS_PROXY_FILL_FACTOR'] = fill
            if assumed_relative is None:
                assumed_relative = 0.75
            else:
                assumed_relative = max(assumed_relative, 0.75)
            rec['USER_ASSUMED_MASS_RELATIVE_UNCERTAINTY'] = assumed_relative

    proxy = rec['CURRENT_MASS_PROXY_KG']
    if proxy is not None and assumed_relative is not None:
        rec['USER_ASSUMED_MASS_UNCERTAINTY_KG'] = proxy * assumed_relative
        rec['USER_ASSUMED_MASS_UNCERTAINTY_NOTE'] = (
            'User assumption only; no statistical interpretation or validation supplied')
    return rec


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--gcat-tsv', default='satcat.tsv')
    parser.add_argument('--refresh-gcat', action='store_true')
    parser.add_argument('--mass-relative-uncertainty', type=float, default=None)
    opts, remaining = parser.parse_known_args()
    if opts.mass_relative_uncertainty is not None and (
            not math.isfinite(opts.mass_relative_uncertainty)
            or opts.mass_relative_uncertainty < 0):
        raise ValueError('mass-relative-uncertainty must be finite and nonnegative')

    base = (importlib.import_module('.fetch_tles_gcat', __package__)
            if __package__ else importlib.import_module('fetch_tles_gcat'))

    if '--help' in remaining or '-h' in remaining:
        print('Extra options: --gcat-tsv PATH --refresh-gcat '
              '--mass-relative-uncertainty FRACTION\n')
        sys.argv = [sys.argv[0]] + remaining
        base.main()
        return

    if opts.refresh_gcat or not os.path.exists(opts.gcat_tsv):
        r = requests.get(GCAT_URL, timeout=180)
        r.raise_for_status()
        os.makedirs(os.path.dirname(opts.gcat_tsv) or '.', exist_ok=True)
        tmp = opts.gcat_tsv + '.download'
        with open(tmp, 'wb') as f:
            f.write(r.content)
        load_gcat(tmp)
        os.replace(tmp, opts.gcat_tsv)

    gcat = load_gcat(opts.gcat_tsv)

    outparser = argparse.ArgumentParser(add_help=False)
    outparser.add_argument('--output', default='TLE/passive_objects.tle')
    output, _ = outparser.parse_known_args(remaining)
    sys.argv = [sys.argv[0]] + remaining
    base.main()

    metadata = output.output + '.meta.json'
    with open(metadata, encoding='utf-8') as f:
        records = json.load(f)

    for rec in records:
        enrich(rec, gcat.get(int(rec['NORAD_CAT_ID']), []),
               opts.mass_relative_uncertainty)
        rec['GCAT_CATALOG_MTIME_UTC'] = datetime.fromtimestamp(
            os.path.getmtime(opts.gcat_tsv), timezone.utc).isoformat()

    tmp = metadata + '.enriched'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2, allow_nan=False)
    os.replace(tmp, metadata)

    n = len(records)
    n_proxy = sum(r['CURRENT_MASS_PROXY_KG'] is not None for r in records)
    n_dry = sum(r.get('CURRENT_MASS_PROXY_BASIS') == 'GCAT_DRYMASS' for r in records)
    n_mass = sum(r.get('CURRENT_MASS_PROXY_BASIS') == 'GCAT_MASS' for r in records)
    n_dim = sum(r.get('CURRENT_MASS_PROXY_BASIS') == 'GCAT_DIMENSIONS' for r in records)
    n_len = sum(r.get('GCAT_LENGTH_M') is not None for r in records)
    n_dia = sum(r.get('GCAT_DIAMETER_M') is not None for r in records)
    n_span = sum(r.get('GCAT_SPAN_M') is not None for r in records)

    print(f'Mass enrichment complete: {n_proxy}/{n} with mass proxies '
          f'(dry={n_dry}, mass={n_mass}, dimensions={n_dim}); others explicitly null')
    print(f'GCAT size fields: length={n_len}, diameter={n_dia}, span={n_span}')

    cats = ('NONOPERATIONAL_PAYLOAD', 'ROCKET_BODY', 'DEBRIS')
    print(f"\n{'category':<24} {'n':>6} {'proxy':>7} {'dry':>6} {'mass':>6} "
          f"{'dims':>6} {'len':>6} {'dia':>6} {'span':>6} {'pct':>7}")
    for cat in cats:
        subset = [r for r in records if r.get('POPULATION_CATEGORY') == cat]
        cn = len(subset)
        if cn == 0:
            continue
        c_proxy = sum(r['CURRENT_MASS_PROXY_KG'] is not None for r in subset)
        c_dry = sum(r.get('CURRENT_MASS_PROXY_BASIS') == 'GCAT_DRYMASS' for r in subset)
        c_mass = sum(r.get('CURRENT_MASS_PROXY_BASIS') == 'GCAT_MASS' for r in subset)
        c_dim = sum(r.get('CURRENT_MASS_PROXY_BASIS') == 'GCAT_DIMENSIONS' for r in subset)
        c_len = sum(r.get('GCAT_LENGTH_M') is not None for r in subset)
        c_dia = sum(r.get('GCAT_DIAMETER_M') is not None for r in subset)
        c_span = sum(r.get('GCAT_SPAN_M') is not None for r in subset)
        pct = 100.0 * c_proxy / cn
        print(f'{cat:<24} {cn:>6} {c_proxy:>7} {c_dry:>6} {c_mass:>6} '
              f'{c_dim:>6} {c_len:>6} {c_dia:>6} {c_span:>6} {pct:>6.1f}%')

    print('\nDimension-based masses use density x fill assumptions; not measurements.')
    print('No measured mass standard deviations or orbital covariances were supplied or invented.')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, requests.RequestException, ImportError) as exc:
        sys.exit(str(exc))