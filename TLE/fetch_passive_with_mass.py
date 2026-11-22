#!/usr/bin/env python3
"""Run the existing passive fleet fetcher, then enrich its metadata with GCAT masses.
Keep the passive fetcher alongside this module as TLE/fetch_tles_gcat.py.
Usage: python -m TLE.fetch_passive_with_mass [fetcher options] [--refresh-gcat]
The base fetcher skips objects with no current CelesTrak GP (HTTP 404);
they are counted, not fatal.
Optional --mass-relative-uncertainty specifies a USER ASSUMPTION, not measured sigma.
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

GCAT_URL='https://planet4589.org/space/gcat/tsv/cat/satcat.tsv'
DOC_URL='https://planet4589.org/space/gcat/web/cat/cols.html'


def norm(s):
    return re.sub(r'[^a-z0-9]','',s.lstrip('\ufeff#').lower())


def positive(s):
    try:
        n=float(s)
        return n if math.isfinite(n) and n>0 else None
    except (ValueError,TypeError):
        return None


def load_masses(path):
    cols=None
    index={}
    with open(path,encoding='utf-8-sig',newline='') as f:
        for lineno,line in enumerate(f,1):
            if not line.strip():
                continue
            vals=[v.strip() for v in next(csv.reader([line.rstrip('\r\n')],delimiter='\t'))]
            if cols is None:
                candidate=[norm(v) for v in vals]
                if 'jcat' in candidate and 'type' in candidate:
                    cols=candidate
                continue
            if line.lstrip().startswith('#'):
                continue
            if len(vals)!=len(cols):
                raise ValueError(f'{path}:{lineno}: inconsistent field count')
            row=dict(zip(cols,vals))
            raw=row.get('satcat','')
            if raw.isdigit() and int(raw)>0:
                index.setdefault(int(raw),[]).append(row)
    needed={'jcat','satcat','mass','massflag','drymass','dryflag','totmass','totflag'}
    if cols is None or not needed.issubset(cols):
        raise ValueError(f'Missing GCAT mass columns; header: {cols}')
    return index


def enrich(rec, matches, assumed_relative=None):
    # Ambiguous matches are not resolved by guessing a mass.
    row=matches[0] if len(matches)==1 else {}
    rec['GCAT_MATCH_STATUS']='MATCHED' if len(matches)==1 else 'AMBIGUOUS' if matches else 'NOT_FOUND'
    rec['GCAT_MATCH_COUNT']=len(matches)
    rec['JCAT']=row.get('jcat')
    rec['GCAT_NAME']=row.get('name')
    rec['MASS_SOURCE']=GCAT_URL
    rec['MASS_DOCUMENTATION']=DOC_URL
    details={}
    for key,field,flagfield,meaning in [
        ('MASS_KG','mass','massflag','Object launch mass, excluding attached objects'),
        ('DRYMASS_KG','drymass','dryflag','Dry mass; proxy for post-operational mass'),
        ('TOTMASS_KG','totmass','totflag','Launch total including attached objects; not current object mass')]:
        raw=row.get(field)
        mass=positive(raw)
        flag=row.get(flagfield) if row else None
        rec[key]=mass
        rec[key.replace('_KG','_FLAG')]=flag
        details[key]={'raw_value':raw,'raw_flag':flag,'meaning':meaning,
            'source_rough_accuracy_fraction':0.20 if mass is not None and flag=='?' else None,
            'accuracy_note':'GCAT says hopefully good to about 20 percent; not a confidence interval or standard deviation' if mass is not None and flag=='?' else 'No numeric uncertainty inferred',
            'sigma_kg':None}
    rec['MASS_DETAILS']=details
    proxy=rec['DRYMASS_KG']
    rec['CURRENT_MASS_PROXY_KG']=proxy
    rec['CURRENT_MASS_PROXY_BASIS']='GCAT_DRYMASS' if proxy is not None else None
    rec['CURRENT_MASS_PROXY_NOTE']='Dry mass is not a measurement of current mass; residual propellant and subsequent changes are not modeled'
    rec['CURRENT_MASS_SIGMA_KG']=None
    rec['ORBIT_COVARIANCE']=None
    rec['ORBIT_UNCERTAINTY_STATUS']='NOT_PROVIDED_BY_TLE_FETCHER'
    rec['USER_ASSUMED_MASS_RELATIVE_UNCERTAINTY']=assumed_relative
    rec['USER_ASSUMED_MASS_UNCERTAINTY_KG']=proxy*assumed_relative if proxy is not None and assumed_relative is not None else None
    rec['USER_ASSUMED_MASS_UNCERTAINTY_NOTE']='User assumption only; no statistical interpretation or validation supplied' if assumed_relative is not None else None
    return rec


def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--gcat-tsv',default='satcat.tsv')
    parser.add_argument('--refresh-gcat',action='store_true')
    parser.add_argument('--mass-relative-uncertainty',type=float,default=None)
    opts,remaining=parser.parse_known_args()
    if opts.mass_relative_uncertainty is not None and (not math.isfinite(opts.mass_relative_uncertainty) or opts.mass_relative_uncertainty<0):
        raise ValueError('mass-relative-uncertainty must be finite and nonnegative')
    base=importlib.import_module('.fetch_tles_gcat',__package__) if __package__ else importlib.import_module('fetch_tles_gcat')
    # Let the base module show its help without downloading anything.
    if '--help' in remaining or '-h' in remaining:
        print('Extra options: --gcat-tsv PATH --refresh-gcat --mass-relative-uncertainty FRACTION\n')
        sys.argv=[sys.argv[0]]+remaining
        base.main()
        return
    if opts.refresh_gcat or not os.path.exists(opts.gcat_tsv):
        r=requests.get(GCAT_URL,timeout=180)
        r.raise_for_status()
        os.makedirs(os.path.dirname(opts.gcat_tsv) or '.',exist_ok=True)
        tmp=opts.gcat_tsv+'.download'
        with open(tmp,'wb') as f:
            f.write(r.content)
        load_masses(tmp)
        os.replace(tmp,opts.gcat_tsv)
    masses=load_masses(opts.gcat_tsv)
    outparser=argparse.ArgumentParser(add_help=False)
    outparser.add_argument('--output',default='TLE/passive_objects.tle')
    output,_=outparser.parse_known_args(remaining)
    sys.argv=[sys.argv[0]]+remaining
    base.main()
    metadata=output.output+'.meta.json'
    with open(metadata,encoding='utf-8') as f:
        records=json.load(f)
    for rec in records:
        enrich(rec,masses.get(int(rec['NORAD_CAT_ID']),[]),opts.mass_relative_uncertainty)
        rec['GCAT_CATALOG_MTIME_UTC']=datetime.fromtimestamp(os.path.getmtime(opts.gcat_tsv),timezone.utc).isoformat()
    tmp=metadata+'.enriched'
    with open(tmp,'w',encoding='utf-8') as f:
        json.dump(records,f,indent=2,allow_nan=False)
    os.replace(tmp,metadata)
    count=sum(r['CURRENT_MASS_PROXY_KG'] is not None for r in records)
    print(f'Mass enrichment complete: {count}/{len(records)} with GCAT dry-mass proxies; others explicitly null')
    print('No measured mass standard deviations or orbital covariances were supplied or invented.')


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError,requests.RequestException,ImportError) as exc:
        sys.exit(str(exc))