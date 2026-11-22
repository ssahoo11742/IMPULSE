#!/usr/bin/env python3
"""Fetch nonoperational payloads, rocket bodies and tracked debris.
Requires requests. Uses CelesTrak SATCAT classifications and actual TLEs.
Unknown payload activity is excluded. No GCAT download is needed.
Objects with no current CelesTrak GP (HTTP 404) are counted and skipped,
not fatal: a stale SATCAT entry must not abort a multi-thousand fetch.
Every GP fetch (and every 404) is appended to a JSONL resume cache
(<output>.cache.jsonl) and flushed immediately; if CelesTrak throttles
or drops the connection, rerun the same command and cached objects are
skipped without re-requesting them.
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
INC_BIN_EDGES_DEG = [0,10,20,28,40,51,65,74,82,90,97,98,100,110,120,150,180]
MU = 398600.4418
R_EARTH = 6378.137


def category(row):
    kind = row.get('OBJECT_TYPE','').strip()
    if kind == 'PAY' and row.get('OPS_STATUS_CODE','').strip() == '-':
        return 'NONOPERATIONAL_PAYLOAD'
    return {'R/B':'ROCKET_BODY', 'DEB':'DEBRIS'}.get(kind)


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def get(session, url, params=None):
    """GET with retry. Returns None on 404 (no data for this query: not an
    error, and not worth retrying). Raises on 403/429 (blocked - stop) and
    re-raises any other request error after 3 attempts; the 60 s connect
    timeout means a dead connection surfaces in minutes, not tens of
    minutes, and the resume cache preserves everything fetched so far."""
    for attempt in range(3):
        try:
            r = session.get(url, params=params, timeout=60)
            if r.status_code in (403,429):
                raise RuntimeError(f'HTTP {r.status_code}; stopped to avoid repeated blocked requests. Retry later.')
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 2:
                raise
            time.sleep(2*(attempt+1))


def parse_tle(text, norad):
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    for i in range(len(lines)-1):
        a,b = lines[i:i+2]
        if not (a.startswith('1 ') and b.startswith('2 ') and len(a)>=69 and len(b)>=69):
            continue
        try:
            if int(a[2:7])!=norad or int(b[2:7])!=norad:
                continue
            for line in (a,b):
                checksum = sum(int(c) if c.isdigit() else 1 if c=='-' else 0 for c in line[:68])%10
                if checksum != int(line[68]):
                    raise ValueError('Bad checksum')
            yy = int(a[18:20])
            epoch = datetime(1900+yy if yy>=57 else 2000+yy,1,1,tzinfo=timezone.utc)+timedelta(days=float(a[20:32])-1)
            e = float('0.'+b[26:33].strip())
            n = float(b[52:63])
            if n<=0 or not 0<=e<1:
                continue
            axis = (MU/(n*2*math.pi/86400)**2)**(1/3)
            return {'NORAD_CAT_ID':norad,
                    'OBJECT_NAME':lines[i-1].removeprefix('0 ').strip() if i else '',
                    'EPOCH':epoch.isoformat(timespec='microseconds').replace('+00:00',''),
                    'INCLINATION':float(b[8:16]), 'ECCENTRICITY':e,
                    'PERIAPSIS':axis*(1-e)-R_EARTH,'APOAPSIS':axis*(1+e)-R_EARTH,
                    'TLE_LINE1':a,'TLE_LINE2':b}
        except (ValueError,OverflowError):
            continue
    return None


def load_cache(path):
    """norad -> (line1, line2), or None for a cached 404 / no-GP verdict."""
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--alt-min',type=float,default=700)
    p.add_argument('--alt-max',type=float,default=1000)
    p.add_argument('--output',default='TLE/passive_objects.tle')
    p.add_argument('--limit',type=int,default=2000,help='Maximum accepted records; 0 means all')
    p.add_argument('--ops-csv',default='celestrak_satcat.csv')
    p.add_argument('--reuse-ops-cache',action='store_true')
    p.add_argument('--sleep',type=float,default=3.0)
    p.add_argument('--max-age-days',type=float,default=None)
    p.add_argument('--cache',default=None,help='GP resume cache (default: <output>.cache.jsonl)')
    args = p.parse_args()
    if not 0<=args.alt_min<=args.alt_max or args.limit<0 or args.sleep<0:
        p.error('Require 0 <= alt-min <= alt-max, limit >= 0, sleep >= 0')
    if args.max_age_days is not None and args.max_age_days<=0:
        p.error('max-age-days must be positive')
    cache_path = args.cache or (args.output + '.cache.jsonl')
    cache = load_cache(cache_path)
    if cache:
        print(f'Resuming: {len(cache)} cached GP entries (incl. no-GP verdicts) in {cache_path}')
    records = []
    fetched_any = False
    with requests.Session() as session:
        session.headers.update({'User-Agent':'DRIFTS-passive-fleet/3.0 (research)'})
        if args.reuse_ops_cache and os.path.exists(args.ops_csv):
            print(f'Using cached SATCAT: {args.ops_csv}')
            with open(args.ops_csv,encoding='utf-8-sig',newline='') as f:
                text=f.read()
        else:
            resp=get(session,SATCAT_URL)
            if resp is None:
                raise ValueError('SATCAT fetch returned 404 - check the URL or retry later')
            text=resp.content.decode('utf-8-sig')
        reader=csv.DictReader(io.StringIO(text))
        required={'NORAD_CAT_ID','OBJECT_TYPE','OPS_STATUS_CODE','DECAY_DATE','PERIGEE','APOGEE','INCLINATION'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Invalid SATCAT header: {reader.fieldnames}')
        catalog=[{k:(v or '').strip() for k,v in row.items() if k is not None} for row in reader]
        if not catalog:
            raise ValueError('Empty SATCAT')
        if not (args.reuse_ops_cache and os.path.exists(args.ops_csv)):
            os.makedirs(os.path.dirname(args.ops_csv) or '.',exist_ok=True)
            with open(args.ops_csv+'.download','w',encoding='utf-8',newline='') as f:
                f.write(text)
            os.replace(args.ops_csv+'.download',args.ops_csv)
        candidates=[]
        seen=set()
        unsupported=0
        for row in catalog:
            cat=category(row)
            if cat is None or row['DECAY_DATE'] not in ('','-'):
                continue
            if row.get('ORBIT_CENTER','EA') not in ('','EA') or row.get('ORBIT_TYPE','ORB') not in ('','ORB'):
                continue
            peri,apo,inc=(number(row[k]) for k in ('PERIGEE','APOGEE','INCLINATION'))
            if None in (peri,apo,inc) or not args.alt_min<=peri<=apo<=args.alt_max:
                continue
            raw=row['NORAD_CAT_ID']
            if not raw.isdigit() or int(raw)<=0:
                continue
            norad=int(raw)
            if norad>99999:
                unsupported+=1
                continue
            if norad not in seen:
                seen.add(norad)
                candidates.append((inc,norad,row,cat))
        candidates.sort(key=lambda t:t[0])
        print(f'{len(catalog)} catalog objects -> {len(candidates)} in-band eligible candidates; {unsupported} skipped above TLE catalog-number limit')
        now=datetime.now(timezone.utc)
        catalog_time=datetime.fromtimestamp(os.path.getmtime(args.ops_csv),timezone.utc).isoformat()
        missing=outband=stale=notfound=0
        cache_file=open(cache_path,'a',encoding='utf-8')
        for idx,(_,norad,row,cat) in enumerate(candidates,1):
            if norad in cache:
                cached=cache[norad]
                if cached is None:
                    gp=None
                    resp_missing=True        # cached 404 / no GP
                else:
                    gp=parse_tle(cached[0]+'\n'+cached[1],norad)
                    resp_missing=False
            else:
                if fetched_any:
                    time.sleep(args.sleep)
                try:
                    resp=get(session,GP_URL,{'CATNR':str(norad),'FORMAT':'TLE'})
                except requests.RequestException:
                    cache_file.close()
                    print(f'\nCelesTrak unreachable at NORAD {norad}; progress is cached in {cache_path} - rerun the same command to resume.')
                    raise
                fetched_any=True
                resp_missing=resp is None
                gp=parse_tle(resp.text,norad) if resp is not None else None
                if gp is not None:
                    cache_file.write(json.dumps({'norad':norad,'line1':gp['TLE_LINE1'],'line2':gp['TLE_LINE2']})+'\n')
                    cache_file.flush()
                    cache[norad]=(gp['TLE_LINE1'],gp['TLE_LINE2'])
                elif resp is None:
                    cache_file.write(json.dumps({'norad':norad,'nogp':True})+'\n')
                    cache_file.flush()
                    cache[norad]=None
            if resp_missing:
                notfound+=1          # no current GP at CelesTrak (404)
            elif gp is None:
                missing+=1           # GP returned but unparseable/invalid
            elif not (args.alt_min<=gp['PERIAPSIS']<=gp['APOAPSIS']<=args.alt_max and gp['ECCENTRICITY']<0.25):
                outband+=1
            elif args.max_age_days is not None and (now-datetime.fromisoformat(gp['EPOCH']).replace(tzinfo=timezone.utc)).total_seconds()>args.max_age_days*86400:
                stale+=1
            else:
                gp.update({'OBJECT_NAME':gp['OBJECT_NAME'] or row.get('OBJECT_NAME',''),
                           'OBJECT_TYPE':{'PAY':'PAY','R/B':'ROCKET BODY','DEB':'DEBRIS'}[row['OBJECT_TYPE']],
                           'POPULATION_CATEGORY':cat,'SATCAT_OBJECT_TYPE':row['OBJECT_TYPE'],
                           'OPS_STATUS_CODE':row['OPS_STATUS_CODE'],
                           'OPERATIONAL_STATUS':'NONOPERATIONAL' if cat=='NONOPERATIONAL_PAYLOAD' else None,
                           'LAUNCH_DATE':row.get('LAUNCH_DATE') or None,'DECAY_DATE':None,
                           'CATALOG_SOURCE':SATCAT_URL,'OPS_STATUS_SOURCE':SATCAT_URL,
                           'CATALOG_MTIME_UTC':catalog_time,'FETCH_TIME_UTC':now.isoformat()})
                gp['PERIAPSIS']=round(gp['PERIAPSIS'],6)
                gp['APOAPSIS']=round(gp['APOAPSIS'],6)
                records.append(gp)
            if idx%25==0 or idx==len(candidates) or (args.limit and len(records)>=args.limit):
                print(f'[{idx}/{len(candidates)}] {len(records)} kept; {missing} missing/invalid TLE; {notfound} no GP; {outband} outside band; {stale} stale')
            if args.limit and len(records)>=args.limit:
                break
    cache_file.close()
    if not records:
        raise ValueError('No qualifying TLEs; existing outputs left unchanged')
    os.makedirs(os.path.dirname(args.output) or '.',exist_ok=True)
    with open(args.output,'w',encoding='utf-8',newline='\n') as f:
        for rec in records:
            f.write(rec['TLE_LINE1']+'\n'+rec['TLE_LINE2']+'\n')
    with open(args.output+'.meta.json','w',encoding='utf-8') as f:
        json.dump(records,f,indent=2)
    print(f'Saved {len(records)} TLEs to {args.output} and companion metadata')
    if notfound:
        print(f'{notfound} candidates had no current CelesTrak GP (404) and were skipped')
    for cat in ('NONOPERATIONAL_PAYLOAD','ROCKET_BODY','DEBRIS'):
        print(f'{cat}: {sum(r["POPULATION_CATEGORY"]==cat for r in records)}')
    print(f"\n{'inclination bin':>20} {'count':>8}")
    for lo,hi in zip(INC_BIN_EDGES_DEG,INC_BIN_EDGES_DEG[1:]):
        count=sum(lo<=r['INCLINATION']<hi for r in records)
        print(f'{lo:>8}-{hi:<8}deg {count:>8}')
    unbinned=sum(not 0<=r['INCLINATION']<180 for r in records)
    if unbinned:
        print(f"{'unbinned/missing':>20} {unbinned:>8}")


if __name__=='__main__':
    try:
        main()
    except (ValueError,RuntimeError,OSError,requests.RequestException) as exc:
        sys.exit(str(exc))