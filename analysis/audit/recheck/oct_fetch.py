"""October 2026 extension fetch. Pre-registered in audit/PREREGISTRATION_october2026.md.
Hour convention replicated from src/fetch_nea.py: shifted = ts - 1h; date = shifted.date;
hour_ending = shifted.hour + 1. Verified against the frozen record on the overlap."""
import sys, time, json, os
from pathlib import Path
import numpy as np, pandas as pd, requests
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/"src"))
import config as C
OUTD=ROOT/"data"/"interim"/"oct_ext"; OUTD.mkdir(parents=True, exist_ok=True)
UA={"User-Agent":"IS630-academic"}
START, END = "2026-09-20", "2026-10-27"      # overlap from 20 Sep to validate the seam

def get(url, params=None, tries=4):
    for i in range(tries):
        try:
            r=requests.get(url, params=params, timeout=60, headers=UA)
            if r.status_code==200: return r
            print(f"   HTTP {r.status_code} {url}", flush=True)
        except Exception as e:
            print(f"   retry {i}: {type(e).__name__}", flush=True)
        time.sleep(3*(i+1))
    return None

# ---------------- 1. NEA ----------------
def fetch_nea():
    rows_psi, rows_pm = [], []
    days = pd.date_range(START, pd.Timestamp(END)+pd.Timedelta(days=1), freq="D")
    for d in days:
        ds=d.strftime("%Y-%m-%d")
        for ep, store in (("psi", rows_psi), ("pm25", rows_pm)):
            r=get(f"https://api-open.data.gov.sg/v2/real-time/api/{ep}", {"date": ds})
            if r is None: continue
            for it in r.json().get("data",{}).get("items",[]):
                ts=pd.Timestamp(it["timestamp"])
                sh=ts - pd.Timedelta(hours=1)
                rec=dict(date=sh.normalize().tz_localize(None), hour_ending=sh.hour+1)
                rd=it.get("readings",{})
                key = "psi_twenty_four_hourly" if ep=="psi" else "pm25_one_hourly"
                vals=rd.get(key) or {}
                for reg,v in vals.items():
                    if reg in C.NEA_REGIONS and v is not None:
                        store.append({**rec, "region":reg, "value":float(v)})
        time.sleep(0.15)
    psi=pd.DataFrame(rows_psi).drop_duplicates(["date","hour_ending","region"])
    pm =pd.DataFrame(rows_pm ).drop_duplicates(["date","hour_ending","region"])
    print(f"  NEA psi rows {len(psi)}  pm rows {len(pm)}", flush=True)
    psi.to_parquet(OUTD/"psi_hourly.parquet"); pm.to_parquet(OUTD/"pm25_hourly.parquet")
    return psi, pm

# ---------------- 2. WEATHER ----------------
def fetch_weather():
    out={}
    for name,(lat,lon) in C.WEATHER_POINTS.items():
        r=get("https://archive-api.open-meteo.com/v1/archive",
              {"latitude":lat,"longitude":lon,"start_date":START,"end_date":END,
               "hourly":",".join(C.WEATHER_HOURLY_VARS),"timezone":"GMT"})
        if r is None:
            print(f"  weather FAILED {name}", flush=True); continue
        h=r.json()["hourly"]
        df=pd.DataFrame(h); df["time"]=pd.to_datetime(df["time"])
        out[name]=df
        print(f"  weather {name}: {df.shape}", flush=True)
        time.sleep(2)
    pd.to_pickle(out, OUTD/"weather_raw.pkl")
    return out

# ---------------- 3. FIRES ----------------
def fetch_fires():
    env=dict(l.strip().split("=",1) for l in (ROOT/".secrets"/"firms.env").read_text().splitlines() if "=" in l)
    key=env.get("FIRMS_MAP_KEY") or list(env.values())[0]
    lats=[b.lat_min for b in C.SOURCE_BOXES]+[b.lat_max for b in C.SOURCE_BOXES]
    lons=[b.lon_min for b in C.SOURCE_BOXES]+[b.lon_max for b in C.SOURCE_BOXES]
    bbox=f"{min(lons)},{min(lats)},{max(lons)},{max(lats)}"
    frames=[]
    d=pd.Timestamp(START)
    while d<=pd.Timestamp(END):
        n=min(5,(pd.Timestamp(END)-d).days+1)
        url=(f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/"
             f"VIIRS_SNPP_NRT/{bbox}/{n}/{d:%Y-%m-%d}")
        r=get(url)
        if r is not None and "latitude" in r.text[:300]:
            frames.append(pd.read_csv(pd.io.common.StringIO(r.text)))
            print(f"  fires {d:%Y-%m-%d} +{n}d rows {len(frames[-1])}", flush=True)
        else:
            print(f"  fires {d:%Y-%m-%d} NO DATA  head={None if r is None else r.text[:120]}", flush=True)
        d+=pd.Timedelta(days=n); time.sleep(2)
    if not frames:
        print("  NO FIRE DATA AT ALL", flush=True); return None
    f=pd.concat(frames, ignore_index=True).drop_duplicates()
    f.to_parquet(OUTD/"fires_raw.parquet")
    print(f"  fires total rows {len(f)}", flush=True)
    return f

if __name__=="__main__":
    print("=== OCTOBER 2026 EXTENSION FETCH ===", flush=True)
    print("1/3 NEA", flush=True);     fetch_nea()
    print("2/3 weather", flush=True); fetch_weather()
    print("3/3 fires", flush=True);   fetch_fires()
    print("=== FETCH COMPLETE ===", flush=True)
