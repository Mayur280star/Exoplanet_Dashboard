import os
os.environ["PANDAS_IGNORE_PYARROW"] = "1"

import numpy as np
import pandas as pd
from lightkurve import search_lightcurvefile
from astroquery.ipac.nexsci.nasa_exoplanet_archive import NasaExoplanetArchive

# Folder to save CSVs
OUTPUT_DIR = "kepler_lightcurves_csv"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("🔭 Fetching Kepler planet candidate data from NASA archive...")

# ✅ Correct table and field names
table = NasaExoplanetArchive.query_criteria(
    table="cumulative",
    select="kepid, kepoi_name, koi_disposition",
    where="koi_disposition in ('CONFIRMED','CANDIDATE','FALSE POSITIVE')"
)

# 2️⃣ Choose 5 with distinct dispositions
selected = []
dispositions_seen = set()
for row in table:
    disp = row["koi_disposition"]
    if disp not in dispositions_seen:
        selected.append(row)
        dispositions_seen.add(disp)
    if len(selected) >= 5:
        break

print("\n🎯 Selected targets:")
for s in selected:
    print(f"{s['kepid']}  {s['kepoi_name']}  ({s['koi_disposition']})")

# 3️⃣ Download & save light curves
for s in selected:
    kepid = s["kepid"]
    name = s["kepoi_name"]
    disp = s["koi_disposition"]

    print(f"\n📡 Fetching {name} (KIC {kepid}) [{disp}]")

    try:
        lcf = search_lightcurvefile(f"KIC {kepid}", mission="Kepler", cadence="long").download(1)
        lc = lcf.PDCSAP_FLUX  # corrected flux

        time = lc.time.value
        flux = lc.flux.value

        mask = (~np.isnan(time)) & (~np.isnan(flux))
        time, flux = time[mask], flux[mask]

        # Normalize to length 2000
        if len(flux) >= 2000:
            time, flux = time[:2000], flux[:2000]
        else:
            pad_len = 2000 - len(flux)
            time = np.concatenate([time, np.full(pad_len, time[-1])])
            flux = np.concatenate([flux, np.full(pad_len, flux[-1])])

        df = pd.DataFrame({"time": time, "flux": flux})
        fname = f"{name.replace('/', '_')}_{kepid}_{disp}.csv"
        outpath = os.path.join(OUTPUT_DIR, fname)
        df.to_csv(outpath, index=False)

        print(f"✅ Saved CSV: {outpath}")

    except Exception as e:
        print(f"⚠️ Failed for {kepid}: {e}")

print("\n✅ Done fetching light curves.")
