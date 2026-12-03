"""
fetch_cmip6_data.py
Imports and processes actual CMIP6 thermosteric + dynamic sea level rise data
(variables 'zos' + 'zostoga') from the Google Cloud Public CMIP6 archive
using the ACCESS-CM2 Earth System Model (member r1i1p1f1).

Each map value is a 10-year average (e.g. "2050" = 2041-2050) to smooth out
year-to-year noise like El Nino. Saves one value per decade from 2020 to 2100.

Caches the processed ACCESS-CM2 anomalies locally in data/access_cm2_decades.npz
and regrids onto a true, uniform geographic grid (lat/lon) in data/ocean_grid.json.
"""

import sys
import os
import json
import numpy as np

def main():
    try:
        import pandas as pd
        import xarray as xr
        import zarr
        import gcsfs
    except ImportError as e:
        print(f"Missing required climate package: {e}")
        print("Please install via: pip install xarray zarr gcsfs cftime pandas")
        sys.exit(1)

    # Decades shown on the year slider. "2050" means the 2041-2050 average.
    YEARS = [2020, 2030, 2040, 2050, 2060, 2070, 2080, 2090, 2100]

    cache_path = "data/access_cm2_decades.npz"

    if os.path.exists(cache_path):
        print(f"Loading cached CMIP6 ACCESS-CM2 decade averages from {cache_path}...")
        cache = np.load(cache_path)
        high_full = cache["high"]   # shape (n_years, lat, lon)
        low_full = cache["low"]
        lat_full = cache["lats"]
        lon_full = cache["lons"]
        need_download = False
    else:
        need_download = True

    if need_download:
        print("Step 1/5: Loading Google Cloud CMIP6 catalog...")
        df = pd.read_csv('https://storage.googleapis.com/cmip6/cmip6-zarr-consolidated-stores.csv')
        gcs = gcsfs.GCSFileSystem(token='anon')

        SOURCE = 'ACCESS-CM2'
        GRID = 'gn'
        MEMBER = 'r1i1p1f1'

        def rows(exp, activity, var):
            return df.query(
                f"activity_id=='{activity}' & table_id=='Omon' & variable_id=='{var}' "
                f"& experiment_id=='{exp}' & source_id=='{SOURCE}' & grid_label=='{GRID}' "
                f"& member_id=='{MEMBER}'"
            )

        print(f"Step 2/5: Querying historical, SSP1-2.6, and SSP5-8.5 stores for {SOURCE} ({MEMBER})...")
        def load_store(exp, activity, var):
            row = rows(exp, activity, var).iloc[0]
            return xr.open_zarr(gcs.get_mapper(row.zstore), consolidated=True)

        print("Step 3/5: Loading zos and zostoga zarr stores from GCS...")
        hist_zos = load_store('historical', 'CMIP', 'zos')
        ssp585_zos = load_store('ssp585', 'ScenarioMIP', 'zos')
        ssp126_zos = load_store('ssp126', 'ScenarioMIP', 'zos')

        hist_zostoga = load_store('historical', 'CMIP', 'zostoga')
        ssp585_zostoga = load_store('ssp585', 'ScenarioMIP', 'zostoga')
        ssp126_zostoga = load_store('ssp126', 'ScenarioMIP', 'zostoga')

        print("Step 4/5: Computing annual mean (zos + zostoga) anomalies vs 1995-2014 baseline (in cm)...")
        def to_change(ssp_zos_ds, ssp_zostoga_ds):
            z = xr.concat([hist_zos.zos.sel(time=slice("1995", "2014")),
                           ssp_zos_ds.zos.sel(time=slice("2015", "2100"))], dim="time")
            annual_z = (z * 100).groupby("time.year").mean("time").load() # convert m to cm
            base_z = annual_z.sel(year=slice(1995, 2014)).mean("year")
            zos_anom = annual_z - base_z

            zt = xr.concat([hist_zostoga.zostoga.sel(time=slice("1995", "2014")),
                            ssp_zostoga_ds.zostoga.sel(time=slice("2015", "2100"))], dim="time")
            annual_zt = (zt * 100).groupby("time.year").mean("time").load() # convert m to cm
            base_zt = annual_zt.sel(year=slice(1995, 2014)).mean("year")
            zostoga_anom = annual_zt - base_zt

            # Combine global thermosteric expansion (zostoga) + regional dynamic topography (zos)
            return zos_anom + zostoga_anom

        high_chg = to_change(ssp585_zos, ssp585_zostoga)
        low_chg = to_change(ssp126_zos, ssp126_zostoga)

        # 10-year average ending in each decade year (e.g. 2041-2050 for 2050)
        def decade_mean(chg, yr):
            return chg.sel(year=slice(yr - 9, yr)).mean("year")

        high_full = np.stack([decade_mean(high_chg, yr).values for yr in YEARS])
        low_full = np.stack([decade_mean(low_chg, yr).values for yr in YEARS])
        lat_full = high_chg.latitude.values
        lon_full = high_chg.longitude.values

        print(f"Caching {SOURCE} decade averages to {cache_path}...")
        np.savez_compressed(cache_path, high=high_full, low=low_full, lats=lat_full, lons=lon_full)

        # Study Regions as defined in the proposal notebook
        regions_def = {
            "west-coast":      {"name": "US West Coast",         "box": (32, 48, 230, 243)},
            "northeast":       {"name": "US Northeast Coast",    "box": (38, 45, 286, 293)},  # NJ to Maine
            "gulf-coast":      {"name": "US Gulf of Mexico",     "box": (18, 30, 262, 278)},
            "hawaii":          {"name": "Hawaii",                "box": (18, 23, 199, 206)},
            "bangladesh":      {"name": "Bangladesh & Bay of Bengal", "box": (18, 24, 85, 93)},
            "pacific-atolls":  {"name": "Pacific Atolls (Tuvalu)",   "box": (-10, 2, 175, 185)}
        }

        def region_mask(da, box):
            la0, la1, lo0, lo1 = box
            lon = da.longitude % 360
            return (da.latitude >= la0) & (da.latitude <= la1) & (lon >= lo0) & (lon <= lo1)

        def region_mean(da, box):
            w = np.cos(np.deg2rad(da.latitude)).fillna(0)
            return float(da.where(region_mask(da, box)).weighted(w).mean(dim=da.latitude.dims).values)

        w_glob = np.cos(np.deg2rad(high_chg.latitude)).fillna(0)
        
        print("Step 5/5: Updating scenarios.json with actual empirical model values...")
        with open("data/scenarios.json", "r") as f:
            scenarios_json = json.load(f)

        def set_metric(reg_key, scen, yr, val):
            scenarios_json["regions"][reg_key]["metrics"][scen][str(yr)] = {
                "rise_cm": round(val, 1), "rise_in": round(val / 2.54, 1)}

        for yr in YEARS:
            h_val = float(decade_mean(high_chg, yr).weighted(w_glob).mean(dim=high_chg.latitude.dims).values)
            l_val = float(decade_mean(low_chg, yr).weighted(w_glob).mean(dim=low_chg.latitude.dims).values)
            for reg_target in ["global", "conclusion"]:
                if reg_target in scenarios_json["regions"]:
                    set_metric(reg_target, "ssp585", yr, h_val)
                    set_metric(reg_target, "ssp126", yr, l_val)

        # Compute Regional means for each defined region
        for reg_key, reg_info in regions_def.items():
            if reg_key in scenarios_json["regions"]:
                box = reg_info["box"]
                for yr in YEARS:
                    set_metric(reg_key, "ssp585", yr, region_mean(decade_mean(high_chg, yr), box))
                    set_metric(reg_key, "ssp126", yr, region_mean(decade_mean(low_chg, yr), box))

        # Keep years in order (2020, 2030, ...) in the saved file
        for reg in scenarios_json["regions"].values():
            for scen in reg["metrics"]:
                reg["metrics"][scen] = dict(sorted(reg["metrics"][scen].items()))

        with open("data/scenarios.json", "w") as f:
            json.dump(scenarios_json, f, indent=2)

        print("Successfully updated data/scenarios.json with actual CMIP6 model results!")

    # ========================================================
    # TRUE REGULAR GEOGRAPHIC GRID REGRIDDING
    # ========================================================
    # Regrid from curvilinear ocean coordinates onto a uniform,
    # regular geographic lat/lon grid (2.0° lat x 2.5° lon).
    # This provides a 60 FPS responsive balance for real-time SVG rendering without lag.
    print(f"Regridding ACCESS-CM2 ocean anomalies onto optimized uniform grid (2.0° lat x 2.5° lon)...")
    valid_mask = ~np.isnan(high_full[-1])
    lats_v = lat_full[valid_mask]
    lons_v = (lon_full[valid_mask] % 360)
    lons_v = np.where(lons_v > 180, lons_v - 360, lons_v)

    dlat = 2.0
    dlon = 2.5
    target_lats = np.arange(-78.0, 80.0, dlat)
    target_lons = np.arange(-180.0, 180.0, dlon)
    n_lats = len(target_lats)
    n_lons = len(target_lons)

    lat_idx = np.digitize(lats_v, target_lats - dlat / 2.0) - 1
    lon_idx = np.digitize(lons_v, target_lons - dlon / 2.0) - 1
    in_bounds = (lat_idx >= 0) & (lat_idx < n_lats) & (lon_idx >= 0) & (lon_idx < n_lons)

    idx_lat = lat_idx[in_bounds]
    idx_lon = lon_idx[in_bounds]

    def bin_and_smooth(vals_full):
        grid = np.zeros((n_lats, n_lons))
        counts = np.zeros((n_lats, n_lons))
        vals = vals_full[valid_mask][in_bounds]
        for l, m, val in zip(idx_lat, idx_lon, vals):
            grid[l, m] += val
            counts[l, m] += 1
        mask = counts > 0
        grid[mask] /= counts[mask]
        grid[~mask] = np.nan

        # Fill isolated 1-cell coastal boundary gaps where >= 5 of 8 neighbors are valid ocean
        filled = grid.copy()
        for j in range(1, n_lats - 1):
            for i in range(n_lons):
                if np.isnan(grid[j, i]):
                    nbrs = []
                    for dj in [-1, 0, 1]:
                        for di in [-1, 0, 1]:
                            if dj == 0 and di == 0: continue
                            ni = (i + di) % n_lons
                            v = grid[j + dj, ni]
                            if not np.isnan(v):
                                nbrs.append(v)
                    if len(nbrs) >= 5:
                        filled[j, i] = np.mean(nbrs)
        return filled

    high_grids = [bin_and_smooth(high_full[k]) for k in range(len(YEARS))]
    low_grids = [bin_and_smooth(low_full[k]) for k in range(len(YEARS))]

    # Build GeoJSON features with strict seamless tiling
    # Nominal overlap of 0.05 deg guarantees zero subpixel anti-aliasing gaps on any display
    dlon_half = dlon / 2.0 + 0.05
    dlat_half = dlat / 2.0 + 0.05

    features = []
    for j in range(n_lats):
        lat = float(target_lats[j])
        for i in range(n_lons):
            if np.isnan(high_grids[-1][j, i]):
                continue # Skip land points

            lon = float(target_lons[i])

            lon_min = max(-180.0, round(lon - dlon_half, 3))
            lon_max = min(180.0, round(lon + dlon_half, 3))
            lat_min = max(-80.0, round(lat - dlat_half, 3))
            lat_max = min(80.0, round(lat + dlat_half, 3))

            # D3.js spherical polygon convention (clockwise winding order in planar projection):
            # bottom-left -> top-left -> top-right -> bottom-right -> bottom-left
            p0 = [lon_min, lat_min]
            p1 = [lon_min, lat_max]
            p2 = [lon_max, lat_max]
            p3 = [lon_max, lat_min]

            # One value per scenario per decade, e.g. "ssp585_2050"
            props = {}
            for k, yr in enumerate(YEARS):
                props[f"ssp126_{yr}"] = float(round(low_grids[k][j, i], 1))
                props[f"ssp585_{yr}"] = float(round(high_grids[k][j, i], 1))

            features.append({
                "type": "Feature",
                "properties": props,
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[p0, p1, p2, p3, p0]]
                }
            })

    with open("data/ocean_grid.json", "w") as f:
        json.dump({"type": "FeatureCollection", "features": features}, f)

    print(f"Successfully generated data/ocean_grid.json with {len(features)} seamless, uniform geographic ocean cells!")

if __name__ == "__main__":
    main()
