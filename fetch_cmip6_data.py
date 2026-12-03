"""
fetch_cmip6_data.py
Imports and processes actual CMIP6 thermosteric + dynamic sea level rise data
(variables 'zos' + 'zostoga') from the Google Cloud Public CMIP6 archive
using the ACCESS-CM2 Earth System Model (member r1i1p1f1).

Caches the processed ACCESS-CM2 anomalies locally in data/access_cm2_cache.npz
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

    cache_path = "data/access_cm2_cache.npz"

    if os.path.exists(cache_path):
        print(f"Loading cached CMIP6 ACCESS-CM2 anomaly fields from {cache_path}...")
        cache = np.load(cache_path)
        h_2050_full = cache["high_2050"]
        h_2100_full = cache["high_2100"]
        l_2050_full = cache["low_2050"]
        l_2100_full = cache["low_2100"]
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

        h_2050_full = high_chg.sel(year=2050).values
        h_2100_full = high_chg.sel(year=2100).values
        l_2050_full = low_chg.sel(year=2050).values
        l_2100_full = low_chg.sel(year=2100).values
        lat_full = high_chg.latitude.values
        lon_full = high_chg.longitude.values

        print(f"Caching processed {SOURCE} anomalies to {cache_path}...")
        np.savez_compressed(
            cache_path,
            high_2050=h_2050_full,
            high_2100=h_2100_full,
            low_2050=l_2050_full,
            low_2100=l_2100_full,
            lats=lat_full,
            lons=lon_full
        )

        # Study Regions as defined in the proposal notebook
        regions_def = {
            "west-coast":      {"name": "US West Coast",         "box": (32, 48, 230, 243)},
            "east-coast":      {"name": "US East Coast",         "box": (30, 44, 280, 292)},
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

        for yr in [2050, 2100]:
            h_val = float(high_chg.sel(year=yr).weighted(w_glob).mean(dim=high_chg.latitude.dims).values)
            l_val = float(low_chg.sel(year=yr).weighted(w_glob).mean(dim=low_chg.latitude.dims).values)
            for reg_target in ["global", "conclusion"]:
                if reg_target in scenarios_json["regions"]:
                    if str(yr) in scenarios_json["regions"][reg_target]["metrics"]["ssp585"]:
                        scenarios_json["regions"][reg_target]["metrics"]["ssp585"][str(yr)]["rise_cm"] = round(h_val, 1)
                        scenarios_json["regions"][reg_target]["metrics"]["ssp585"][str(yr)]["rise_in"] = round(h_val / 2.54, 1)
                    if str(yr) in scenarios_json["regions"][reg_target]["metrics"]["ssp126"]:
                        scenarios_json["regions"][reg_target]["metrics"]["ssp126"][str(yr)]["rise_cm"] = round(l_val, 1)
                        scenarios_json["regions"][reg_target]["metrics"]["ssp126"][str(yr)]["rise_in"] = round(l_val / 2.54, 1)

        # Compute Regional means for each defined region
        for reg_key, reg_info in regions_def.items():
            if reg_key in scenarios_json["regions"]:
                box = reg_info["box"]
                for yr in [2050, 2100]:
                    h_val = region_mean(high_chg.sel(year=yr), box)
                    l_val = region_mean(low_chg.sel(year=yr), box)

                    scenarios_json["regions"][reg_key]["metrics"]["ssp585"][str(yr)]["rise_cm"] = round(h_val, 1)
                    scenarios_json["regions"][reg_key]["metrics"]["ssp585"][str(yr)]["rise_in"] = round(h_val / 2.54, 1)
                    scenarios_json["regions"][reg_key]["metrics"]["ssp126"][str(yr)]["rise_cm"] = round(l_val, 1)
                    scenarios_json["regions"][reg_key]["metrics"]["ssp126"][str(yr)]["rise_in"] = round(l_val / 2.54, 1)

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
    valid_mask = ~np.isnan(h_2100_full)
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

    h_2100_grid = bin_and_smooth(h_2100_full)
    h_2050_grid = bin_and_smooth(h_2050_full)
    l_2100_grid = bin_and_smooth(l_2100_full)
    l_2050_grid = bin_and_smooth(l_2050_full)

    # Build GeoJSON features with strict seamless tiling
    # Nominal overlap of 0.05 deg guarantees zero subpixel anti-aliasing gaps on any display
    dlon_half = dlon / 2.0 + 0.05
    dlat_half = dlat / 2.0 + 0.05

    features = []
    for j in range(n_lats):
        lat = float(target_lats[j])
        for i in range(n_lons):
            val_h = h_2100_grid[j, i]
            if np.isnan(val_h):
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

            features.append({
                "type": "Feature",
                "properties": {
                    "ssp126_2050": float(round(l_2050_grid[j, i], 1)),
                    "ssp126_2100": float(round(l_2100_grid[j, i], 1)),
                    "ssp585_2050": float(round(h_2050_grid[j, i], 1)),
                    "ssp585_2100": float(round(val_h, 1))
                },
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
