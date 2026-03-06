#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import time
import numpy as np
import pandas as pd
import folium
from folium.plugins import MarkerCluster
from scipy.spatial import cKDTree

CORRECTION_FACTOR = 1.28

DEPOT_LAT = 52.2640589
DEPOT_LON = 10.5401095

VEHICLE_CAPACITY = 250

VEHICLE_SPEED_KMH = 30.0
DRIVER_COST_EUR_PER_H = 30.0
FUEL_L_PER_100KM = 11.9
CO2_G_PER_KM = 247.0
FUEL_PRICE_EUR_PER_L = 1.8

ALPHA = 0.5

K_NEIGHBORS_SAVINGS = 30

SAVE_MAPS = True
ADD_ALL_CUSTOMER_MARKERS = True

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(a))
    return R * c * CORRECTION_FACTOR

def vehicle_cost_per_km():
    return (DRIVER_COST_EUR_PER_H / VEHICLE_SPEED_KMH) + (FUEL_L_PER_100KM / 100.0) * FUEL_PRICE_EUR_PER_L

def co2_kg_per_km():
    return CO2_G_PER_KM / 1000.0

def objective_weight_per_km():
    return ALPHA * vehicle_cost_per_km() + (1.0 - ALPHA) * co2_kg_per_km()

def route_distance_km(route, lat, lon):
    d = 0.0
    pl, pn = float(DEPOT_LAT), float(DEPOT_LON)
    for i in route:
        d += float(haversine_km(pl, pn, lat[i], lon[i]))
        pl, pn = float(lat[i]), float(lon[i])
    d += float(haversine_km(pl, pn, DEPOT_LAT, DEPOT_LON))
    return float(d)

def evaluate(routes, lat, lon, demand):
    distance_km = float(sum(route_distance_km(r, lat, lon) for r in routes))
    time_h = float(distance_km / VEHICLE_SPEED_KMH)
    fuel_l = float(distance_km * FUEL_L_PER_100KM / 100.0)
    fuel_cost = float(fuel_l * FUEL_PRICE_EUR_PER_L)
    driver_cost = float(time_h * DRIVER_COST_EUR_PER_H)
    total_cost = float(fuel_cost + driver_cost)
    co2_kg = float(distance_km * CO2_G_PER_KM / 1000.0)
    return {
        "num_routes": int(len(routes)),
        "distance_km": distance_km,
        "time_h": time_h,
        "fuel_l": fuel_l,
        "fuel_cost_eur": fuel_cost,
        "driver_cost_eur": driver_cost,
        "total_cost_eur": total_cost,
        "co2_kg": co2_kg,
    }

def validate_all_customers(routes, n, demand):
    served = [i for r in routes for i in r]
    if len(set(served)) != n:
        missing = sorted(set(range(n)) - set(served))
        raise RuntimeError(f"Nicht alle Kunden beliefert. Missing={len(missing)} (first 20): {missing[:20]}")
    if len(served) != n:
        raise RuntimeError("Doppelte Kunden in Routen gefunden.")
    for r in routes:
        if int(demand[r].sum()) > VEHICLE_CAPACITY:
            raise RuntimeError("Kapazität überschritten.")
    if int(sum(demand[i] for i in served)) != int(demand.sum()):
        raise RuntimeError("Nachfragesumme stimmt nicht.")

def legend_html():
    return """
    <div style="
        position: fixed;
        bottom: 30px;
        left: 30px;
        z-index: 9999;
        background: white;
        padding: 12px 14px;
        border: 1px solid #999;
        box-shadow: 0 1px 6px rgba(0,0,0,0.15);
        font-size: 14px;
    ">
      <div style="font-weight:700; margin-bottom:8px;">Legende</div>
      <div><span style="display:inline-block;width:10px;height:10px;background:#d62728;margin-right:8px;"></span>Depot</div>
      <div><span style="display:inline-block;width:10px;height:10px;background:#2ca02c;margin-right:8px;"></span>Kunde</div>
      <div style="margin-top:6px;"><span style="display:inline-block;width:18px;height:3px;background:#08306b;margin-right:8px;vertical-align:middle;"></span>Lieferfahrzeug-Route</div>
    </div>
    """

def make_map(out_html, title, customers_df, routes):
    m = folium.Map(location=[DEPOT_LAT, DEPOT_LON], zoom_start=12, tiles="CartoDB positron", control_scale=True)
    folium.RegularPolygonMarker(
        location=[DEPOT_LAT, DEPOT_LON],
        number_of_sides=4,
        radius=9,
        color="#d62728",
        fill=True,
        fill_color="#d62728",
        popup="Depot"
    ).add_to(m)

    if ADD_ALL_CUSTOMER_MARKERS:
        cust_cluster = MarkerCluster(name="Kunden").add_to(m)
        for i, row in customers_df.iterrows():
            popup = f"Kunde<br>{int(row['id_house'])}<br>Pakete:<br>{int(row['num_packages'])}"
            folium.CircleMarker(
                location=[float(row["lat"]), float(row["lon"])],
                radius=2,
                color="#2ca02c",
                fill=True,
                fill_color="#2ca02c",
                fill_opacity=0.9,
                popup=popup,
                tooltip=f"Kunde {int(row['id_house'])} – Pakete: {int(row['num_packages'])}"
            ).add_to(cust_cluster)

    lat = customers_df["lat"].to_numpy(dtype=float)
    lon = customers_df["lon"].to_numpy(dtype=float)
    dem = customers_df["num_packages"].to_numpy(dtype=int)

    for r_idx, r in enumerate(routes, start=1):
        coords = [[DEPOT_LAT, DEPOT_LON]] + [[float(lat[i]), float(lon[i])] for i in r] + [[DEPOT_LAT, DEPOT_LON]]
        start_packs = int(dem[r].sum())
        lines = [f"Lieferfahrzeug {r_idx} – Startpakete: {start_packs}", f"Start Depot: {start_packs} Pakete"]
        rest = start_packs
        for i in r:
            delivered = int(dem[i])
            rest -= delivered
            lines.append(f"Kunde {int(customers_df.loc[i,'id_house'])}: liefert {delivered} → Rest {rest}")
        lines.append(f"Ende Depot: Rest {rest}")
        folium.PolyLine(coords, color="#08306b", weight=3, opacity=0.9, popup="<br>".join(lines)).add_to(m)

    folium.LayerControl().add_to(m)
    m.get_root().html.add_child(folium.Element(legend_html()))
    m.get_root().html.add_child(folium.Element(
        f'<div style="position:fixed;top:20px;left:20px;z-index:9999;background:white;padding:8px 10px;border:1px solid #999;font-weight:700;">{title}</div>'
    ))
    m.save(out_html)


def farthest_insertion(lat, lon, demand):
    n = len(lat)
    unserved = np.ones(n, dtype=bool)
    dist_depot = haversine_km(DEPOT_LAT, DEPOT_LON, lat, lon)

    w = objective_weight_per_km()
    routes = []

    while unserved.any():
        seed = int(np.argmax(dist_depot * unserved))
        route = [seed]
        load = int(demand[seed])
        unserved[seed] = False

        min_dist_to_route = np.full(n, np.inf)
        min_dist_to_route = np.minimum(min_dist_to_route, haversine_km(lat[seed], lon[seed], lat, lon))
        min_dist_to_route[~unserved] = -1.0

        while True:
            feas = np.where(unserved & (demand <= (VEHICLE_CAPACITY - load)))[0]
            if len(feas) == 0:
                break

            cand = int(feas[np.argmax(min_dist_to_route[feas])])

            seq = [-1] + route + [-1]
            best_pos = 0
            best_inc = float("inf")
            for pos in range(1, len(seq)):
                a = seq[pos - 1]
                b = seq[pos]
                lat_a, lon_a = (DEPOT_LAT, DEPOT_LON) if a == -1 else (lat[a], lon[a])
                lat_b, lon_b = (DEPOT_LAT, DEPOT_LON) if b == -1 else (lat[b], lon[b])

                inc_km = float(
                    haversine_km(lat_a, lon_a, lat[cand], lon[cand])
                    + haversine_km(lat[cand], lon[cand], lat_b, lon_b)
                    - haversine_km(lat_a, lon_a, lat_b, lon_b)
                )
                inc = inc_km * w
                if inc < best_inc:
                    best_inc = inc
                    best_pos = pos - 1

            route.insert(best_pos, cand)
            load += int(demand[cand])
            unserved[cand] = False
            min_dist_to_route = np.minimum(min_dist_to_route, haversine_km(lat[cand], lon[cand], lat, lon))
            min_dist_to_route[~unserved] = -1.0

        routes.append(route)

    return routes

def run(excel_path, out_root="case1_farthest_insertion"):
    xls = pd.ExcelFile(excel_path)
    sheets = sorted([s for s in xls.sheet_names if re.fullmatch(r"S[123]_[1-5]", s)])
    if not sheets:
        raise RuntimeError("Keine Szenario-Sheets gefunden (S1_1 .. S3_5).")

    import os
    print("=== Case 1: Direktbelieferung Depot -> Kunden ===")
    print("=== Heuristic: Farthest Insertion (multiobjective, simple) ===")
    print(f"Excel: {excel_path} | Output: {out_root}\n")

    for scen in ["S1", "S2", "S3"]:
        scen_dir = f"{out_root}/{scen}"
        os.makedirs(scen_dir, exist_ok=True)
        rows = []

        for day in range(1, 6):
            sheet = f"{scen}_{day}"
            if sheet not in sheets:
                continue
            df = pd.read_excel(excel_path, sheet_name=sheet)
            required = {"id_house", "num_packages", "lat", "lon"}
            if not required.issubset(df.columns):
                raise RuntimeError(f"{sheet} muss Spalten {sorted(required)} enthalten.")

            lat = df["lat"].to_numpy(dtype=float)
            lon = df["lon"].to_numpy(dtype=float)
            dem = df["num_packages"].to_numpy(dtype=int)

            t0 = time.perf_counter()
            routes = farthest_insertion(lat, lon, dem)
            t1 = time.perf_counter()

            validate_all_customers(routes, len(df), dem)
            metrics = evaluate(routes, lat, lon, dem)
            runtime = float(t1 - t0)

            print(f"[{sheet}] routes={metrics['num_routes']} km={metrics['distance_km']:.1f} "
                  f"costEUR={metrics['total_cost_eur']:.2f} co2KG={metrics['co2_kg']:.2f} timeSec={runtime:.3f}")

            rows.append({
                **metrics,
                "runtime_total_s": runtime,
                "customers": int(len(df)),
                "scenario": sheet
            })

            if SAVE_MAPS:
                out_html = f"{scen_dir}/{sheet}_FI.html"
                make_map(out_html, f"{sheet} – FI", df, routes)

        out_csv = f"{scen_dir}/{scen}_FI_results.csv"
        pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
        print(f"\nSaved: {out_csv}\n")

    print("Done.")

if __name__ == "__main__":
    import sys
    excel_path = sys.argv[1] if len(sys.argv) > 1 else "Daten_Knoten.xlsx"
    out_root = sys.argv[2] if len(sys.argv) > 2 else "case1_farthest_insertion_v2"
    run(excel_path, out_root=out_root)
