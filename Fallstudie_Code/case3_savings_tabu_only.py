"""
Fallstudie WS 2025/26 – Fall 3: Kombination Direktbelieferung + Hubs + Lastenräder
Eröffnungsverfahren: Savings
Meta-Heuristik: Reactive Tabu Search (Swap-Nachbarschaft)

Dieses Skript
- liest 'Daten_Knoten.xlsx'
- ordnet alle Kunden ihrem nächstgelegenen Hub zu
- wählt bis zu MAX_BIKE_HUBS Hubs als Lastenrad-Hubs
- begrenzt pro Lastenrad-Hub die Anzahl der Lastenradtouren auf MAX_BIKE_TOURS_PER_HUB
- teilt Kunden in:
    * Kunden, die per Lastenrad vom Hub beliefert werden
    * Kunden, die direkt per Lieferfahrzeug beliefert werden
- plant Touren:
    * Lieferfahrzeuge: Depot -> (Hubs + direkte Kunden) -> Depot
    * Lastenräder: Hub -> ausgewählte Kunden -> Hub
- nutzt Savings als Eröffnungsverfahren und Reactive Tabu Search zur Verbesserung
- berechnet Kosten (Euro), CO2 (kg), Rechenzeiten, Anzahl Fahrzeuge / Bikes
- erzeugt Folium-Karten für jede Tag/Szenario-Kombination
"""

import math
import time
import os
import re
import argparse
from typing import List, Dict, Tuple

import pandas as pd
import folium


XLSX_PATH = "Daten_Knoten.xlsx"

DEPOT_LAT = 52.2640589
DEPOT_LON = 10.5401095

DETOUR_FACTOR = 1.28  # Straßennetz-Faktor

CAPACITY_VAN = 250
SPEED_VAN_KMPH = 30.0
FUEL_L_PER_100KM = 11.9
CO2_G_PER_KM_VAN = 247.0
DRIVER_COST_VAN_EUR_PER_H = 30.0

CAPACITY_BIKE = 10
SPEED_BIKE_KMPH = 15.0
DRIVER_COST_BIKE_EUR_PER_H = 25.0
CO2_G_PER_KM_BIKE = 0.0

HUB_FIX_COST_EUR_PER_DAY = 100.0
MAX_BIKE_HUBS = 10
MAX_BIKE_TOURS_PER_HUB = 20

FUEL_EUR_PER_L = 1.8
MAX_CUSTOMERS_PER_DAY = -1          # -1 = alle
OUTPUT_DIR = "case3_savings_tabu_only"



def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Luftlinie in km (Großkreisdistanz)."""
    R = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def road_distance_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Straßennetzdistanz als Faktor * Luftlinie."""
    return DETOUR_FACTOR * haversine_km(a[0], a[1], b[0], b[1])


def build_distance_matrix(coords: List[Tuple[float, float]]) -> List[List[float]]:
    """Vollständige Distanzmatrix für eine Koordinatenliste."""
    n = len(coords)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = road_distance_km(coords[i], coords[j])
            D[i][j] = d
            D[j][i] = d
    return D


def route_distance(route: List[int], D: List[List[float]]) -> float:
    """Distanz einer Route (Sequenz von Knoten-Indizes)."""
    dist = 0.0
    for i in range(len(route) - 1):
        dist += D[route[i]][route[i + 1]]
    return dist



def _swap_delta(route: List[int], D: List[List[float]], i: int, j: int) -> float:
    """Kostenänderung (Delta) für Swap der Positionen i und j (Depot/Hub an den Enden bleibt fix)."""
    if i == j:
        return 0.0
    if i > j:
        i, j = j, i

    a = route[i - 1]
    b = route[i]
    if j == i + 1:
        e = route[j]
        f = route[j + 1]
        old = D[a][b] + D[b][e] + D[e][f]
        new = D[a][e] + D[e][b] + D[b][f]
        return new - old
    else:
        c = route[i + 1]
        d = route[j - 1]
        e = route[j]
        f = route[j + 1]
        old = D[a][b] + D[b][c] + D[d][e] + D[e][f]
        new = D[a][e] + D[e][c] + D[d][b] + D[b][f]
        return new - old


def tabu_swap_route(
    route: List[int],
    D: List[List[float]],
    max_iter: int = 200,
    init_tenure: float = 6.0,
    min_tenure: float = 3.0,
    max_tenure: float = 35.0,
    reactive_factor: float = 1.3,
) -> List[int]:
    """
    Reactive Tabu Search auf Basis von SWAP-Moves (kein Swap).

    - Nachbarschaft: Tauschen zweier Kundenpositionen (i, j) in einer Route.
    - Tabu-Liste speichert getauschte Knotenpaare (u, v).
    - Aspiration: Tabu wird ignoriert, wenn Kandidat besser als global best ist.
    - Reactive: Tabu-Tenure wird erhöht bei häufigem Wiederbesuch, reduziert bei Stagnation.
    """
    if len(route) <= 4:
        return route[:]

    current = route[:]
    current_cost = route_distance(current, D)
    best = current[:]
    best_cost = current_cost

    n = len(current)
    tabu: Dict[Tuple[int, int], int] = {}
    tenure = init_tenure
    visited_freq: Dict[Tuple[int, ...], int] = {tuple(current): 1}
    last_improve_iter = 0

    for it in range(max_iter):
        best_candidate = None
        best_candidate_cost = float("inf")
        best_move_key = None

        for i in range(1, n - 2):
            for j in range(i + 1, n - 1):
                u = current[i]
                v = current[j]
                move_key = (u, v) if u < v else (v, u)

                cand_cost = current_cost + _swap_delta(current, D, i, j)

                is_tabu = tabu.get(move_key, -1) > it
                if is_tabu and cand_cost >= best_cost - 1e-9:
                    continue

                if cand_cost < best_candidate_cost:
                    cand = current[:]
                    cand[i], cand[j] = cand[j], cand[i]
                    best_candidate = cand
                    best_candidate_cost = cand_cost
                    best_move_key = move_key

        if best_candidate is None:
            break

        current = best_candidate
        current_cost = best_candidate_cost

        if current_cost + 1e-9 < best_cost:
            best = current[:]
            best_cost = current_cost
            last_improve_iter = it

        if best_move_key is not None:
            tabu[best_move_key] = it + int(round(tenure))

        key = tuple(current)
        visited_freq[key] = visited_freq.get(key, 0) + 1
        if visited_freq[key] > 3:
            tenure = min(max_tenure, tenure * reactive_factor)

        if it - last_improve_iter > 25:
            tenure = max(min_tenure, tenure / reactive_factor)
            last_improve_iter = it

    return best


def improve_routes_tabu(routes: List[List[int]], D: List[List[float]]) -> List[List[int]]:
    """Wendet Reactive Tabu Search (ohne Segment-Umkehr) auf jede Route separat an."""
    return [tabu_swap_route(r, D) for r in routes]


def savings_vrp(demands: List[int], D: List[List[float]], capacity: int) -> List[List[int]]:
    """
    Clarke-&-Wright-Savings-Heuristik für das capacitated VRP.
    demands[0] = 0 (Depot/Hub), demands[i] = Nachfrage von Knoten i.
    Ergebnis: Liste von Routen [0, ..., 0].
    """
    n = len(demands) - 1
    if n <= 0:
        return []

    routes: Dict[int, List[int]] = {i: [0, i, 0] for i in range(1, n + 1)}
    loads: Dict[int, int] = {i: demands[i] for i in range(1, n + 1)}
    cust_to_route: Dict[int, int] = {i: i for i in range(1, n + 1)}

    savings_list: List[Tuple[float, int, int]] = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            s = D[0][i] + D[0][j] - D[i][j]
            savings_list.append((s, i, j))
    savings_list.sort(reverse=True, key=lambda x: x[0])

    for s, i, j in savings_list:
        ri = cust_to_route[i]
        rj = cust_to_route[j]
        if ri == rj:
            continue

        route_i = routes[ri]
        route_j = routes[rj]
        new_load = loads[ri] + loads[rj]
        if new_load > capacity:
            continue

        merged = None
        if route_i[-2] == i and route_j[1] == j:
            merged = route_i[:-1] + route_j[1:]
        elif route_j[-2] == j and route_i[1] == i:
            merged = route_j[:-1] + route_i[1:]

        if merged is None:
            continue

        new_key = min(ri, rj)
        for key in (ri, rj):
            if key != new_key:
                routes.pop(key, None)
                loads.pop(key, None)

        routes[new_key] = merged
        loads[new_key] = new_load

        for node in merged:
            if node != 0:
                cust_to_route[node] = new_key

    return list(routes.values())



def evaluate_van_routes(routes: List[List[int]], D: List[List[float]]) -> Dict[str, float]:
    km = sum(route_distance(r, D) for r in routes)
    hours = km / SPEED_VAN_KMPH

    fuel_l = km * (FUEL_L_PER_100KM / 100.0)
    fuel_cost = fuel_l * FUEL_EUR_PER_L

    driver_cost = hours * DRIVER_COST_VAN_EUR_PER_H
    total_cost = fuel_cost + driver_cost
    co2_kg = (CO2_G_PER_KM_VAN * km) / 1000.0

    return {
        "km": km,
        "hours": hours,
        "fuel_l": fuel_l,
        "fuel_cost_eur": fuel_cost,
        "driver_cost_eur": driver_cost,
        "cost_eur": total_cost,
        "co2_kg": co2_kg,
        "num_routes": len(routes),
    }


def evaluate_bike_routes(
    routes_per_hub: Dict[int, List[List[int]]],
    D_per_hub: Dict[int, List[List[float]]],
) -> Dict[str, float]:
    km = 0.0
    hours = 0.0
    num_routes = 0

    for h_idx, routes in routes_per_hub.items():
        D = D_per_hub[h_idx]
        for r in routes:
            d = route_distance(r, D)
            km += d
            hours += d / SPEED_BIKE_KMPH
            num_routes += 1

    driver_cost = hours * DRIVER_COST_BIKE_EUR_PER_H
    total_cost = driver_cost
    co2_kg = (CO2_G_PER_KM_BIKE * km) / 1000.0

    return {
        "km": km,
        "hours": hours,
        "cost_eur": total_cost,
        "co2_kg": co2_kg,
        "num_routes": num_routes,
    }



def load_hubs(xls: pd.ExcelFile) -> pd.DataFrame:
    hubs = pd.read_excel(xls, sheet_name="Hubs", engine="openpyxl")
    hubs.columns = [c.strip().lower() for c in hubs.columns]
    return hubs


def find_scenario_sheets(xls: pd.ExcelFile) -> Dict[str, List[str]]:
    """
    Sucht Blätter S1_1..S1_5, S2_1..S2_5, S3_1..S3_5.
    Rückgabe: {"S1": [...], "S2": [...], "S3": [...]} (sortiert).
    """
    groups: Dict[str, List[Tuple[int, str]]] = {}
    pattern = re.compile(r"^(S[1-3])_(\d+)$", re.IGNORECASE)

    for name in xls.sheet_names:
        m = pattern.match(name)
        if not m:
            continue
        g = m.group(1).upper()
        idx = int(m.group(2))
        groups.setdefault(g, []).append((idx, name))

    result: Dict[str, List[str]] = {}
    for g, lst in groups.items():
        lst_sorted = sorted(lst, key=lambda x: x[0])
        result[g] = [name for _, name in lst_sorted]
    return result


def assign_customers_to_hubs(
    customers: pd.DataFrame,
    hubs: pd.DataFrame
) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    """
    Ordnet jeden Kunden seinem nächstgelegenen Hub zu.
    Rückgabe:
    - hub_to_customers: hub_idx -> Liste Kunden-Indizes (DataFrame-Index)
    - c_to_hub: kunden_index -> hub_idx
    """
    hub_coords = [(float(r.lat), float(r.lon)) for _, r in hubs.iterrows()]
    mapping: Dict[int, List[int]] = {i: [] for i in range(len(hub_coords))}
    c_to_hub: Dict[int, int] = {}

    for idx, row in customers.iterrows():
        c_coord = (float(row["lat"]), float(row["lon"]))
        best_h = None
        best_d = float("inf")
        for h_idx, h_coord in enumerate(hub_coords):
            d = road_distance_km(c_coord, h_coord)
            if d < best_d:
                best_d = d
                best_h = h_idx
        mapping[best_h].append(idx)
        c_to_hub[idx] = best_h

    return mapping, c_to_hub


def select_bike_hubs_and_customers(
    df: pd.DataFrame,
    hubs: pd.DataFrame,
    hub_to_customers: Dict[int, List[int]],
) -> Tuple[Dict[int, List[int]], List[int], List[int], Dict[int, str]]:
    """
    Wählt bis zu MAX_BIKE_HUBS Hubs, von denen aus Lastenräder liefern.
    Pro Bike-Hub max. MAX_BIKE_TOURS_PER_HUB * CAPACITY_BIKE Pakete.
    Rückgabe:
    - bike_customers_by_hub: hub_idx -> Kunden (per Bike)
    - direct_customers: Kunden (direkt per Van)
    - open_bike_hubs: Liste bike-Hubs
    - service_mode: kunden_index -> "bike" oder "van"
    """
    hub_demand: Dict[int, int] = {}
    for h_idx, cust_list in hub_to_customers.items():
        d = int(df.loc[cust_list, "num_packages"].sum())
        hub_demand[h_idx] = d

    hubs_sorted = sorted(hub_demand.items(), key=lambda x: x[1], reverse=True)

    open_bike_hubs: List[int] = []
    bike_customers_by_hub: Dict[int, List[int]] = {}
    service_mode: Dict[int, str] = {}

    max_pk_per_hub = MAX_BIKE_TOURS_PER_HUB * CAPACITY_BIKE

    for h_idx, d in hubs_sorted:
        if len(open_bike_hubs) >= MAX_BIKE_HUBS:
            break
        if d <= 0:
            continue
        open_bike_hubs.append(h_idx)

    direct_customers: List[int] = []

    for h_idx, cust_list in hub_to_customers.items():
        if h_idx in open_bike_hubs:
            h_row = hubs.iloc[h_idx]
            h_coord = (float(h_row["lat"]), float(h_row["lon"]))
            cust_sorted = sorted(
                cust_list,
                key=lambda ci: road_distance_km(
                    h_coord,
                    (float(df.loc[ci, "lat"]), float(df.loc[ci, "lon"]))
                )
            )

            bike_customers: List[int] = []
            bike_pk = 0
            for ci in cust_sorted:
                dem = int(df.loc[ci, "num_packages"])
                if bike_pk + dem <= max_pk_per_hub:
                    bike_customers.append(ci)
                    bike_pk += dem
                    service_mode[ci] = "bike"
                else:
                    direct_customers.append(ci)
                    service_mode[ci] = "van"

            bike_customers_by_hub[h_idx] = bike_customers
        else:
            for ci in cust_list:
                direct_customers.append(ci)
                service_mode[ci] = "van"

    return bike_customers_by_hub, direct_customers, open_bike_hubs, service_mode



def add_legend(m: folium.Map) -> None:
    """Einfache Legende für Depot, Hubs, Kunden, Routen."""
    html = """
    <div style="position: fixed; 
                bottom: 30px; left: 30px; width: 180px; 
                z-index:9999; font-size:14px;
                background-color:white; padding:10px; border:2px solid grey;">
      <b>Legende</b><br>
      <span style="color:red;">&#9632;</span> Depot<br>
      <span style="color:blue;">&#9632;</span> Hub<br>
      <span style="color:green;">&#9632;</span> Kunde<br>
      <span style="color:#0000FF;">&#9473;&#9473;</span> Lieferfahrzeug-Route<br>
      <span style="color:orange;">&#9473;&#9473;</span> Lastenrad-Route
    </div>
    """
    folium.Map.get_root(m).html.add_child(folium.Element(html))


def build_map_for_day(
    scenario_name: str,
    df: pd.DataFrame,
    hubs_df: pd.DataFrame,
    bike_customers_by_hub: Dict[int, List[int]],
    direct_customers: List[int],
    open_bike_hubs: List[int],
    service_mode: Dict[int, str],
    van_routes: List[List[int]],
    van_coords: List[Tuple[float, float]],
    van_node_type: Dict[int, str],
    van_node_hub: Dict[int, int],
    van_node_customer: Dict[int, int],
    bike_routes_per_hub: Dict[int, List[List[int]]],
    bike_coords_per_hub: Dict[int, List[Tuple[float, float]]],
    map_path: str,
) -> None:
    """Erzeugt eine Folium-Karte für ein Szenario."""
    m = folium.Map(
        location=[DEPOT_LAT, DEPOT_LON],
        zoom_start=12,
        control_scale=True,
        tiles="cartodbpositron"
    )

    folium.Marker(
        [DEPOT_LAT, DEPOT_LON],
        popup="Depot",
        tooltip="Depot",
        icon=folium.Icon(color="red", icon="home")
    ).add_to(m)

    for h_idx, h_row in hubs_df.iterrows():
        coord = [float(h_row["lat"]), float(h_row["lon"])]
        text = f"Hub {h_row['id_node'] if 'id_node' in h_row else h_idx}"
        if h_idx in open_bike_hubs:
            text += " (Bike-Hub)"
        folium.CircleMarker(
            location=coord,
            radius=4,
            color="blue",
            fill=True,
            fill_opacity=1.0,
            popup=text,
            tooltip=text,
        ).add_to(m)

    for idx, row in df.iterrows():
        coord = [float(row["lat"]), float(row["lon"])]
        pk = int(row["num_packages"])
        mode = service_mode.get(idx, "van")
        popup = f"Kunde {row.get('id_house', idx)}<br>Pakete: {pk}<br>Service: {mode}"
        folium.CircleMarker(
            location=coord,
            radius=2,
            color="green",
            fill=True,
            fill_opacity=1.0,
            popup=popup,
            tooltip=str(row.get("id_house", idx)),
        ).add_to(m)

    for k, r in enumerate(van_routes, start=1):
        coords = [van_coords[i] for i in r]
        dist = route_distance(r, [[road_distance_km(a, b) for b in van_coords] for a in van_coords])
        popup = f"Fahrzeug {k} – Knoten: {len(r) - 2} – Distanz: {dist:.1f} km"
        folium.PolyLine(
            locations=coords,
            color="#0000FF",
            weight=2,
            opacity=0.6,
            tooltip=popup,
        ).add_to(m)

    bike_id = 1
    for h_idx, routes in bike_routes_per_hub.items():
        coords_list = bike_coords_per_hub[h_idx]
        for r in routes:
            coords = [coords_list[i] for i in r]
            dist = route_distance(r, [[road_distance_km(a, b) for b in coords_list] for a in coords_list])
            popup = f"Lastenrad {bike_id} (Hub {h_idx}) – Knoten: {len(r) - 2} – Distanz: {dist:.1f} km"
            folium.PolyLine(
                locations=coords,
                color="orange",
                weight=2,
                opacity=0.8,
                tooltip=popup,
            ).add_to(m)
            bike_id += 1

    add_legend(m)
    m.save(map_path)



def run_day_case3_savings_tabu(
    scenario_name: str,
    customers_df: pd.DataFrame,
    hubs_df: pd.DataFrame,
    out_dir: str
) -> Dict[str, float]:
    """
    Führt für ein Szenario (Tag) Fall 3 mit Savings + Reactive Tabu Search aus.
    """
    t_start = time.perf_counter()

    df = customers_df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    if MAX_CUSTOMERS_PER_DAY > 0:
        df = df.head(MAX_CUSTOMERS_PER_DAY)

    if "num_packages" not in df.columns:
        if "num_package" in df.columns:
            df.rename(columns={"num_package": "num_packages"}, inplace=True)
        elif "population" in df.columns:
            df.rename(columns={"population": "num_packages"}, inplace=True)
        else:
            raise KeyError(
                f"In Blatt '{scenario_name}' keine Spalte 'num_packages' gefunden. "
                f"Aktuelle Spalten: {list(df.columns)}"
            )

    hub_to_customers, c_to_hub = assign_customers_to_hubs(df, hubs_df)

    bike_customers_by_hub, direct_customers, open_bike_hubs, service_mode = \
        select_bike_hubs_and_customers(df, hubs_df, hub_to_customers)

    hub_bike_demand: Dict[int, int] = {}
    for h_idx, cust_list in bike_customers_by_hub.items():
        d = int(df.loc[cust_list, "num_packages"].sum())
        hub_bike_demand[h_idx] = d


    van_coords: List[Tuple[float, float]] = [(DEPOT_LAT, DEPOT_LON)]  # 0 = Depot
    van_demands: List[int] = [0]

    van_node_type: Dict[int, str] = {}      # "hub" oder "cust"
    van_node_hub: Dict[int, int] = {}
    van_node_customer: Dict[int, int] = {}

    node_index = 1

    for h_idx in open_bike_hubs:
        d = hub_bike_demand.get(h_idx, 0)
        if d <= 0:
            continue
        h_row = hubs_df.iloc[h_idx]
        van_coords.append((float(h_row["lat"]), float(h_row["lon"])))
        van_demands.append(d)
        van_node_type[node_index] = "hub"
        van_node_hub[node_index] = h_idx
        node_index += 1

    for ci in direct_customers:
        row_c = df.loc[ci]
        van_coords.append((float(row_c["lat"]), float(row_c["lon"])))
        dem = int(row_c["num_packages"])
        van_demands.append(dem)
        van_node_type[node_index] = "cust"
        van_node_customer[node_index] = ci
        node_index += 1

    D_van = build_distance_matrix(van_coords)

    t0 = time.perf_counter()
    van_routes_init = savings_vrp(van_demands, D_van, CAPACITY_VAN)
    van_routes = improve_routes_tabu(van_routes_init, D_van)
    t_van = time.perf_counter() - t0

    van_eval = evaluate_van_routes(van_routes, D_van)


    bike_routes_per_hub: Dict[int, List[List[int]]] = {}
    bike_coords_per_hub: Dict[int, List[Tuple[float, float]]] = {}
    D_bike_per_hub: Dict[int, List[List[float]]] = {}

    t_bikes_total = 0.0

    for h_idx, cust_list in bike_customers_by_hub.items():
        if not cust_list:
            continue

        h_row = hubs_df.iloc[h_idx]
        coords = [(float(h_row["lat"]), float(h_row["lon"]))]  # 0 = Hub
        demands = [0]

        for ci in cust_list:
            row_c = df.loc[ci]
            coords.append((float(row_c["lat"]), float(row_c["lon"])))
            demands.append(int(row_c["num_packages"]))

        D_bike = build_distance_matrix(coords)

        t0 = time.perf_counter()
        routes_bike_init = savings_vrp(demands, D_bike, CAPACITY_BIKE)
        routes_bike = improve_routes_tabu(routes_bike_init, D_bike)
        t_bikes_total += time.perf_counter() - t0

        bike_routes_per_hub[h_idx] = routes_bike
        bike_coords_per_hub[h_idx] = coords
        D_bike_per_hub[h_idx] = D_bike

    bike_eval = evaluate_bike_routes(bike_routes_per_hub, D_bike_per_hub)

    num_open_bike_hubs = len([h for h in open_bike_hubs if hub_bike_demand.get(h, 0) > 0])
    hub_fix_cost = num_open_bike_hubs * HUB_FIX_COST_EUR_PER_DAY

    total_cost = van_eval["cost_eur"] + bike_eval["cost_eur"] + hub_fix_cost
    total_co2 = van_eval["co2_kg"] + bike_eval["co2_kg"]

    runtime_s = time.perf_counter() - t_start

    map_filename = f"{scenario_name}_Savings_Tabu.html"
    map_path = os.path.join(out_dir, map_filename)

    build_map_for_day(
        scenario_name,
        df,
        hubs_df,
        bike_customers_by_hub,
        direct_customers,
        open_bike_hubs,
        service_mode,
        van_routes,
        van_coords,
        van_node_type,
        van_node_hub,
        van_node_customer,
        bike_routes_per_hub,
        bike_coords_per_hub,
        map_path,
    )

    return {
        "scenario": scenario_name,
        "customers": len(df),
        "open_bike_hubs": num_open_bike_hubs,
        "num_vans": van_eval["num_routes"],
        "num_bikes": bike_eval["num_routes"],
        "hours_vans": van_eval["hours"],
        "hours_bikes": bike_eval["hours"],
        "van_km": van_eval["km"],
        "bike_km": bike_eval["km"],
        "total_km": van_eval["km"] + bike_eval["km"],
        "cost_eur_vans": van_eval["cost_eur"],
        "cost_eur_bikes": bike_eval["cost_eur"],
        "cost_eur_hubs": hub_fix_cost,
        "cost_eur_total": total_cost,
        "co2_kg_vans": van_eval["co2_kg"],
        "co2_kg_bikes": bike_eval["co2_kg"],
        "co2_kg_total": total_co2,
        "runtime_s": runtime_s,
        "objective_cost": total_cost,
        "objective_co2": total_co2,
        "map_html": os.path.join(os.path.basename(out_dir), map_filename),
    }



def main() -> None:
    global XLSX_PATH, OUTPUT_DIR, MAX_CUSTOMERS_PER_DAY
    global FUEL_EUR_PER_L, MAX_BIKE_HUBS, MAX_BIKE_TOURS_PER_HUB

    parser = argparse.ArgumentParser(
        description="Fall 3 – Savings + Reactive Tabu Search (ohne Hub-Cluster)."
    )
    parser.add_argument("--xlsx", type=str, default=XLSX_PATH,
                        help="Pfad zu Daten_Knoten.xlsx")
    parser.add_argument("--out", type=str, default=OUTPUT_DIR,
                        help="Ausgabeverzeichnis")
    parser.add_argument("--max_customers", type=int, default=MAX_CUSTOMERS_PER_DAY,
                        help="max. Anzahl Kunden pro Tag (-1 = alle)")
    parser.add_argument("--fuel", type=float, default=FUEL_EUR_PER_L,
                        help="Kraftstoffpreis €/l")
    parser.add_argument("--max_bike_hubs", type=int, default=MAX_BIKE_HUBS,
                        help="max. Anzahl Lastenrad-Hubs")
    parser.add_argument("--max_bike_tours", type=int, default=MAX_BIKE_TOURS_PER_HUB,
                        help="max. Lastenradtouren pro Hub")

    args = parser.parse_args()

    XLSX_PATH = args.xlsx
    OUTPUT_DIR = args.out
    MAX_CUSTOMERS_PER_DAY = args.max_customers
    FUEL_EUR_PER_L = args.fuel
    MAX_BIKE_HUBS = args.max_bike_hubs
    MAX_BIKE_TOURS_PER_HUB = args.max_bike_tours

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Excel-Datei: {XLSX_PATH}")
    print(f"Ausgabeverzeichnis: {OUTPUT_DIR}")

    xls = pd.ExcelFile(XLSX_PATH, engine="openpyxl")
    hubs_df = load_hubs(xls)
    scenario_groups = find_scenario_sheets(xls)

    all_results: List[Dict[str, float]] = []

    for group_name, sheets in scenario_groups.items():
        group_dir = os.path.join(OUTPUT_DIR, group_name)
        os.makedirs(group_dir, exist_ok=True)

        print(f"\n===== Szenario-Gruppe {group_name} (Fall 3 – Savings + Tabu) =====")

        group_rows: List[Dict[str, float]] = []

        for sheet_name in sheets:
            print(f"\n--- Szenario {sheet_name} ---")
            customers_df = pd.read_excel(xls, sheet_name=sheet_name, engine="openpyxl")

            res = run_day_case3_savings_tabu(sheet_name, customers_df, hubs_df, group_dir)
            group_rows.append(res)

            print(f"Ergebnis Szenario {sheet_name}:")
            for k, v in res.items():
                if k == "map_html":
                    print(f"  {k}: {v}")
                else:
                    print(f"  {k}: {v}")

        if not group_rows:
            print("Keine gültigen Tagesinstanzen für diese Gruppe gefunden.")
            continue

        df_group = pd.DataFrame(group_rows)
        csv_path = os.path.join(group_dir, f"{group_name}_Savings_Tabu_results.csv")
        df_group.to_csv(csv_path, index=False)

        print("\nZusammenfassung Gruppe", group_name)
        print(df_group.to_string(index=False))
        print("CSV:", csv_path)
        print("Karten im Ordner:", group_dir)

        all_results.extend(group_rows)

    if not all_results:
        print("Keine Szenarien gefunden oder verarbeitet.")


if __name__ == "__main__":
    main()
