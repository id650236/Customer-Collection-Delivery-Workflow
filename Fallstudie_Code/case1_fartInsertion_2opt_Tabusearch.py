import math
import time
import os
import re
import argparse
import random
from typing import List, Dict, Tuple, Optional

import pandas as pd
import folium


XLSX_PATH = "Daten_Knoten.xlsx"

DEPOT_LAT = 52.2640589
DEPOT_LON = 10.5401095

DETOUR_FACTOR = 1.28

SPEED_VAN_KMPH = 30.0
CAPACITY_VAN = 250
FUEL_L_PER_100KM = 11.9
CO2_G_PER_KM = 247.0
DRIVER_COST_EUR_PER_H = 30.0
FUEL_EUR_PER_L = 1.8

MAX_CUSTOMERS = -1

OUT_DIR = "case1_farthest_insertion_2opt_TS_test"



def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    x = math.sin(d_lat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(d_lon / 2) ** 2
    return 2 * R * math.atan2(math.sqrt(x), math.sqrt(1 - x))


def road_distance_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return DETOUR_FACTOR * haversine_km(a[0], a[1], b[0], b[1])


def build_distance_matrix(coords: List[Tuple[float, float]]) -> List[List[float]]:
    n = len(coords)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = road_distance_km(coords[i], coords[j])
            D[i][j] = d
            D[j][i] = d
    return D



def route_distance(route: List[int], D: List[List[float]]) -> float:
    return sum(D[route[i]][route[i + 1]] for i in range(len(route) - 1))


def total_distance(routes: List[List[int]], D: List[List[float]]) -> float:
    return sum(route_distance(r, D) for r in routes)


def route_load(route: List[int], demands: List[int]) -> int:
    return sum(demands[i] for i in route if i != 0)


def metrics(routes: List[List[int]], D: List[List[float]]) -> Dict[str, float]:
    km = total_distance(routes, D)
    hours = km / SPEED_VAN_KMPH
    fuel_l = km * (FUEL_L_PER_100KM / 100.0)
    fuel_cost = fuel_l * FUEL_EUR_PER_L
    driver_cost = hours * DRIVER_COST_EUR_PER_H
    total_cost = fuel_cost + driver_cost
    co2_kg = (CO2_G_PER_KM / 1000.0) * km

    return {
        "num_routes": len(routes),
        "distance_km": km,
        "time_h": hours,
        "fuel_l": fuel_l,
        "fuel_cost_eur": fuel_cost,
        "driver_cost_eur": driver_cost,
        "total_cost_eur": total_cost,
        "co2_kg": co2_kg,
    }



def farthest_insertion(demands: List[int],
                       D: List[List[float]],
                       capacity: int) -> List[List[int]]:
    unserved = set(range(1, len(demands)))
    routes: List[List[int]] = []
    loads: List[int] = []

    while unserved:
        # starte neue Route mit entferntestem Kunden
        f = max(unserved, key=lambda i: D[0][i])
        unserved.remove(f)
        routes.append([0, f, 0])
        loads.append(demands[f])

        improved = True
        while improved and unserved:
            improved = False
            best = None
            best_inc = None

            candidates = list(unserved)
            if len(candidates) > 200:
                candidates = candidates[:200]

            for i in candidates:
                for r_idx, r in enumerate(routes):
                    if loads[r_idx] + demands[i] > capacity:
                        continue

                    best_pos = None
                    best_val = None
                    for pos in range(1, len(r)):
                        a = r[pos - 1]
                        b = r[pos]
                        inc = D[a][i] + D[i][b] - D[a][b]
                        if best_val is None or inc < best_val:
                            best_val = inc
                            best_pos = pos

                    if best_val is not None and (best_inc is None or best_val < best_inc):
                        best_inc = best_val
                        best = (i, r_idx, best_pos)

            if best is not None:
                i, r_idx, pos = best
                routes[r_idx].insert(pos, i)
                loads[r_idx] += demands[i]
                unserved.remove(i)
                improved = True

    return routes



MoveKey = Tuple[str, Tuple]  # ('relocate', (node, from_r, to_r)) oder ('2opt', (ridx, i, j))


def clone_routes(routes: List[List[int]]) -> List[List[int]]:
    return [r[:] for r in routes]


def random_2opt_move(routes: List[List[int]]) -> Optional[Tuple[List[List[int]], MoveKey]]:
    # Route wählen, die lang genug ist
    candidates = [idx for idx, r in enumerate(routes) if len(r) > 4]
    if not candidates:
        return None
    ridx = random.choice(candidates)
    r = routes[ridx]

    i = random.randint(1, len(r) - 3)
    j = random.randint(i + 1, len(r) - 2)

    new_routes = clone_routes(routes)
    nr = new_routes[ridx]
    nr[i:j] = reversed(nr[i:j])

    key: MoveKey = ("2opt", (ridx, i, j))
    return new_routes, key


def random_relocate_move(routes: List[List[int]],
                         demands: List[int],
                         capacity: int) -> Optional[Tuple[List[List[int]], MoveKey]]:
    src_candidates = [idx for idx, r in enumerate(routes) if len(r) > 2]
    if not src_candidates:
        return None

    new_routes = clone_routes(routes)
    src_idx = random.choice(src_candidates)
    src_route = new_routes[src_idx]

    pos = random.randint(1, len(src_route) - 2)
    node = src_route[pos]
    del src_route[pos]

    if len(src_route) <= 2:
        del new_routes[src_idx]

    if not new_routes:
        return None

    tgt_idx = random.randint(0, len(new_routes) - 1)
    tgt_route = new_routes[tgt_idx]

    if route_load(tgt_route, demands) + demands[node] > capacity:
        return None

    insert_pos = random.randint(1, len(tgt_route) - 1)
    tgt_route.insert(insert_pos, node)

    key: MoveKey = ("relocate", (node, src_idx, tgt_idx))
    return new_routes, key


def tabu_search_vrp(initial_routes: List[List[int]],
                    D: List[List[float]],
                    demands: List[int],
                    capacity: int,
                    max_iter: int = 50000,
                    tabu_tenure: int = 60,
                    candidate_moves: int = 500) -> List[List[int]]:
    """
    Einfache Tabu Search:
    - Nachbarschaft: 2-Opt innerhalb einer Route und Relocate zwischen Routen.
    - Tabu-Liste speichert zuletzt ausgeführte Moves (MoveKey) mit Ablaufiteration.
    - Aspiration: tabu Move darf angenommen werden, wenn er die beste bekannte Lösung verbessert.
    """
    current = clone_routes(initial_routes)
    current_cost = total_distance(current, D)

    best = clone_routes(current)
    best_cost = current_cost

    tabu: Dict[MoveKey, int] = {}

    for it in range(max_iter):
        # abgelaufene Tabus entfernen
        tabu = {k: v for k, v in tabu.items() if v > it}

        best_candidate_routes = None
        best_candidate_cost = float("inf")
        best_candidate_key: Optional[MoveKey] = None

        # Mehrere Nachbarschaftslösungen generieren
        for _ in range(candidate_moves):
            if random.random() < 0.5:
                move = random_2opt_move(current)
            else:
                move = random_relocate_move(current, demands, capacity)

            if move is None:
                continue

            neighbor_routes, key = move
            cost = total_distance(neighbor_routes, D)

            is_tabu = key in tabu
            # Aspiration: wenn besser als global best, Tabu ignorieren
            if is_tabu and cost >= best_cost - 1e-9:
                continue

            if cost < best_candidate_cost:
                best_candidate_cost = cost
                best_candidate_routes = neighbor_routes
                best_candidate_key = key

        # keine zulässigen Kandidaten gefunden
        if best_candidate_routes is None:
            continue

        # Wechsel auf beste Nachbarlösung
        current = best_candidate_routes
        current_cost = best_candidate_cost

        # Move tabu setzen
        tabu[best_candidate_key] = it + tabu_tenure

        # global beste Lösung aktualisieren
        if current_cost + 1e-9 < best_cost:
            best = clone_routes(current)
            best_cost = current_cost

    return best



def add_legend(m: folium.Map) -> None:
    legend_html = """
    <div style="
        position: fixed;
        bottom: 30px;
        left: 30px;
        z-index: 9999;
        background-color: white;
        padding: 10px;
        border: 2px solid grey;
        border-radius: 6px;
        box-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        ">
        <b>Legende</b><br>
        <span style="color: red;">&#9632;</span> Depot<br>
        <span style="color: green;">&#9679;</span> Kunde<br>
        <span style="color: #00008B;">&#9644;</span> Lieferfahrzeug-Route
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))


def build_map(coords: List[Tuple[float, float]],
              df_customers: pd.DataFrame,
              routes: List[List[int]],
              demands: List[int],
              D: List[List[float]],
              out_path: str) -> None:
    m = folium.Map(
        location=[DEPOT_LAT, DEPOT_LON],
        zoom_start=12,
        tiles="cartodbpositron",
        control_scale=True,
    )

    # Depot
    folium.Marker(
        [DEPOT_LAT, DEPOT_LON],
        tooltip="Depot",
        icon=folium.Icon(color="red", icon="home"),
    ).add_to(m)

    # Kunden
    for idx in range(1, len(coords)):
        lat, lon = coords[idx]
        popup_txt = f"Kunde {idx}"
        if "id_house" in df_customers.columns:
            popup_txt = f"Kunde {int(df_customers.iloc[idx - 1]['id_house'])}"
        popup_txt += f"<br>Pakete: {demands[idx]}"
        folium.CircleMarker(
            location=[lat, lon],
            radius=1.5,
            tooltip=popup_txt,
            fill=True,
            color="green",
            fill_opacity=1.0,
        ).add_to(m)

    # Routen
    for k, r in enumerate(routes, start=1):
        r_coords = [coords[i] for i in r]
        r_demand = sum(demands[i] for i in r if i != 0)
        r_km = route_distance(r, D)

        tooltip = f"Fahrzeug {k} – Kunden: {len(r) - 2} – Pakete: {r_demand} – Distanz: {r_km:.1f} km"

        folium.PolyLine(
            r_coords,
            weight=2.5,
            color="#00008B",
            tooltip=tooltip,
        ).add_to(m)

    add_legend(m)
    m.save(out_path)



def group_days(xls: pd.ExcelFile) -> Dict[str, List[str]]:
    groups: Dict[str, List[Tuple[int, str]]] = {}
    for s in xls.sheet_names:
        m = re.match(r"^(S[123])[_-]?(\d+)$", s.strip())
        if not m:
            continue
        g = m.group(1)
        d = int(m.group(2))
        groups.setdefault(g, []).append((d, s))

    result: Dict[str, List[str]] = {}
    for g, items in groups.items():
        sorted_names = [name for _, name in sorted(items)]
        if len(sorted_names) >= 5:
            result[g] = sorted_names[:5]
    return result


def run_sheet(df: pd.DataFrame, name: str, out_dir: str) -> Dict[str, float]:
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    if MAX_CUSTOMERS and MAX_CUSTOMERS > 0:
        df = df.head(MAX_CUSTOMERS)

    if "num_package" in df.columns:
        demand_list = df["num_package"].astype(int).tolist()
    else:
        demand_list = [1] * len(df)

    coords = [(DEPOT_LAT, DEPOT_LON)] + [
        (float(r["lat"]), float(r["lon"])) for _, r in df.iterrows()
    ]
    demands = [0] + demand_list

    D = build_distance_matrix(coords)

    # 1) Eröffnungsheuristik: Farthest Insertion
    t0 = time.perf_counter()
    routes_init = farthest_insertion(demands, D, CAPACITY_VAN)
    t1 = time.perf_counter()

    m_init = metrics(routes_init, D)

    # 2) Meta-Heuristik: Tabu Search
    t2 = time.perf_counter()
    routes_ts = tabu_search_vrp(routes_init, D, demands, CAPACITY_VAN)
    t3 = time.perf_counter()

    m_final = metrics(routes_ts, D)
    m_final["runtime_construct_s"] = t1 - t0
    m_final["runtime_tabu_s"] = t3 - t2
    m_final["runtime_total_s"] = (t1 - t0) + (t3 - t2)
    m_final["customers"] = len(coords) - 1
    m_final["scenario"] = name

    m_final["objective_cost"] = m_final["total_cost_eur"]
    m_final["objective_co2"] = m_final["co2_kg"]

    m_final["distance_km_init"] = m_init["distance_km"]
    m_final["total_cost_eur_init"] = m_init["total_cost_eur"]
    m_final["co2_kg_init"] = m_init["co2_kg"]

    map_path = os.path.join(out_dir, f"{name}_FI_Tabu.html")
    build_map(coords, df, routes_ts, demands, D, map_path)
    m_final["map_html"] = map_path

    return m_final



def main():
    global XLSX_PATH, OUT_DIR, MAX_CUSTOMERS, FUEL_EUR_PER_L

    parser = argparse.ArgumentParser()
    parser.add_argument("--xlsx", default=XLSX_PATH)
    parser.add_argument("--out", default=OUT_DIR)
    parser.add_argument("--max_customers", type=int, default=MAX_CUSTOMERS)
    parser.add_argument("--fuel", type=float, default=FUEL_EUR_PER_L)

    args = parser.parse_args()

    XLSX_PATH = args.xlsx
    OUT_DIR = args.out
    MAX_CUSTOMERS = args.max_customers
    FUEL_EUR_PER_L = args.fuel

    os.makedirs(OUT_DIR, exist_ok=True)

    xls = pd.ExcelFile(XLSX_PATH)
    groups = group_days(xls)

    if not groups:
        print("Keine vollständigen 5-Tage-Gruppen gefunden.")
        return

    for g, names in groups.items():
        rows = []
        gdir = os.path.join(OUT_DIR, g)
        os.makedirs(gdir, exist_ok=True)

        print(f"===== Gruppe {g} (Fall 1 – Farthest Insertion + Tabu Search) =====")
        for s in names:
            df_sheet = pd.read_excel(xls, s)
            if {"lat", "lon"}.issubset({c.strip().lower() for c in df_sheet.columns}):
                res = run_sheet(df_sheet, s, gdir)
                rows.append(res)

        df_out = pd.DataFrame(rows)
        csv_path = os.path.join(gdir, f"{g}_FI_Tabu_results.csv")
        df_out.to_csv(csv_path, index=False)

        print(df_out.to_string(index=False))
        print("CSV:", csv_path)
        print("Karten im Ordner:", gdir)


if __name__ == "__main__":
    main()
