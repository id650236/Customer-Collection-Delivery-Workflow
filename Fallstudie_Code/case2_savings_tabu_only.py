import math
import time
import os
import argparse
import random

from typing import List, Tuple, Dict

import pandas as pd
import folium
from folium.plugins import BeautifyIcon


XLSX_PATH = "Daten_Knoten.xlsx"

DEPOT_LAT = 52.2640589
DEPOT_LON = 10.5410095

DETOUR_FACTOR = 1.28

CAPACITY_VAN = 250
SPEED_VAN_KMPH = 30.0
DRIVER_COST_VAN_EUR_PER_H = 30.0
FUEL_L_PER_100KM = 11.9
CO2_G_PER_KM_VAN = 247.0

CAPACITY_BIKE = 10
SPEED_BIKE_KMPH = 15.0
DRIVER_COST_BIKE_EUR_PER_H = 25.0
CO2_G_PER_KM_BIKE = 0.0

HUB_FIX_COST_EUR_PER_DAY = 100.0
TS_ITERATIONS = 800
TS_NEIGHBORHOOD = 80

TS_TENURE_INIT = 10
TS_TENURE_MIN = 5
TS_TENURE_MAX = 30
TS_REACTION_FACTOR = 0.3
TS_SEED = 42

TS_OBJECTIVE = "cost"
TS_CO2_WEIGHT = 100.0

USE_TABU = True

TS_MAX_NODES = 400
FUEL_EUR_PER_L = 1.8
MAX_CUSTOMERS_PER_DAY = -1
OUTPUT_DIR = "case2_savings_tabuOnly"



def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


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



def clarke_wright_savings_vrp(demands: List[int],
                              D: List[List[float]],
                              capacity: int) -> List[List[int]]:
    
    n = len(demands)
    routes = {i: [0, i, 0] for i in range(1, n) if demands[i] > 0}
    route_load = {i: demands[i] for i in range(1, n) if demands[i] > 0}

    savings_list = []
    for i in range(1, n):
        for j in range(i + 1, n):
            if demands[i] == 0 or demands[j] == 0:
                continue
            sij = D[0][i] + D[0][j] - D[i][j]
            savings_list.append((sij, i, j))
    savings_list.sort(reverse=True)

    def find_route(node: int) -> int:
        for r_id, r in routes.items():
            if node in r[1:-1]:
                return r_id
        return -1

    for s, i, j in savings_list:
        ri = find_route(i)
        rj = find_route(j)
        if ri == rj or ri == -1 or rj == -1:
            continue

        route_i = routes[ri]
        route_j = routes[rj]
        load_i = route_load[ri]
        load_j = route_load[rj]

        if load_i + load_j > capacity:
            continue

        if route_i[-2] == i and route_j[1] == j:
            new_route = route_i[:-1] + route_j[1:]
        elif route_j[-2] == j and route_i[1] == i:
            new_route = route_j[:-1] + route_i[1:]
        else:
            continue

        new_km = route_distance(new_route, D)
        old_km = route_distance(route_i, D) + route_distance(route_j, D)
        if new_km > old_km + 1e-9:
            continue

        new_id = min(ri, rj)
        del_id = max(ri, rj)
        routes[new_id] = new_route
        route_load[new_id] = load_i + load_j
        del routes[del_id]
        del route_load[del_id]

    return list(routes.values())



def two_opt_route(route: List[int], D: List[List[float]]) -> List[int]:
    best = route
    improved = True
    while improved:
        improved = False
        best_dist = route_distance(best, D)
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                new_route = best[:i] + best[i:j][::-1] + best[j:]
                new_dist = route_distance(new_route, D)
                if new_dist + 1e-9 < best_dist:
                    best = new_route
                    improved = True
                    break
            if improved:
                break
    return best


def improve_routes_two_opt(routes: List[List[int]],
                           D: List[List[float]]) -> List[List[int]]:
    
    return [two_opt_route(r, D) for r in routes]

def routes_to_perm(routes: List[List[int]]) -> List[int]:
    
    perm: List[int] = []
    for r in routes:
        for node in r:
            if node != 0:
                perm.append(node)
    return perm


def perm_to_routes(perm: List[int],
                   demands: List[int],
                   capacity: int) -> List[List[int]]:
    
    routes: List[List[int]] = []
    current_route = [0]
    current_load = 0

    for node in perm:
        demand = demands[node]
        if current_load + demand <= capacity:
            current_route.append(node)
            current_load += demand
        else:
            current_route.append(0)
            routes.append(current_route)
            current_route = [0, node]
            current_load = demand

    current_route.append(0)
    routes.append(current_route)
    return routes


def total_cost_from_perm(perm: List[int],
                         demands: List[int],
                         capacity: int,
                         D: List[List[float]],
                         speed_kmph: float,
                         driver_cost_per_h: float,
                         fuel_l_per_100km: float = 0.0) -> float:
    
    routes = perm_to_routes(perm, demands, capacity)
    km = sum(route_distance(r, D) for r in routes)
    hours = km / speed_kmph if speed_kmph > 0 else 0.0

    driver_cost = hours * driver_cost_per_h

    fuel_cost = 0.0
    if fuel_l_per_100km is not None and fuel_l_per_100km > 0.0:
        fuel_l = km * (fuel_l_per_100km / 100.0)
        fuel_cost = fuel_l * FUEL_EUR_PER_L

    return driver_cost + fuel_cost




def total_co2_from_perm(perm: List[int],
                        demands: List[int],
                        capacity: int,
                        D: List[List[float]],
                        co2_g_per_km: float) -> float:
    
    routes = perm_to_routes(perm, demands, capacity)
    km = sum(route_distance(r, D) for r in routes)
    return (km * co2_g_per_km) / 1000.0


def total_objective_from_perm(perm: List[int],
                              demands: List[int],
                              capacity: int,
                              D: List[List[float]],
                              speed_kmph: float,
                              driver_cost_per_h: float,
                              fuel_l_per_100km: float = 0.0,
                              *,
                              objective: str = "cost",
                              co2_g_per_km: float = 0.0,
                              co2_weight: float = 100.0) -> float:
    
    routes = perm_to_routes(perm, demands, capacity)
    km = sum(route_distance(r, D) for r in routes)
    hours = km / speed_kmph if speed_kmph > 0 else 0.0

    driver_cost = hours * driver_cost_per_h

    fuel_cost = 0.0
    if fuel_l_per_100km is not None and fuel_l_per_100km > 0.0:
        fuel_l = km * (fuel_l_per_100km / 100.0)
        fuel_cost = fuel_l * FUEL_EUR_PER_L

    cost_eur = driver_cost + fuel_cost
    co2_kg = (km * co2_g_per_km) / 1000.0

    if objective == "cost":
        return cost_eur
    if objective == "co2":
        return co2_kg
    if objective == "weighted":
        return cost_eur + (co2_weight * co2_kg)
    return cost_eur

def _apply_swap(perm: List[int], i: int, j: int) -> List[int]:
    p = perm.copy()
    p[i], p[j] = p[j], p[i]
    return p


def _apply_relocate(perm: List[int], i: int, j: int) -> List[int]:
    p = perm.copy()
    node = p.pop(i)
    p.insert(j, node)
    return p


def rts_improve_vrp(demands: List[int],
                   D: List[List[float]],
                   capacity: int,
                   init_routes: List[List[int]],
                   speed_kmph: float,
                   driver_cost_per_h: float,
                   fuel_l_per_100km: float = 0.0,
                   *,
                   objective: str = "cost",
                   co2_g_per_km: float = 0.0,
                   co2_weight: float = 100.0,
                   max_nodes: int = 400,
                   iterations: int = 800,
                   neighborhood: int = 80,
                   tenure_init: int = 10,
                   tenure_min: int = 5,
                   tenure_max: int = 30,
                   reaction_factor: float = 0.3,
                   seed: int = 42) -> List[List[int]]:
    
    rng = random.Random(seed)

    perm0 = routes_to_perm(init_routes)
    n = len(perm0)
    if n <= 1:
        return init_routes
    if max_nodes is not None and n > max_nodes:
        return init_routes

    def obj(perm: List[int]) -> float:
        return total_objective_from_perm(
            perm, demands, capacity, D,
            speed_kmph, driver_cost_per_h, fuel_l_per_100km,
            objective=objective,
            co2_g_per_km=co2_g_per_km,
            co2_weight=co2_weight
        )

    current = perm0[:]
    current_fit = obj(current)
    best = current[:]
    best_fit = current_fit

    tabu: Dict[Tuple, int] = {}
    tenure = max(tenure_min, min(tenure_init, tenure_max))

    seen_iter: Dict[Tuple[int, ...], int] = {}
    last_repeat_at = -10**9

    for it in range(iterations):
        key = tuple(current)
        if key in seen_iter:
            last_repeat_at = it
            tenure = int(round(tenure * (1.0 + reaction_factor))) + 1
            tenure = max(tenure_min, min(tenure, tenure_max))
        else:
            seen_iter[key] = it
            if (it - last_repeat_at) > 50:
                tenure = max(tenure_min, tenure - 1)

        best_cand = None
        best_cand_fit = float("inf")
        best_move = None

        for _ in range(neighborhood):
            if rng.random() < 0.5:
                i = rng.randrange(n)
                j = rng.randrange(n)
                if i == j:
                    continue
                a, b = (i, j) if i < j else (j, i)
                cand = _apply_swap(current, a, b)
                move = ("swap", a, b)
            else:
                i = rng.randrange(n)
                j = rng.randrange(n)
                if i == j:
                    continue
                node = current[i]
                cand = _apply_relocate(current, i, j)
                move = ("reloc", node, j)

            cand_fit = obj(cand)

            tabu_until = tabu.get(move, -1)
            is_tabu = it < tabu_until

            if is_tabu and cand_fit >= (best_fit - 1e-12):
                continue

            if cand_fit < best_cand_fit:
                best_cand = cand
                best_cand_fit = cand_fit
                best_move = move

        if best_cand is None:
            rng.shuffle(current)
            current_fit = obj(current)
            continue

        current = best_cand
        current_fit = best_cand_fit

        if best_move is not None:
            tabu[best_move] = it + tenure

        if current_fit < best_fit:
            best = current[:]
            best_fit = current_fit

    return perm_to_routes(best, demands, capacity)


def evaluate_van_routes(routes: List[List[int]],
                        D: List[List[float]]) -> Dict[str, float]:
    total_km = sum(route_distance(r, D) for r in routes)
    hours = total_km / SPEED_VAN_KMPH
    driver_cost = hours * DRIVER_COST_VAN_EUR_PER_H

    fuel_l = total_km * (FUEL_L_PER_100KM / 100.0)
    fuel_cost = fuel_l * FUEL_EUR_PER_L

    co2_kg = (total_km * CO2_G_PER_KM_VAN) / 1000.0

    return {
        "km": total_km,
        "hours": hours,
        "cost_eur": driver_cost + fuel_cost,
        "co2_kg": co2_kg,
    }


def evaluate_bike_routes(bike_routes_per_hub: Dict[int, List[List[int]]],
                         D_per_hub: Dict[int, List[List[float]]]) -> Dict[str, float]:
    total_km = 0.0
    total_hours = 0.0
    for h_idx, routes in bike_routes_per_hub.items():
        D = D_per_hub[h_idx]
        km = sum(route_distance(r, D) for r in routes)
        total_km += km
        total_hours += km / SPEED_BIKE_KMPH

    driver_cost = total_hours * DRIVER_COST_BIKE_EUR_PER_H
    co2_kg = (total_km * CO2_G_PER_KM_BIKE) / 1000.0

    return {
        "km": total_km,
        "hours": total_hours,
        "cost_eur": driver_cost,
        "co2_kg": co2_kg,
    }



def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    xls = pd.ExcelFile(XLSX_PATH)
    df_houses = pd.read_excel(xls, "Houses")
    df_hubs = pd.read_excel(xls, "Hubs")
    return df_houses, df_hubs


def assign_customers_to_hubs(df_houses: pd.DataFrame,
                             df_hubs: pd.DataFrame) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    hub_to_customers: Dict[int, List[int]] = {i: [] for i in range(len(df_hubs))}
    customer_to_hub: Dict[int, int] = {}

    for ci, crow in df_houses.iterrows():
        clat, clon = float(crow.lat), float(crow.lon)

        best_h = None
        best_d = float("inf")
        for hi, hrow in df_hubs.iterrows():
            d = road_distance_km((clat, clon), (float(hrow.lat), float(hrow.lon)))
            if d < best_d:
                best_d = d
                best_h = hi

        hub_to_customers[best_h].append(ci)
        customer_to_hub[ci] = best_h

    return hub_to_customers, customer_to_hub



def add_legend(m: folium.Map):
    legend_html = 
    m.get_root().html.add_child(folium.Element(legend_html))


def create_map(df: pd.DataFrame,
               df_hubs: pd.DataFrame,
               hub_to_customers: Dict[int, List[int]],
               van_routes: List[List[int]],
               van_coords: List[Tuple[float, float]],
               bike_routes_per_hub: Dict[int, List[List[int]]],
               bike_coords_per_hub: Dict[int, List[Tuple[float, float]]],
               scenario: str,
               day_name: str) -> folium.Map:
    m = folium.Map(location=[DEPOT_LAT, DEPOT_LON], zoom_start=12)

    folium.Marker(
        location=[DEPOT_LAT, DEPOT_LON],
        tooltip="Depot",
        icon=BeautifyIcon(
            icon="home",
            icon_shape="marker",
            border_color="red",
            text_color="white",
            background_color="red",
        ),
    ).add_to(m)

    for hi, hrow in df_hubs.iterrows():
        folium.CircleMarker(
            location=[float(hrow.lat), float(hrow.lon)],
            radius=4,
            color="blue",
            fill=True,
            fill_color="blue",
            tooltip=f"Hub {hrow.id_node}",
        ).add_to(m)

    for ci, crow in df.iterrows():
        folium.CircleMarker(
            location=[float(crow.lat), float(crow.lon)],
            radius=3,
            color="green",
            fill=True,
            fill_color="green",
            tooltip=f"Kunde {crow.id_house} – Pakete: {crow.num_packages}",
        ).add_to(m)

    for ridx, route in enumerate(van_routes, start=1):
        coords = [van_coords[i] for i in route]
        folium.PolyLine(
            locations=coords,
            color="black",
            weight=2.5,
            opacity=0.7,
            tooltip=f"Lieferfahrzeug {ridx}",
        ).add_to(m)

    for h_idx, routes in bike_routes_per_hub.items():
        coords_list = bike_coords_per_hub[h_idx]
        for bidx, route in enumerate(routes, start=1):
            coords = [coords_list[i] for i in route]
            folium.PolyLine(
                locations=coords,
                color="orange",
                weight=2,
                opacity=0.7,
                tooltip=f"Lastenrad (Hub {h_idx}) – Route {bidx}",
            ).add_to(m)

    add_legend(m)
    title = folium.Element(
        f"<h4 style='position: fixed; top: 10px; left: 50px; "
        f"z-index: 9999; background-color: white; padding: 5px;'>"
        f"Fall 2 – Savings + GA – {scenario} / {day_name}</h4>"
    )
    m.get_root().html.add_child(title)
    return m



def run_day_with_savings(sheet_name: str,
                         customers: int,
                         df_houses: pd.DataFrame,
                         df_hubs: pd.DataFrame,
                         out_dir: str) -> Dict[str, object]:
    df = df_houses.nlargest(customers, "population").copy()
    df = df.reset_index(drop=True)
    df["num_packages"] = 1

    hub_to_customers, customer_to_hub = assign_customers_to_hubs(df, df_hubs)

    van_coords: List[Tuple[float, float]] = [(DEPOT_LAT, DEPOT_LON)]
    van_demands: List[int] = [0]
    van_node_to_hub: Dict[int, int] = {}

    for h_idx, cust_list in hub_to_customers.items():
        if not cust_list:
            continue
        v_idx = len(van_coords)
        hub_row = df_hubs.iloc[h_idx]
        van_coords.append((float(hub_row.lat), float(hub_row.lon)))
        demand = int(df.loc[hub_to_customers[h_idx], "num_packages"].sum())
        van_demands.append(demand)
        van_node_to_hub[v_idx] = h_idx

    D_van = build_distance_matrix(van_coords)

    t0 = time.perf_counter()
    van_routes = clarke_wright_savings_vrp(van_demands, D_van, CAPACITY_VAN)
    if USE_TABU:
        van_routes = rts_improve_vrp(
            van_demands, D_van, CAPACITY_VAN, van_routes,
            SPEED_VAN_KMPH, DRIVER_COST_VAN_EUR_PER_H, FUEL_L_PER_100KM,
            objective=TS_OBJECTIVE,
            co2_g_per_km=CO2_G_PER_KM_VAN,
            co2_weight=TS_CO2_WEIGHT,
            max_nodes=TS_MAX_NODES,
            iterations=TS_ITERATIONS,
            neighborhood=TS_NEIGHBORHOOD,
            tenure_init=TS_TENURE_INIT,
            tenure_min=TS_TENURE_MIN,
            tenure_max=TS_TENURE_MAX,
            reaction_factor=TS_REACTION_FACTOR,
            seed=TS_SEED
        )
    t1 = time.perf_counter()
    runtime_van = t1 - t0

    van_eval = evaluate_van_routes(van_routes, D_van)

    bike_routes_per_hub: Dict[int, List[List[int]]] = {}
    bike_coords_per_hub: Dict[int, List[Tuple[float, float]]] = {}
    D_bike_per_hub: Dict[int, List[List[float]]] = {}
    runtime_bikes = 0.0

    for v_idx, h_idx in van_node_to_hub.items():
        cust_indices = hub_to_customers[h_idx]
        if not cust_indices:
            continue

        hub_row = df_hubs.iloc[h_idx]
        hub_coord = (float(hub_row.lat), float(hub_row.lon))

        coords = [hub_coord]
        demands = [0]

        for ci in cust_indices:
            row = df.loc[ci]
            coords.append((float(row.lat), float(row.lon)))
            demands.append(int(row["num_packages"]))

        D_bike = build_distance_matrix(coords)

        t0 = time.perf_counter()
        routes_bike = clarke_wright_savings_vrp(demands, D_bike, CAPACITY_BIKE)
        if USE_TABU:
            routes_bike = rts_improve_vrp(
                demands, D_bike, CAPACITY_BIKE, routes_bike,
                SPEED_BIKE_KMPH, DRIVER_COST_BIKE_EUR_PER_H, 0.0,
                objective=TS_OBJECTIVE,
                co2_g_per_km=CO2_G_PER_KM_BIKE,
                co2_weight=TS_CO2_WEIGHT,
                max_nodes=TS_MAX_NODES,
            iterations=TS_ITERATIONS,
            neighborhood=TS_NEIGHBORHOOD,
            tenure_init=TS_TENURE_INIT,
            tenure_min=TS_TENURE_MIN,
            tenure_max=TS_TENURE_MAX,
            reaction_factor=TS_REACTION_FACTOR,
            seed=TS_SEED
        )
        t1 = time.perf_counter()
        runtime_bikes += (t1 - t0)

        bike_routes_per_hub[h_idx] = routes_bike
        bike_coords_per_hub[h_idx] = coords
        D_bike_per_hub[h_idx] = D_bike

    bike_eval = evaluate_bike_routes(bike_routes_per_hub, D_bike_per_hub)

    num_open_hubs = len(van_node_to_hub)
    hub_fix_cost = num_open_hubs * HUB_FIX_COST_EUR_PER_DAY

    total_cost_eur = van_eval["cost_eur"] + bike_eval["cost_eur"] + hub_fix_cost
    total_co2_kg = van_eval["co2_kg"] + bike_eval["co2_kg"]

    scenario = sheet_name.split("_")[0]
    day_name = sheet_name.split("_")[1]

    m = create_map(df, df_hubs, hub_to_customers,
                   van_routes, van_coords,
                   bike_routes_per_hub, bike_coords_per_hub,
                   scenario, day_name)

    os.makedirs(out_dir, exist_ok=True)
    html_path = os.path.join(out_dir, f"{sheet_name}_Savings_GA.html")
    m.save(html_path)

    return {
        "scenario": scenario,
        "day": day_name,
        "customers": len(df),
        "open_hubs": num_open_hubs,
        "van_km": van_eval["km"],
        "bike_km": bike_eval["km"],
        "total_km": van_eval["km"] + bike_eval["km"],
        "cost_eur_vans": van_eval["cost_eur"],
        "cost_eur_bikes": bike_eval["cost_eur"],
        "cost_eur_hubs": hub_fix_cost,
        "cost_eur_total": total_cost_eur,
        "co2_kg_vans": van_eval["co2_kg"],
        "co2_kg_total": total_co2_kg,
        "runtime_s": runtime_van + runtime_bikes,
        "objective_cost": total_cost_eur,
        "objective_co2": total_co2_kg,
        "map_html": html_path,
    }



def main():

    global XLSX_PATH, OUTPUT_DIR
    global USE_TABU, TS_OBJECTIVE, TS_CO2_WEIGHT, TS_MAX_NODES
    global TS_ITERATIONS, TS_NEIGHBORHOOD
    global TS_TENURE_INIT, TS_TENURE_MIN, TS_TENURE_MAX, TS_REACTION_FACTOR, TS_SEED
    global XLSX_PATH, OUTPUT_DIR

    parser = argparse.ArgumentParser(description="Case 2 – Savings + Reactive Tabu Search (ohne 2-Opt)")
    parser.add_argument("--xlsx", default=XLSX_PATH)
    parser.add_argument("--output_dir", default=OUTPUT_DIR)
    parser.add_argument("--no_tabu", action="store_true")
    parser.add_argument("--ts_obj", choices=["cost", "co2", "weighted"], default=TS_OBJECTIVE)
    parser.add_argument("--ts_co2_weight", type=float, default=TS_CO2_WEIGHT)
    parser.add_argument("--ts_max_nodes", type=int, default=TS_MAX_NODES)
    parser.add_argument("--ts_iter", type=int, default=TS_ITERATIONS)
    parser.add_argument("--ts_neigh", type=int, default=TS_NEIGHBORHOOD)
    parser.add_argument("--ts_tenure_init", type=int, default=TS_TENURE_INIT)
    parser.add_argument("--ts_tenure_min", type=int, default=TS_TENURE_MIN)
    parser.add_argument("--ts_tenure_max", type=int, default=TS_TENURE_MAX)
    parser.add_argument("--ts_react", type=float, default=TS_REACTION_FACTOR)
    parser.add_argument("--ts_seed", type=int, default=TS_SEED)
    args = parser.parse_args()

    XLSX_PATH = args.xlsx
    OUTPUT_DIR = args.output_dir
    USE_TABU = not args.no_tabu
    USE_TWO_OPT = False
    TS_OBJECTIVE = args.ts_obj
    TS_CO2_WEIGHT = args.ts_co2_weight
    TS_MAX_NODES = args.ts_max_nodes
    TS_ITERATIONS = args.ts_iter
    TS_NEIGHBORHOOD = args.ts_neigh
    TS_TENURE_INIT = args.ts_tenure_init
    TS_TENURE_MIN = args.ts_tenure_min
    TS_TENURE_MAX = args.ts_tenure_max
    TS_REACTION_FACTOR = args.ts_react
    TS_SEED = args.ts_seed

    df_houses, df_hubs = load_data()
    scenarios = [("S1", 2500), ("S2", 5000), ("S3", 10000)]

    all_results = []

    for scen_name, max_cust in scenarios:
        print(f"===== Szenario-Gruppe {scen_name} (Fall 2 – Savings + GA) =====")

        for day in range(1, 6):
            sheet_name = f"{scen_name}_{day}"
            customers = len(df_houses)
            if MAX_CUSTOMERS_PER_DAY > 0:
                customers = min(customers, MAX_CUSTOMERS_PER_DAY)
            customers = min(customers, max_cust)

            print(f"\n-- {sheet_name}: plane mit {customers} Kunden --")

            res = run_day_with_savings(
                sheet_name, customers, df_houses, df_hubs,
                os.path.join(OUTPUT_DIR, scen_name)
            )
            all_results.append(res)

            print(f"  offene Hubs: {res['open_hubs']}")
            print(f"  Fahrzeug-km: {res['van_km']:.1f}")
            print(f"  Bike-km:     {res['bike_km']:.1f}")
            print(f"  Kosten ges.: {res['cost_eur_total']:.2f} €")
            print(f"  CO2 ges.:    {res['co2_kg_total']:.2f} kg")
            print(f"  Laufzeit:    {res['runtime_s']:.3f} s")
            print(f"  Karte:       {res['map_html']}")

    df_results = pd.DataFrame(all_results)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_path = os.path.join(OUTPUT_DIR, "S_Savings_GA_results.csv")
    df_results.to_csv(csv_path, index=False)
    print("\nGesamtergebnisse in:", csv_path)


if __name__ == "__main__":
    main()
