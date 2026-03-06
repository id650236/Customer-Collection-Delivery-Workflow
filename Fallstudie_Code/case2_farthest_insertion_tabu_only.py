

import math
import time
import os
import random

import argparse
from typing import List, Tuple, Dict

import pandas as pd
import folium
from folium.plugins import BeautifyIcon



XLSX_PATH = "Daten_Knoten.xlsx"

DEPOT_LAT = 52.2640589
DEPOT_LON = 10.5410095

DETOUR_FACTOR = 1.28

CAPACITY_VAN = 250                 # Pakete
SPEED_VAN_KMPH = 30.0              # km/h
DRIVER_COST_VAN_EUR_PER_H = 30.0   # €/h
FUEL_L_PER_100KM = 11.9            # l/100 km
CO2_G_PER_KM_VAN = 247.0           # g/km

CAPACITY_BIKE = 10                 # Pakete
SPEED_BIKE_KMPH = 15.0             # km/h
DRIVER_COST_BIKE_EUR_PER_H = 25.0  # €/h
CO2_G_PER_KM_BIKE = 0.0            # g/km (angenommen vernachlässigbar)

HUB_FIX_COST_EUR_PER_DAY = 100.0   # €/Hub/Tag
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
FUEL_EUR_PER_L = 1.8               # Annahme: Kraftstoffpreis
MAX_CUSTOMERS_PER_DAY = -1         # -1 = alle, sonst Begrenzung (z.B. für Tests)
OUTPUT_DIR = "case2_farthest_insertion_tabuOnly"



def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Luftliniendistanz zweier GPS-Koordinaten in km (Haversine-Formel)."""
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return R * c


def road_distance_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Straßenentfernung als Luftlinie * Umwegfaktor."""
    return DETOUR_FACTOR * haversine_km(a[0], a[1], b[0], b[1])


def build_distance_matrix(coords: List[Tuple[float, float]]) -> List[List[float]]:
    """Baut eine symmetrische Distanzmatrix für die gegebenen Koordinaten."""
    n = len(coords)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = road_distance_km(coords[i], coords[j])
            D[i][j] = d
            D[j][i] = d
    return D


def route_distance(route: List[int], D: List[List[float]]) -> float:
    """Gesamtlänge einer Route (Sequenz von Indizes in D)."""
    dist = 0.0
    for i in range(len(route) - 1):
        dist += D[route[i]][route[i + 1]]
    return dist



def farthest_insertion_tsp(D: List[List[float]], start: int = 0) -> List[int]:

    n = len(D)
    all_nodes = set(range(n))
    tour = [start]

    far_node = max(all_nodes - {start}, key=lambda j: D[start][j])
    tour.append(far_node)
    tour.append(start)  # Tour schließen

    remaining = all_nodes - set(tour)

    while remaining:
        far_node = max(
            remaining,
            key=lambda j: min(D[j][k] for k in tour)
        )

        best_pos = None
        best_increase = float("inf")

        for i in range(len(tour) - 1):
            a = tour[i]
            b = tour[i + 1]
            increase = D[a][far_node] + D[far_node][b] - D[a][b]
            if increase < best_increase:
                best_increase = increase
                best_pos = i + 1

        tour.insert(best_pos, far_node)
        remaining.remove(far_node)

    return tour


def split_tsp_route_to_vrp(tour: List[int],
                           demands: List[int],
                           capacity: int) -> List[List[int]]:

    routes: List[List[int]] = []
    current_route = [tour[0]]
    current_load = 0

    for node in tour[1:]:
        if node == tour[0]:
            continue

        d = demands[node]
        if current_load + d <= capacity:
            current_route.append(node)
            current_load += d
        else:
            current_route.append(tour[0])
            routes.append(current_route)

            current_route = [tour[0], node]
            current_load = d

    current_route.append(tour[0])
    routes.append(current_route)

    return routes


def farthest_insertion_vrp(demands: List[int],
                           D: List[List[float]],
                           capacity: int) -> List[List[int]]:
    """VRP-Eröffnung auf Basis einer Farthest-Insertion-TSP-Tour."""
    tsp_tour = farthest_insertion_tsp(D, start=0)
    return split_tsp_route_to_vrp(tsp_tour, demands, capacity)



def two_opt_route(route: List[int], D: List[List[float]]) -> List[int]:
    """2-Opt-Verbesserung für eine Route."""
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


def improve_routes_two_opt(routes: List[List[int]], D: List[List[float]]) -> List[List[int]]:
    """Wendet 2-Opt auf jede Route separat an (hier nur noch optional)."""
    return [two_opt_route(r, D) for r in routes]



def routes_to_perm(routes: List[List[int]]) -> List[int]:
    """
    Wandelt eine Routenlösung in eine Permutation aller Nicht-Depot-Knoten um.
    Routen enthalten Knoten-IDs, 0 ist jeweils das Depot/Hub.
    """
    perm: List[int] = []
    for r in routes:
        for node in r:
            if node != 0:
                perm.append(node)
    return perm


def perm_to_routes(perm: List[int],
                   demands: List[int],
                   capacity: int) -> List[List[int]]:
    """
    Dekodiert eine Permutation zurück in kapazitätsbeschränkte Routen.
    Es wird von links nach rechts aufgefüllt, bis die Kapazität voll ist,
    dann wird eine neue Route begonnen.
    """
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
    """
    Kostenfunktion des GA (Euro!):
    - Fahrleistung der Routen (aus Permutation decodiert)
    - Fahrerlohn (Stunden * €/h)
    - Kraftstoffkosten (falls fuel_l_per_100km > 0)
    """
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
    """CO2-Funktion des GA (kg CO2) aus der dekodierten Permutation."""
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
    """
    Zielfunktion des GA:
    - objective='cost'     -> Euro (wie Auswertung: Fahrer + Fuel)
    - objective='co2'      -> kg CO2
    - objective='weighted' -> cost_eur + co2_weight * co2_kg
    """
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
    """
    Reactive Tabu Search auf Permutations-Ebene (ähnlich GA-Representation).
    Optimiert exakt dieselbe Zielfunktion wie die Auswertung (cost/co2/weighted).

    - Nachbarschaft: zufällige SWAP- und RELOCATE-Moves
    - Tabu-Liste speichert Moves (swap(i,j) bzw. relocate(node, new_pos)) mit Ablaufiteration
    - Aspiration: tabu wird erlaubt, wenn Kandidat globale Bestlösung verbessert
    - Reactive: bei Wiederholungen wird Tabu-Tenure erhöht, sonst langsam reduziert
    """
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
    """Berechnet km, Fahrzeit, Kosten, CO2 der Lieferfahrzeug-Touren."""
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
    """Berechnet km, Zeit, Kosten, CO2 für alle Lastenrad-Touren."""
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
    """Liest Houses- und Hubs-Sheets ein."""
    xls = pd.ExcelFile(XLSX_PATH)
    df_houses = pd.read_excel(xls, "Houses")
    df_hubs = pd.read_excel(xls, "Hubs")
    return df_houses, df_hubs


def assign_customers_to_hubs(df_houses: pd.DataFrame,
                             df_hubs: pd.DataFrame) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    """
    ordnet jedem Hub eine Liste von Kundenindizes zu und gibt zusätzlich
    ein Mapping von Kundenindex -> Hubindex zurück.
    """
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
    """Erzeugt eine kleine Legende."""
    legend_html = """
    <div style="
        position: fixed;
        bottom: 30px;
        left: 30px;
        width: 180px;
        z-index: 9999;
        font-size: 12px;
        background-color: white;
        padding: 10px;
        border: 2px solid grey;
        border-radius: 8px;
        ">
        <b>Legende</b><br>
        <span style="color:red;">&#9632;</span> Depot<br>
        <span style="color:blue;">&#9632;</span> Hub<br>
        <span style="color:green;">&#9679;</span> Kunde<br>
        <span style="color:black;">▬</span> Lieferfahrzeug-Route<br>
        <span style="color:orange;">▬</span> Lastenrad-Route
    </div>
    """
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
    """Erzeugt eine Folium-Karte mit Depot, Hubs, Kunden und Routen."""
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
        f"Fall 2 – Farthest Insertion + GA – {scenario} / {day_name}</h4>"
    )
    m.get_root().html.add_child(title)
    return m



def run_day_with_farthest_insertion(sheet_name: str,
                                    customers: int,
                                    df_houses: pd.DataFrame,
                                    df_hubs: pd.DataFrame,
                                    out_dir: str) -> Dict[str, object]:
    """
    Führt für einen Tag eines Szenarios die komplette Planung durch.
    """
    df = df_houses.nlargest(customers, "population").copy()
    df = df.reset_index(drop=True)

    df["num_packages"] = 1

    hub_to_customers, customer_to_hub = assign_customers_to_hubs(df, df_hubs)

    van_coords: List[Tuple[float, float]] = [(DEPOT_LAT, DEPOT_LON)]
    van_demands: List[int] = [0]
    van_node_to_hub_index: Dict[int, int] = {}

    for h_idx, cust_list in hub_to_customers.items():
        if not cust_list:
            continue

        v_idx = len(van_coords)
        hub_row = df_hubs.iloc[h_idx]
        van_coords.append((float(hub_row.lat), float(hub_row.lon)))
        demand = int(df.loc[cust_list, "num_packages"].sum())
        van_demands.append(demand)
        van_node_to_hub_index[v_idx] = h_idx

    D_van = build_distance_matrix(van_coords)

    t0 = time.perf_counter()
    van_routes = farthest_insertion_vrp(van_demands, D_van, CAPACITY_VAN)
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
    runtime_bike_total = 0.0

    for v_idx, h_idx in van_node_to_hub_index.items():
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
            demands.append(int(row.num_packages))

        D_bike = build_distance_matrix(coords)

        t0 = time.perf_counter()
        routes_bike = farthest_insertion_vrp(demands, D_bike, CAPACITY_BIKE)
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
        runtime_bike_total += (t1 - t0)

        bike_routes_per_hub[h_idx] = routes_bike
        bike_coords_per_hub[h_idx] = coords
        D_bike_per_hub[h_idx] = D_bike

    bike_eval = evaluate_bike_routes(bike_routes_per_hub, D_bike_per_hub)

    num_open_hubs = len(van_node_to_hub_index)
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
    html_path = os.path.join(out_dir, f"{sheet_name}_FI_GA.html")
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
        "runtime_s": runtime_van + runtime_bike_total,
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

    parser = argparse.ArgumentParser(description="Case 2 – Farthest Insertion + Reactive Tabu Search (ohne 2-Opt)")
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
        print(f"===== Szenario-Gruppe {scen_name} (Fall 2 – FI + GA) =====")

        for day in range(1, 6):
            sheet_name = f"{scen_name}_{day}"

            customers = len(df_houses)
            if MAX_CUSTOMERS_PER_DAY > 0:
                customers = min(customers, MAX_CUSTOMERS_PER_DAY)
            customers = min(customers, max_cust)

            print(f"\n-- {sheet_name}: plane mit {customers} Kunden --")

            res = run_day_with_farthest_insertion(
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
    csv_path = os.path.join(OUTPUT_DIR, "S_FI_GA_results.csv")
    df_results.to_csv(csv_path, index=False)
    print("\nGesamtergebnisse in:", csv_path)


if __name__ == "__main__":
    main()