"""
Fallstudie WS 2025/26 – Fall 3: Kombination Direktbelieferung + Hubs + Lastenräder
Eröffnungsverfahren: Farthest Insertion + 2-Opt + Genetischer Algorithmus (GA)

Dieses Skript:
- liest 'Daten_Knoten.xlsx'
- ordnet alle Kunden zunächst ihrem nächstgelegenen Hub zu
- wählt bis zu MAX_BIKE_HUBS Hubs als Lastenrad-Hubs
- begrenzt pro Lastenrad-Hub die Anzahl der Lastenradtouren auf MAX_BIKE_TOURS_PER_HUB
- teilt Kunden in:
    * Kunden, die per Lastenrad vom Hub beliefert werden
    * Kunden, die direkt per Lieferfahrzeug beliefert werden
- plant Touren:
    * Lieferfahrzeuge: Depot -> (Hubs + direkte Kunden) -> Depot (VRP)
    * Lastenräder: Hub -> ausgewählte Kunden -> Hub (VRP)
- nutzt Farthest Insertion als Eröffnungsverfahren und 2-Opt als lokale Verbesserung
- berechnet Kosten (Euro) und CO2-Emissionen sowie Rechenzeit
- erzeugt pro Szenario/Tag eine Folium-Karte mit Depot, Hubs, Kunden, Routen und Legende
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

DETOUR_FACTOR = 1.28

CAPACITY_VAN = 250                 # Pakete
SPEED_VAN_KMPH = 30.0              # km/h
FUEL_L_PER_100KM = 11.9            # l/100km
CO2_G_PER_KM_VAN = 247.0           # g/km
DRIVER_COST_VAN_EUR_PER_H = 30.0   # €/h

CAPACITY_BIKE = 10                 # Pakete
SPEED_BIKE_KMPH = 15.0             # km/h
DRIVER_COST_BIKE_EUR_PER_H = 25.0  # €/h
CO2_G_PER_KM_BIKE = 0.0            # g/km (vernachlässigt)

HUB_FIX_COST_EUR_PER_DAY = 100.0   # €/Hub/Tag

MAX_BIKE_HUBS = 10            # max. Anzahl Hubs, an denen Lastenräder eingesetzt werden
MAX_BIKE_TOURS_PER_HUB = 10    # max. Anzahl Lastenrad-Touren je Hub (pro Tag)

USE_GA = True
GA_OBJECTIVE = "cost"            # "cost", "co2", "weighted"
GA_CO2_WEIGHT = 0.0              # nur bei objective="weighted"
GA_MAX_NODES = 400               # Sicherheitsgrenze (zu große Instanzen => GA überspringen)
GA_SEED = 42

GA_POP_SIZE = 40
GA_GENERATIONS = 80
GA_ELITE_SIZE = 4
GA_TOURNAMENT_SIZE = 3
GA_CROSSOVER_PROB = 0.9
GA_MUTATION_PROB = 0.2

USE_TWO_OPT = True


FUEL_EUR_PER_L = 1.8
MAX_CUSTOMERS_PER_DAY = -1     # -1 = alle Kunden
OUTPUT_DIR = "case3_farthest_insertion_GA_2opt"



def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Luftlinienentfernung zweier GPS-Punkte in km (Haversine-Formel)."""
    R = 6371.0
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def road_distance_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """Straßenentfernung als Luftlinie * Umwegfaktor."""
    return DETOUR_FACTOR * haversine_km(a[0], a[1], b[0], b[1])


def build_distance_matrix(coords: List[Tuple[float, float]]) -> List[List[float]]:
    """Erzeugt Distanzmatrix für eine Liste von Koordinaten."""
    n = len(coords)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = road_distance_km(coords[i], coords[j])
            D[i][j] = d
            D[j][i] = d
    return D



def farthest_insertion_vrp(demands: List[int],
                           D: List[List[float]],
                           capacity: int) -> List[List[int]]:
    """
    Farthest-Insertion-Heuristik für das Capacitated VRP.

    demands: Nachfrage je Knoten (Index 0 = Depot/Hub, 1..n = Kunden/Hubs)
    D: Distanzmatrix
    capacity: Fahrzeugkapazität
    Rückgabe: Liste von Routen [0, ..., 0]
    """
    unrouted = set(range(1, len(demands)))
    routes: List[List[int]] = []
    loads: List[int] = []

    while unrouted:
        farthest = max(unrouted, key=lambda i: D[0][i])
        unrouted.remove(farthest)
        routes.append([0, farthest, 0])
        loads.append(demands[farthest])

        improved = True
        while improved and unrouted:
            improved = False
            best_delta = None
            best_choice = None  # (node, route_index, insert_pos)

            for i in list(unrouted):
                for r_idx, r in enumerate(routes):
                    if loads[r_idx] + demands[i] > capacity:
                        continue

                    best_pos_for_i = None
                    best_inc_for_i = None

                    for pos in range(1, len(r)):
                        a = r[pos - 1]
                        b = r[pos]
                        inc = D[a][i] + D[i][b] - D[a][b]
                        if best_inc_for_i is None or inc < best_inc_for_i:
                            best_inc_for_i = inc
                            best_pos_for_i = pos

                    if best_inc_for_i is not None:
                        if best_delta is None or best_inc_for_i < best_delta:
                            best_delta = best_inc_for_i
                            best_choice = (i, r_idx, best_pos_for_i)

            if best_choice is not None:
                i, r_idx, pos = best_choice
                routes[r_idx].insert(pos, i)
                loads[r_idx] += demands[i]
                unrouted.remove(i)
                improved = True

    return routes


def route_distance(route: List[int], D: List[List[float]]) -> float:
    """Gesamtdistanz einer Route."""
    dist = 0.0
    for i in range(len(route) - 1):
        dist += D[route[i]][route[i + 1]]
    return dist


def two_opt_route(route: List[int], D: List[List[float]]) -> List[int]:
    """2-Opt-Verbesserung einer Route."""
    best = route
    improved = True
    while improved:
        improved = False
        best_dist = route_distance(best, D)
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                new = best[:i] + best[i:j][::-1] + best[j:]
                d_new = route_distance(new, D)
                if d_new + 1e-9 < best_dist:
                    best = new
                    improved = True
                    break
            if improved:
                break
    return best


def improve_routes_two_opt(routes: List[List[int]],
                           D: List[List[float]]) -> List[List[int]]:
    """Wendet 2-Opt auf jede Route an."""
    return [two_opt_route(r, D) for r in routes]




def routes_to_perm(routes: List[List[int]]) -> List[int]:
    """Wandelt eine Routenlösung in eine Permutation aller Nicht-Depot-Knoten um."""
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


def objective_from_perm(perm: List[int],
                        demands: List[int],
                        capacity: int,
                        D: List[List[float]],
                        speed_kmph: float,
                        driver_cost_per_h: float,
                        fuel_l_per_100km: float,
                        co2_g_per_km: float,
                        objective: str = "cost",
                        co2_weight: float = 0.0) -> float:
    """
    Zielfunktion im GA – MUSS zur Auswertung passen.
    - objective="cost": Euro-Kosten (Fahrer + Treibstoff)
    - objective="co2" : CO2-Emissionen (kg)
    - objective="weighted": Euro + co2_weight * CO2(kg)
    """
    routes = perm_to_routes(perm, demands, capacity)
    km = sum(route_distance(r, D) for r in routes)
    hours = km / speed_kmph if speed_kmph > 0 else 0.0

    driver_cost = hours * driver_cost_per_h
    fuel_cost = 0.0
    if fuel_l_per_100km is not None and fuel_l_per_100km > 0:
        liters = km * (fuel_l_per_100km / 100.0)
        fuel_cost = liters * FUEL_EUR_PER_L

    co2_kg = (km * co2_g_per_km) / 1000.0 if co2_g_per_km is not None else 0.0

    if objective == "co2":
        return co2_kg
    if objective == "weighted":
        return (driver_cost + fuel_cost) + float(co2_weight) * co2_kg
    return driver_cost + fuel_cost


def tournament_select(population: List[List[int]], fitness: List[float]) -> List[int]:
    import random
    best = None
    best_fit = None
    for _ in range(GA_TOURNAMENT_SIZE):
        i = random.randrange(len(population))
        if best is None or fitness[i] < best_fit:
            best = population[i]
            best_fit = fitness[i]
    return best[:]  # copy


def order_crossover(p1: List[int], p2: List[int]) -> List[int]:
    """Order-Crossover (OX) für Permutationen."""
    import random
    if len(p1) <= 2:
        return p1[:]
    a, b = sorted(random.sample(range(len(p1)), 2))
    child = [None] * len(p1)
    child[a:b] = p1[a:b]
    fill = [x for x in p2 if x not in child[a:b]]
    j = 0
    for i in range(len(child)):
        if child[i] is None:
            child[i] = fill[j]
            j += 1
    return child


def mutate_swap(ind: List[int]) -> None:
    """Einfache Mutation: zwei Positionen tauschen."""
    import random
    if len(ind) <= 2:
        return
    i, j = random.sample(range(len(ind)), 2)
    ind[i], ind[j] = ind[j], ind[i]


def ga_improve_vrp(demands: List[int],
                   D: List[List[float]],
                   capacity: int,
                   init_routes: List[List[int]],
                   speed_kmph: float,
                   driver_cost_per_h: float,
                   fuel_l_per_100km: float,
                   co2_g_per_km: float,
                   objective: str = "cost",
                   co2_weight: float = 0.0,
                   max_nodes: int = 400,
                   seed: int = 42) -> List[List[int]]:
    """
    Genetischer Algorithmus als Verbesserungsverfahren für ein VRP:
    - Kodierung: Permutation aller Nicht-Depot-Knoten
    - Decoding: Greedy-Split nach Kapazität (perm_to_routes)
    - Fitness: objective_from_perm (MUSS zur Auswertung passen)
    """
    import random

    base_perm = routes_to_perm(init_routes)
    n = len(base_perm)

    if n <= 2 or n > max_nodes:
        return init_routes

    random.seed(seed)

    population: List[List[int]] = [base_perm[:]]
    for _ in range(GA_POP_SIZE - 1):
        p = base_perm[:]
        random.shuffle(p)
        population.append(p)

    for _ in range(GA_GENERATIONS):
        fitness = [
            objective_from_perm(ind, demands, capacity, D,
                                speed_kmph, driver_cost_per_h,
                                fuel_l_per_100km, co2_g_per_km,
                                objective=objective, co2_weight=co2_weight)
            for ind in population
        ]

        elite_indices = sorted(range(len(population)),
                               key=lambda i: fitness[i])[:GA_ELITE_SIZE]
        elites = [population[i][:] for i in elite_indices]

        new_pop: List[List[int]] = elites[:]
        while len(new_pop) < GA_POP_SIZE:
            p1 = tournament_select(population, fitness)
            p2 = tournament_select(population, fitness)

            if random.random() < GA_CROSSOVER_PROB:
                child = order_crossover(p1, p2)
            else:
                child = p1[:]

            if random.random() < GA_MUTATION_PROB:
                mutate_swap(child)

            new_pop.append(child)

        population = new_pop

    fitness = [
        objective_from_perm(ind, demands, capacity, D,
                            speed_kmph, driver_cost_per_h,
                            fuel_l_per_100km, co2_g_per_km,
                            objective=objective, co2_weight=co2_weight)
        for ind in population
    ]
    best_idx = min(range(len(population)), key=lambda i: fitness[i])
    best_perm = population[best_idx]
    return perm_to_routes(best_perm, demands, capacity)

def evaluate_van_routes(routes: List[List[int]],
                        D: List[List[float]]) -> Dict[str, float]:
    """Bewertet alle Lieferfahrzeug-Routen."""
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


def evaluate_bike_routes(routes_per_hub: Dict[int, List[List[int]]],
                         D_per_hub: Dict[int, List[List[float]]]) -> Dict[str, float]:
    """Bewertet alle Lastenrad-Routen über alle Hubs."""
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
    """Lädt die Hubs-Tabelle."""
    hubs = pd.read_excel(xls, sheet_name="Hubs", engine="openpyxl")
    hubs.columns = [c.strip().lower() for c in hubs.columns]
    return hubs


def find_scenario_sheets(xls: pd.ExcelFile) -> Dict[str, List[str]]:
    """
    Sucht Blätter S1_1..S1_5, S2_1..S2_5, S3_1..S3_5.
    Rückgabe: {"S1": [...], "S2": [...], "S3": [...]}
    """
    groups: Dict[str, List[Tuple[int, str]]] = {}
    for name in xls.sheet_names:
        m = re.match(r"^(S[123])[_-]?(\d+)$", name.strip())
        if not m:
            continue
        g = m.group(1)
        d = int(m.group(2))
        groups.setdefault(g, []).append((d, name))

    result: Dict[str, List[str]] = {}
    for g, lst in groups.items():
        ordered = [n for _, n in sorted(lst)]
        if len(ordered) >= 5:
            result[g] = ordered[:5]
    return result


def assign_customers_to_hubs(customers: pd.DataFrame,
                             hubs: pd.DataFrame) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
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
        c_coord = (float(row.lat), float(row.lon))
        best_h = None
        best_d = None
        for h_idx, h_coord in enumerate(hub_coords):
            d = road_distance_km(c_coord, h_coord)
            if best_d is None or d < best_d:
                best_d = d
                best_h = h_idx
        mapping[best_h].append(idx)
        c_to_hub[idx] = best_h

    return mapping, c_to_hub



def select_bike_hubs_and_customers(
    customers: pd.DataFrame,
    hubs: pd.DataFrame,
    hub_to_customers: Dict[int, List[int]],
    max_bike_hubs: int,
    max_bike_tours_per_hub: int
):
    """
    Wählt:
    - bis zu max_bike_hubs Hubs, an denen Lastenräder eingesetzt werden
    - pro dieser Hubs eine Teilmenge der Kunden für Lastenräder (begrenzte Tourenzahl)
    restliche Kunden werden direkt per Lieferfahrzeug beliefert.

    Rückgabe:
    - bike_customers_by_hub: hub_idx -> Liste Kunden-Indizes (per Lastenrad)
    - direct_customers: Liste Kunden-Indizes (per Lieferfahrzeug)
    - open_bike_hubs: Liste hub_idx (tatsächlich genutzte Lastenrad-Hubs)
    - service_mode: kunden_index -> "bike" oder "van"
    """
    hub_total_demand: Dict[int, int] = {}
    for h_idx, cust_list in hub_to_customers.items():
        if not cust_list:
            continue
        d = int(customers.loc[cust_list, "num_packages"].sum())
        hub_total_demand[h_idx] = d

    hubs_with_demand = sorted(hub_total_demand.items(),
                              key=lambda x: x[1],
                              reverse=True)
    selected_hubs = [h for h, _ in hubs_with_demand[:max_bike_hubs]]

    bike_customers_by_hub: Dict[int, List[int]] = {h: [] for h in selected_hubs}
    direct_customers: List[int] = []
    service_mode: Dict[int, str] = {}

    for h_idx, cust_list in hub_to_customers.items():
        if not cust_list:
            continue

        if h_idx not in selected_hubs:
            for ci in cust_list:
                direct_customers.append(ci)
                service_mode[ci] = "van"
            continue

        max_bike_capacity = max_bike_tours_per_hub * CAPACITY_BIKE
        used_capacity = 0

        hub_row = hubs.iloc[h_idx]
        hub_coord = (float(hub_row.lat), float(hub_row.lon))
        entries = []
        for ci in cust_list:
            row = customers.loc[ci]
            c_coord = (float(row.lat), float(row.lon))
            d = road_distance_km(c_coord, hub_coord)
            demand_ci = int(row["num_packages"])
            entries.append((ci, d, demand_ci))
        entries.sort(key=lambda x: x[1])  # nach Distanz

        for ci, _, dem in entries:
            if used_capacity + dem <= max_bike_capacity:
                bike_customers_by_hub[h_idx].append(ci)
                service_mode[ci] = "bike"
                used_capacity += dem
            else:
                direct_customers.append(ci)
                service_mode[ci] = "van"

    open_bike_hubs = [h for h, lst in bike_customers_by_hub.items() if lst]

    bike_customers_by_hub = {h: lst for h, lst in bike_customers_by_hub.items() if lst}

    return bike_customers_by_hub, direct_customers, open_bike_hubs, service_mode



def add_legend(m: folium.Map):
    """Fügt der Karte eine Legende hinzu."""
    html = """
    <div style="position: fixed; bottom: 50px; left: 50px; width: 240px;
                z-index:9999; font-size:14px; background:white; border:2px solid grey; padding:10px;">
      <b>Legende</b><br>
      <i style="background:red;width:10px;height:10px;float:left;margin-right:5px;"></i> Depot<br>
      <i style="background:blue;width:10px;height:10px;float:left;margin-right:5px;"></i> Hub mit Lastenrad<br>
      <i style="background:lightgray;width:10px;height:10px;float:left;margin-right:5px;"></i> Hub ohne Lastenrad<br>
      <i style="background:green;width:10px;height:10px;float:left;margin-right:5px;"></i> Kunde<br>
      <i style="background:#00008B;width:20px;height:3px;float:left;margin:5px 5px 0 0;"></i> Lieferfahrzeug-Route<br>
      <i style="background:orange;width:20px;height:3px;float:left;margin:5px 5px 0 0;"></i> Lastenrad-Route
    </div>
    """
    m.get_root().html.add_child(folium.Element(html))


def build_map_for_day(
    scenario_name: str,
    customers: pd.DataFrame,
    hubs: pd.DataFrame,
    hub_to_customers: Dict[int, List[int]],
    c_to_hub: Dict[int, int],
    bike_customers_by_hub: Dict[int, List[int]],
    direct_customers: List[int],
    open_bike_hubs: List[int],
    service_mode: Dict[int, str],
    van_routes: List[List[int]],
    van_coords: List[Tuple[float, float]],
    van_node_type: Dict[int, str],
    van_node_hub: Dict[int, int],
    van_node_customer: Dict[int, int],
    hub_bike_demand: Dict[int, int],
    bike_routes_per_hub: Dict[int, List[List[int]]],
    bike_coords_per_hub: Dict[int, List[Tuple[float, float]]],
    out_path: str
):
    """Erzeugt die Folium-Karte für ein Szenario/Tag im Fall 3."""
    m = folium.Map(location=[DEPOT_LAT, DEPOT_LON],
                   zoom_start=12,
                   control_scale=True,
                   tiles="cartodbpositron")

    folium.Marker(
        [DEPOT_LAT, DEPOT_LON],
        popup="Depot",
        tooltip="Depot",
        icon=folium.Icon(color="red", icon="home")
    ).add_to(m)

    hub_total_demand: Dict[int, int] = {}
    for h_idx, cust_list in hub_to_customers.items():
        if not cust_list:
            continue
        d = int(customers.loc[cust_list, "num_packages"].sum())
        hub_total_demand[h_idx] = d

    for h_idx, row in hubs.iterrows():
        coord = (float(row.lat), float(row.lon))
        total_d = hub_total_demand.get(h_idx, 0)
        bike_d = hub_bike_demand.get(h_idx, 0)
        van_direct_d = total_d - bike_d
        is_bike_hub = h_idx in open_bike_hubs

        color = "blue" if is_bike_hub else "lightgray"

        tooltip = (f"Hub {int(row.id_node)} ({row.description}) – "
                   f"gesamt: {total_d}, per Lastenrad: {bike_d}, direkt: {van_direct_d}")
        popup = (
            f"Hub {int(row.id_node)}<br>"
            f"{row.description}<br>"
            f"Gesamtpakete: {total_d}<br>"
            f"per Lastenrad: {bike_d}<br>"
            f"direkt per Fahrzeug: {van_direct_d}"
        )

        folium.CircleMarker(
            coord,
            radius=5,
            color=color,
            fill=True,
            fill_opacity=0.9,
            tooltip=tooltip,
            popup=popup
        ).add_to(m)

    for idx, row in customers.iterrows():
        coord = (float(row.lat), float(row.lon))
        hub_idx = c_to_hub[idx]
        hub_row = hubs.iloc[hub_idx]
        demand = int(row["num_packages"])
        mode = service_mode.get(idx, "van")  # default: van
        mode_txt = "Lastenrad" if mode == "bike" else "Lieferfahrzeug"

        tooltip = (f"Kunde {int(row.id_house)} – Pakete: {demand} – "
                   f"Hub: {int(hub_row.id_node)} – Service: {mode_txt}")
        popup = (
            f"Kunde {int(row.id_house)}<br>"
            f"Pakete: {demand}<br>"
            f"Nächster Hub: {int(hub_row.id_node)}<br>"
            f"Service: {mode_txt}"
        )

        folium.CircleMarker(
            coord,
            radius=2,
            color="green",
            fill=True,
            fill_opacity=0.9,
            tooltip=tooltip,
            popup=popup
        ).add_to(m)

    for veh_id, r in enumerate(van_routes, start=1):
        coords = [van_coords[i] for i in r]
        nodes = [i for i in r if i != 0]

        node_delivered: Dict[int, int] = {}
        total_load = 0

        for vn in nodes:
            if van_node_type[vn] == "hub":
                h_idx = van_node_hub[vn]
                delivered = hub_bike_demand.get(h_idx, 0)
            else:
                ci = van_node_customer[vn]
                delivered = int(customers.loc[ci, "num_packages"])
            node_delivered[vn] = delivered
            total_load += delivered

        remaining = total_load
        steps = [f"Start Depot: {remaining} Pakete"]

        for vn in nodes:
            if van_node_type[vn] == "hub":
                h_idx = van_node_hub[vn]
                h_row = hubs.iloc[h_idx]
                delivered = node_delivered[vn]
                remaining -= delivered
                steps.append(
                    f"Hub {int(h_row.id_node)}: liefert {delivered} → Rest {remaining}"
                )
            else:
                ci = van_node_customer[vn]
                row_c = customers.loc[ci]
                delivered = node_delivered[vn]
                remaining -= delivered
                steps.append(
                    f"Kunde {int(row_c.id_house)}: liefert {delivered} → Rest {remaining}"
                )

        steps.append(f"Ende Depot: Rest {remaining}")
        steps_html = "<br>".join(steps)

        tooltip = (f"Lieferfahrzeug {veh_id} – Knoten: {len(nodes)} – "
                   f"Startpakete: {total_load}")
        popup = folium.Popup(f"{tooltip}<br>{steps_html}", max_width=320)

        folium.PolyLine(
            coords,
            weight=3,
            color="#00008B",
            opacity=0.8,
            tooltip=tooltip,
            popup=popup
        ).add_to(m)

    bike_counter = 1

    for h_idx, routes in bike_routes_per_hub.items():
        h_row = hubs.iloc[h_idx]
        coords_h = bike_coords_per_hub[h_idx]
        cust_idx_list = bike_customers_by_hub[h_idx]

        for r in routes:
            bike_id = bike_counter
            bike_counter += 1

            coords = [coords_h[i] for i in r]
            cust_nodes = [i for i in r if i != 0]

            total_load = 0
            for node in cust_nodes:
                ci = cust_idx_list[node - 1]
                demand_i = int(customers.loc[ci, "num_packages"])
                total_load += demand_i

            remaining = total_load
            steps = [f"Start Hub {int(h_row.id_node)}: {remaining} Pakete"]

            for node in cust_nodes:
                ci = cust_idx_list[node - 1]
                row_c = customers.loc[ci]
                demand_i = int(row_c["num_packages"])
                remaining -= demand_i
                steps.append(
                    f"Kunde {int(row_c.id_house)}: liefert {demand_i} → Rest {remaining}"
                )

            steps.append(f"Ende Hub {int(h_row.id_node)}: Rest {remaining}")
            steps_html = "<br>".join(steps)

            tooltip = (f"Lastenrad {bike_id} (Hub {int(h_row.id_node)}) – "
                       f"Kunden: {len(cust_nodes)} – Startpakete: {total_load}")
            popup = folium.Popup(f"{tooltip}<br>{steps_html}", max_width=320)

            folium.PolyLine(
                coords,
                weight=2,
                color="orange",
                opacity=0.8,
                tooltip=tooltip,
                popup=popup
            ).add_to(m)

    add_legend(m)
    m.save(out_path)



def run_day_case3_fi(
    scenario_name: str,
    customers_df: pd.DataFrame,
    hubs_df: pd.DataFrame,
    out_dir: str
) -> Dict[str, float]:
    """Führt für ein Szenario (Tag) Fall 3 mit Farthest Insertion + 2-Opt aus."""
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
        select_bike_hubs_and_customers(
            df, hubs_df, hub_to_customers,
            MAX_BIKE_HUBS, MAX_BIKE_TOURS_PER_HUB
        )

    hub_bike_demand: Dict[int, int] = {}
    for h_idx, cust_list in bike_customers_by_hub.items():
        d = int(df.loc[cust_list, "num_packages"].sum())
        hub_bike_demand[h_idx] = d


    van_coords: List[Tuple[float, float]] = [(DEPOT_LAT, DEPOT_LON)]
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
        van_coords.append((float(h_row.lat), float(h_row.lon)))
        van_demands.append(d)
        van_node_type[node_index] = "hub"
        van_node_hub[node_index] = h_idx
        node_index += 1

    for ci in direct_customers:
        row_c = df.loc[ci]
        van_coords.append((float(row_c["lat"]), float(row_c["lon"])))
        van_demands.append(int(row_c["num_packages"]))
        van_node_type[node_index] = "cust"
        van_node_customer[node_index] = ci
        node_index += 1

    if len(van_coords) == 1:
        return {}

    D_van = build_distance_matrix(van_coords)

    t0 = time.perf_counter()
    van_routes = farthest_insertion_vrp(van_demands, D_van, CAPACITY_VAN)
    if USE_TWO_OPT:
        van_routes = improve_routes_two_opt(van_routes, D_van)
    if USE_GA:
        van_routes = ga_improve_vrp(
            demands=van_demands,
            D=D_van,
            capacity=CAPACITY_VAN,
            init_routes=van_routes,
            speed_kmph=SPEED_VAN_KMPH,
            driver_cost_per_h=DRIVER_COST_VAN_EUR_PER_H,
            fuel_l_per_100km=FUEL_L_PER_100KM,
            co2_g_per_km=CO2_G_PER_KM_VAN,
            objective=GA_OBJECTIVE,
            co2_weight=GA_CO2_WEIGHT,
            max_nodes=GA_MAX_NODES,
            seed=GA_SEED,
        )
    if USE_TWO_OPT:
        van_routes = improve_routes_two_opt(van_routes, D_van)
    t1 = time.perf_counter()
    runtime_van = t1 - t0

    van_eval = evaluate_van_routes(van_routes, D_van)


    bike_routes_per_hub: Dict[int, List[List[int]]] = {}
    bike_coords_per_hub: Dict[int, List[Tuple[float, float]]] = {}
    D_bike_per_hub: Dict[int, List[List[float]]] = {}
    runtime_bikes = 0.0

    for h_idx, cust_list in bike_customers_by_hub.items():
        if not cust_list:
            continue
        h_row = hubs_df.iloc[h_idx]
        coords = [(float(h_row.lat), float(h_row.lon))]  # Index 0 = Hub
        demands = [0]

        for ci in cust_list:
            row_c = df.loc[ci]
            coords.append((float(row_c["lat"]), float(row_c["lon"])))
            demands.append(int(row_c["num_packages"]))

        D_bike = build_distance_matrix(coords)

        t0 = time.perf_counter()
        routes_bike = farthest_insertion_vrp(demands, D_bike, CAPACITY_BIKE)
        if USE_TWO_OPT:
            routes_bike = improve_routes_two_opt(routes_bike, D_bike)
        if USE_GA:
            routes_bike = ga_improve_vrp(
                demands=demands,
                D=D_bike,
                capacity=CAPACITY_BIKE,
                init_routes=routes_bike,
                speed_kmph=SPEED_BIKE_KMPH,
                driver_cost_per_h=DRIVER_COST_BIKE_EUR_PER_H,
                fuel_l_per_100km=0.0,
                co2_g_per_km=CO2_G_PER_KM_BIKE,
                objective=GA_OBJECTIVE,
                co2_weight=GA_CO2_WEIGHT,
                max_nodes=GA_MAX_NODES,
                seed=GA_SEED,
            )
        if USE_TWO_OPT:
            routes_bike = improve_routes_two_opt(routes_bike, D_bike)
        t1 = time.perf_counter()
        runtime_bikes += (t1 - t0)

        bike_routes_per_hub[h_idx] = routes_bike
        bike_coords_per_hub[h_idx] = coords
        D_bike_per_hub[h_idx] = D_bike

    bike_eval = evaluate_bike_routes(bike_routes_per_hub, D_bike_per_hub)


    num_open_bike_hubs = len(open_bike_hubs)
    hub_fix_cost = num_open_bike_hubs * HUB_FIX_COST_EUR_PER_DAY

    total_cost = van_eval["cost_eur"] + bike_eval["cost_eur"] + hub_fix_cost
    total_co2 = van_eval["co2_kg"] + bike_eval["co2_kg"]  # Bikes idR 0

    objective_cost = total_cost
    objective_co2 = total_co2

    runtime_total = runtime_van + runtime_bikes

    map_path = os.path.join(out_dir, f"{scenario_name}_FI.html")
    build_map_for_day(
        scenario_name,
        df,
        hubs_df,
        hub_to_customers,
        c_to_hub,
        bike_customers_by_hub,
        direct_customers,
        open_bike_hubs,
        service_mode,
        van_routes,
        van_coords,
        van_node_type,
        van_node_hub,
        van_node_customer,
        hub_bike_demand,
        bike_routes_per_hub,
        bike_coords_per_hub,
        map_path
    )

    return {
        "scenario": scenario_name,
        "customers": len(df),
        "open_bike_hubs": num_open_bike_hubs,
        "customers_bike": sum(len(lst) for lst in bike_customers_by_hub.values()),
        "customers_van": len(direct_customers),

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
        "co2_kg_total": total_co2,

        "runtime_s": runtime_total,

        "objective_cost": objective_cost,
        "objective_co2": objective_co2,

        "map_html": map_path,
    }



def main():
    global XLSX_PATH, OUTPUT_DIR, MAX_CUSTOMERS_PER_DAY, FUEL_EUR_PER_L
    global MAX_BIKE_HUBS, MAX_BIKE_TOURS_PER_HUB
    global USE_GA, GA_OBJECTIVE, GA_CO2_WEIGHT, GA_POP_SIZE, GA_GENERATIONS, GA_ELITE_SIZE
    global GA_TOURNAMENT_SIZE, GA_CROSSOVER_PROB, GA_MUTATION_PROB, GA_SEED, GA_MAX_NODES
    global USE_TWO_OPT

    parser = argparse.ArgumentParser(
        description="Fall 3 – Kombination Direkt + Hubs + Lastenräder (Farthest Insertion)"
    )
    parser.add_argument("--xlsx", default=XLSX_PATH, help="Pfad zur Excel-Datei")
    parser.add_argument("--out", default=OUTPUT_DIR, help="Ausgabeverzeichnis")
    parser.add_argument("--max_customers", type=int, default=MAX_CUSTOMERS_PER_DAY,
                        help="-1 = alle Kunden, sonst Begrenzung pro Tag")
    parser.add_argument("--fuel", type=float, default=FUEL_EUR_PER_L,
                        help="Kraftstoffpreis €/l")
    parser.add_argument("--max_bike_hubs", type=int, default=MAX_BIKE_HUBS,
                        help="max. Anzahl Lastenrad-Hubs")
    parser.add_argument("--max_bike_tours", type=int, default=MAX_BIKE_TOURS_PER_HUB,
                        help="max. Lastenradtouren pro Hub")

    parser.add_argument("--no_ga", action="store_true",
                    help="GA deaktivieren (nur Eröffnungsverfahren + ggf. 2-Opt)")
    parser.add_argument("--ga_obj", choices=["cost", "co2", "weighted"], default=GA_OBJECTIVE,
                    help="GA-Fitness/Zielfunktion (muss zur Auswertung passen)")
    parser.add_argument("--ga_co2_weight", type=float, default=GA_CO2_WEIGHT,
                    help="Gewicht für CO2 bei objective='weighted' (Euro + w*CO2_kg)")
    parser.add_argument("--ga_pop", type=int, default=GA_POP_SIZE, help="GA Population")
    parser.add_argument("--ga_gens", type=int, default=GA_GENERATIONS, help="GA Generationen")
    parser.add_argument("--ga_seed", type=int, default=GA_SEED, help="Random Seed für GA")
    parser.add_argument("--ga_max_nodes", type=int, default=GA_MAX_NODES,
                    help="Sicherheitsgrenze: max. Anzahl Knoten im GA")
    parser.add_argument("--no_two_opt", action="store_true",
                    help="2-Opt deaktivieren")


    args = parser.parse_args()

    XLSX_PATH = args.xlsx
    OUTPUT_DIR = args.out
    MAX_CUSTOMERS_PER_DAY = args.max_customers
    FUEL_EUR_PER_L = args.fuel
    MAX_BIKE_HUBS = args.max_bike_hubs
    MAX_BIKE_TOURS_PER_HUB = args.max_bike_tours
    USE_GA = not args.no_ga
    GA_OBJECTIVE = args.ga_obj
    GA_CO2_WEIGHT = args.ga_co2_weight
    GA_POP_SIZE = args.ga_pop
    GA_GENERATIONS = args.ga_gens
    GA_SEED = args.ga_seed
    GA_MAX_NODES = args.ga_max_nodes
    USE_TWO_OPT = not args.no_two_opt

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    xls = pd.ExcelFile(XLSX_PATH, engine="openpyxl")
    hubs_df = load_hubs(xls)
    scenario_groups = find_scenario_sheets(xls)

    all_results = []

    for group, sheets in scenario_groups.items():
        print(f"\n===== Szenario-Gruppe {group} (Fall 3 – Farthest Insertion) =====")
        gdir = os.path.join(OUTPUT_DIR, group)
        os.makedirs(gdir, exist_ok=True)

        rows = []
        for sheet in sheets:
            customers = pd.read_excel(xls, sheet_name=sheet, engine="openpyxl")
            res = run_day_case3_fi(sheet, customers, hubs_df, gdir)
            if res:
                rows.append(res)

        if not rows:
            print("Keine gültigen Tagesinstanzen in dieser Gruppe.")
            continue

        df_group = pd.DataFrame(rows)
        csv_path = os.path.join(gdir, f"{group}_FI_results.csv")
        df_group.to_csv(csv_path, index=False)

        print(df_group.to_string(index=False))
        print("CSV:", csv_path)
        print("Karten im Ordner:", gdir)

        all_results.extend(rows)

    if not all_results:
        print("Keine Szenarien gefunden oder verarbeitet.")


if __name__ == "__main__":
    main()
