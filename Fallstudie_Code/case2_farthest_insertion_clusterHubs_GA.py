
import math
import time
import os
import re
import argparse
from typing import List, Dict, Tuple

import pandas as pd
import folium


XLSX_PATH = "Daten_Knoten.xlsx"

# Depot-Koordinaten (Braunschweig)
DEPOT_LAT = 52.2640589
DEPOT_LON = 10.5401095

# Luftlinie -> Straße
DETOUR_FACTOR = 1.28

# Lieferfahrzeug
CAPACITY_VAN = 250              # Pakete pro Tour
SPEED_VAN_KMPH = 30.0           # km/h
FUEL_L_PER_100KM = 11.9         # l/100 km
CO2_G_PER_KM_VAN = 247.0        # g/km
DRIVER_COST_VAN_EUR_PER_H = 30  # €/h

# Lastenrad
CAPACITY_BIKE = 10                  # Pakete pro Tour
SPEED_BIKE_KMPH = 15.0              # km/h
DRIVER_COST_BIKE_EUR_PER_H = 25.0   # €/h
CO2_G_PER_KM_BIKE = 0.0             # g/km (vernachlässigt)

# Hubs
HUB_FIX_COST_EUR_PER_DAY = 100.0    # €/Hub/Tag

# Genetischer Algorithmus (GA) – Parameter
GA_POP_SIZE = 40              # Populationsgröße
GA_GENERATIONS = 80           # Anzahl Generationen
GA_ELITE_SIZE = 4             # Anzahl der Elite-Individuen
GA_TOURNAMENT_SIZE = 3        # Größe des Turniers bei Tournament Selection
GA_CROSSOVER_PROB = 0.9       # Wahrscheinlichkeit für Crossover
GA_MUTATION_PROB = 0.2        # Wahrscheinlichkeit für Mutation


# Sonstiges
FUEL_EUR_PER_L = 1.8
MAX_CUSTOMERS_PER_DAY = -1          # -1 = alle Kunden
OUTPUT_DIR = "case2_farthest_insertion_clustersHubs_GA_0.5km"

# Hubs, die näher als dieser Radius beieinander liegen,
# werden zu einem Cluster zusammengefasst (km).
HUB_CLUSTER_RADIUS_KM = 0.5



def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Luftlinienentfernung zweier GPS-Punkte in km (Haversine)."""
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
    """Erzeugt Distanzmatrix für alle Koordinaten."""
    n = len(coords)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = road_distance_km(coords[i], coords[j])
            D[i][j] = d
            D[j][i] = d
    return D



def best_insertion_position(route: List[int],
                            node: int,
                            D: List[List[float]]) -> Tuple[int, float]:
    """Beste Einfügeposition für node in route bezüglich Mehrdistanz."""
    best_pos = None
    best_inc = None
    for i in range(len(route) - 1):
        a = route[i]
        b = route[i + 1]
        inc = D[a][node] + D[node][b] - D[a][b]
        if best_inc is None or inc < best_inc:
            best_inc = inc
            best_pos = i + 1
    return best_pos, best_inc if best_inc is not None else 0.0


def farthest_insertion_vrp(demands: List[int],
                           D: List[List[float]],
                           capacity: int) -> List[List[int]]:

    n = len(demands) - 1
    remaining = set(range(1, n + 1))
    routes: List[List[int]] = []

    while remaining:
        # Startkunde: am weitesten vom Depot entfernt
        start = max(remaining, key=lambda i: D[0][i])
        route = [0, start, 0]
        load = demands[start]
        remaining.remove(start)

        # Einfügen weiterer Kunden, bis Kapazität ausgeschöpft ist
        while True:
            remaining_capacity = capacity - load
            candidates = [i for i in remaining if demands[i] <= remaining_capacity]
            if not candidates:
                break

            best_node = None
            best_pos = None
            best_metric = None  # (Entfernung vom Depot, -Mehrdistanz)

            for i in candidates:
                pos, inc = best_insertion_position(route, i, D)
                metric = (D[0][i], -inc)
                if best_metric is None or metric > best_metric:
                    best_metric = metric
                    best_node = i
                    best_pos = pos

            if best_node is None:
                break

            route.insert(best_pos, best_node)
            load += demands[best_node]
            remaining.remove(best_node)

        routes.append(route)

    return routes


def route_distance(route: List[int], D: List[List[float]]) -> float:
    """Gesamtdistanz einer Route."""
    dist = 0.0
    for i in range(len(route) - 1):
        dist += D[route[i]][route[i + 1]]
    return dist


def two_opt_route(route: List[int], D: List[List[float]]) -> List[int]:
    """2-Opt Verbesserung einer Route."""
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
    """Wendet 2-Opt auf alle Routen an."""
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
            # alte Route schließen
            current_route.append(0)
            routes.append(current_route)
            # neue Route starten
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


def tournament_select(population: List[List[int]],
                      fitness: List[float],
                      k: int) -> List[int]:

    import random
    best_idx = None
    for _ in range(k):
        i = random.randrange(len(population))
        if best_idx is None or fitness[i] < fitness[best_idx]:
            best_idx = i
    return population[best_idx][:]


def order_crossover(p1: List[int], p2: List[int]) -> Tuple[List[int], List[int]]:

    import random
    n = len(p1)
    if n < 2:
        return p1[:], p2[:]
    a, b = sorted(random.sample(range(n), 2))
    c1 = [None] * n
    c2 = [None] * n

    c1[a:b+1] = p1[a:b+1]
    c2[a:b+1] = p2[a:b+1]

    def fill(child, parent):
        pos = (b + 1) % n
        for x in parent[b+1:] + parent[:b+1]:
            if x not in child:
                child[pos] = x
                pos = (pos + 1) % n

    fill(c1, p2)
    fill(c2, p1)

    return c1, c2


def mutate_swap(perm: List[int]) -> None:

    import random
    if len(perm) < 2:
        return
    i, j = random.sample(range(len(perm)), 2)
    perm[i], perm[j] = perm[j], perm[i]


def ga_improve_vrp_cost(demands: List[int],
                        D: List[List[float]],
                        capacity: int,
                        init_routes: List[List[int]],
                        speed_kmph: float,
                        driver_cost_per_h: float,
                        fuel_l_per_100km: float = 0.0) -> List[List[int]]:

    import random

    base_perm = routes_to_perm(init_routes)
    if not base_perm:
        return init_routes

    # Startpopulation: eine Kopie der Basis + zufällige Permutationen
    population: List[List[int]] = [base_perm[:]]
    for _ in range(GA_POP_SIZE - 1):
        p = base_perm[:]
        random.shuffle(p)
        population.append(p)

    # Hauptschleife über die Generationen
    for _ in range(GA_GENERATIONS):
        fitness = [
            total_cost_from_perm(ind, demands, capacity, D,
                                 speed_kmph, driver_cost_per_h,
                                 fuel_l_per_100km)
            for ind in population
        ]

        # Elite beibehalten
        elite_indices = sorted(range(len(population)),
                               key=lambda i: fitness[i])[:GA_ELITE_SIZE]
        elites = [population[i][:] for i in elite_indices]

        new_pop: List[List[int]] = []
        new_pop.extend(elites)

        # Restliche Population durch Selektion + Crossover + Mutation erzeugen
        while len(new_pop) < GA_POP_SIZE:
            parent1 = tournament_select(population, fitness, GA_TOURNAMENT_SIZE)
            parent2 = tournament_select(population, fitness, GA_TOURNAMENT_SIZE)

            # Crossover
            if random.random() < GA_CROSSOVER_PROB:
                child1, child2 = order_crossover(parent1, parent2)
            else:
                child1, child2 = parent1[:], parent2[:]

            # Mutation
            if random.random() < GA_MUTATION_PROB:
                mutate_swap(child1)
            if random.random() < GA_MUTATION_PROB:
                mutate_swap(child2)

            new_pop.append(child1)
            if len(new_pop) < GA_POP_SIZE:
                new_pop.append(child2)

        population = new_pop

    # Beste Lösung der letzten Generation zurückgeben
    final_fitness = [
        total_cost_from_perm(ind, demands, capacity, D,
                             speed_kmph, driver_cost_per_h,
                             fuel_l_per_100km)
        for ind in population
    ]
    best_idx = min(range(len(population)), key=lambda i: final_fitness[i])
    best_perm = population[best_idx]
    return perm_to_routes(best_perm, demands, capacity)



# --------------------------------------------------
# Bewertung (Kosten / Zeit / CO2)
# --------------------------------------------------

def evaluate_van_routes(routes: List[List[int]],
                        D: List[List[float]]) -> Dict[str, float]:
    """Bewertet alle Lieferfahrzeugrouten."""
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
        "num_routes": len(routes),   # = Anzahl eingesetzter Fahrzeuge (je 1 Tour)
    }


def evaluate_bike_routes(routes_per_cluster: Dict[int, List[List[int]]],
                         D_per_cluster: Dict[int, List[List[float]]]) -> Dict[str, float]:

    km = 0.0
    hours = 0.0
    num_routes = 0

    for cid, routes in routes_per_cluster.items():
        D = D_per_cluster[cid]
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
        "num_routes": num_routes,  # = Anzahl Lastenrad-Touren (Fahrer können mehrere Touren haben)
    }



def load_hubs(xls: pd.ExcelFile) -> pd.DataFrame:
    """Liest die Hubs-Tabelle."""
    hubs = pd.read_excel(xls, sheet_name="Hubs", engine="openpyxl")
    hubs.columns = [c.strip().lower() for c in hubs.columns]
    return hubs


def find_scenario_sheets(xls: pd.ExcelFile) -> Dict[str, List[str]]:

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


def cluster_hubs(hubs: pd.DataFrame,
                 used_hubs: List[int],
                 radius_km: float) -> Tuple[List[List[int]], Dict[int, int]]:

    if not used_hubs:
        return [], {}

    hub_coords = {
        h_idx: (float(hubs.iloc[h_idx].lat), float(hubs.iloc[h_idx].lon))
        for h_idx in used_hubs
    }

    clusters: List[List[int]] = []
    hub_to_cluster: Dict[int, int] = {}
    unassigned = set(used_hubs)

    while unassigned:
        # Starte neuen Cluster mit einem "Zentrum"
        center = min(unassigned)
        unassigned.remove(center)
        cluster = [center]

        # Nehme alle Hubs auf, die in 1 km um irgendeinen Cluster-Hub liegen
        changed = True
        while changed:
            changed = False
            for h in list(unassigned):
                if any(
                    road_distance_km(hub_coords[h], hub_coords[c]) <= radius_km
                    for c in cluster
                ):
                    cluster.append(h)
                    unassigned.remove(h)
                    changed = True

        cluster.sort()
        cid = len(clusters)
        clusters.append(cluster)
        for h in cluster:
            hub_to_cluster[h] = cid

    return clusters, hub_to_cluster



def add_legend(m: folium.Map):
    html = """
    <div style="position: fixed; bottom: 50px; left: 50px; width: 230px;
                z-index:9999; font-size:14px; background:white; border:2px solid grey; padding:10px;">
      <b>Legende</b><br>
      <i style="background:red;width:10px;height:10px;float:left;margin-right:5px;"></i> Depot<br>
      <i style="background:blue;width:10px;height:10px;float:left;margin-right:5px;"></i> Cluster-Hub<br>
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
    clusters: List[List[int]],
    cluster_rep_hub: Dict[int, int],
    cluster_to_customers: Dict[int, List[int]],
    c_to_hub: Dict[int, int],
    van_routes: List[List[int]],
    van_coords: List[Tuple[float, float]],
    van_node_to_cluster: Dict[int, int],
    bike_routes_per_cluster: Dict[int, List[List[int]]],
    bike_coords_per_cluster: Dict[int, List[Tuple[float, float]]],
    out_path: str
):
    """Erzeugt die Folium-Karte für ein Tages-Szenario."""
    m = folium.Map(location=[DEPOT_LAT, DEPOT_LON],
                   zoom_start=12,
                   control_scale=True,
                   tiles="cartodbpositron")

    # Depot
    folium.Marker(
        [DEPOT_LAT, DEPOT_LON],
        popup="Depot",
        tooltip="Depot",
        icon=folium.Icon(color="red", icon="home")
    ).add_to(m)

    # Nachfrage pro Cluster-Hub
    cluster_demand: Dict[int, int] = {}
    for cid, cust_idx_list in cluster_to_customers.items():
        cluster_demand[cid] = int(customers.loc[cust_idx_list, "num_packages"].sum())

    # Cluster-Hubs anzeigen (nur Repräsentanten)
    for cid, hub_idx in cluster_rep_hub.items():
        hub_row = hubs.iloc[hub_idx]
        coord = (float(hub_row.lat), float(hub_row.lon))
        d_cl = cluster_demand.get(cid, 0)
        member_ids = [str(int(hubs.iloc[h].id_node)) for h in clusters[cid]]
        member_txt = ", ".join(member_ids)

        folium.CircleMarker(
            coord,
            radius=6,
            color="blue",
            fill=True,
            fill_opacity=0.9,
            tooltip=f"Cluster-Hub {cid} (Hub {int(hub_row.id_node)}) – Pakete: {d_cl}",
            popup=(f"Cluster-Hub {cid}<br>"
                   f"repräsentiert Hubs: {member_txt}<br>"
                   f"Hub-Koordinate: {hub_row.description}<br>"
                   f"Pakete (Tag): {d_cl}")
        ).add_to(m)

    # Kunden anzeigen
    for idx, row in customers.iterrows():
        coord = (float(row.lat), float(row.lon))
        orig_hub_idx = c_to_hub[idx]
        cid = -1
        # ClusterID des ursprünglichen Hubs finden
        for c_id, cluster in enumerate(clusters):
            if orig_hub_idx in cluster:
                cid = c_id
                break
        hub_idx_rep = cluster_rep_hub[cid]
        hub_row_rep = hubs.iloc[hub_idx_rep]

        folium.CircleMarker(
            coord,
            radius=2,
            color="green",
            fill=True,
            fill_opacity=0.9,
            tooltip=f"Kunde {int(row.id_house)} – Pakete: {int(row.num_packages)} – Cluster-Hub: {int(hub_row_rep.id_node)}",
            popup=(f"Kunde {int(row.id_house)}<br>"
                   f"Pakete: {int(row.num_packages)}<br>"
                   f"Cluster-Hub: {int(hub_row_rep.id_node)}")
        ).add_to(m)

    # Lieferfahrzeug-Routen (Depot -> Cluster-Hubs)
    for veh_id, r in enumerate(van_routes, start=1):
        coords = [van_coords[i] for i in r]
        cluster_nodes = [i for i in r if i != 0]

        node_demand: Dict[int, int] = {}
        total_load = 0
        for vn in cluster_nodes:
            cid = van_node_to_cluster[vn]
            delivered = cluster_demand.get(cid, 0)
            node_demand[vn] = delivered
            total_load += delivered

        remaining = total_load
        steps = [f"Start Depot: {remaining} Pakete"]
        for vn in cluster_nodes:
            cid = van_node_to_cluster[vn]
            hub_idx_rep = cluster_rep_hub[cid]
            hub_row = hubs.iloc[hub_idx_rep]
            delivered = node_demand[vn]
            remaining -= delivered
            hub_ids = [str(int(hubs.iloc[h].id_node)) for h in clusters[cid]]
            hub_label = ", ".join(hub_ids)
            steps.append(
                f"Cluster {cid} (Hubs: {hub_label}): liefert {delivered} → Rest {remaining}"
            )
        steps.append(f"Ende Depot: Rest {remaining}")
        steps_html = "<br>".join(steps)

        tooltip = f"Lieferfahrzeug {veh_id} – Startpakete: {total_load}"
        popup = folium.Popup(f"{tooltip}<br>{steps_html}", max_width=320)

        folium.PolyLine(
            coords,
            weight=3,
            color="#00008B",
            opacity=0.8,
            tooltip=tooltip,
            popup=popup
        ).add_to(m)

    # Lastenrad-Routen (nur von Cluster-Hubs zu Kunden)
    bike_counter = 1
    for cid, routes in bike_routes_per_cluster.items():
        hub_idx_rep = cluster_rep_hub[cid]
        hub_row = hubs.iloc[hub_idx_rep]
        coords_h = bike_coords_per_cluster[cid]
        cust_idx_list = cluster_to_customers[cid]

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
            steps = [f"Start Cluster-Hub {cid} (Hub {int(hub_row.id_node)}): {remaining} Pakete"]
            for node in cust_nodes:
                ci = cust_idx_list[node - 1]
                row_c = customers.loc[ci]
                demand_i = int(row_c["num_packages"])
                house_id = int(row_c["id_house"])
                remaining -= demand_i
                steps.append(f"Kunde {house_id}: liefert {demand_i} → Rest {remaining}")
            steps.append(f"Ende Cluster-Hub {cid}: Rest {remaining}")
            steps_html = "<br>".join(steps)

            tooltip = (f"Lastenrad {bike_id} (Cluster-Hub {cid}, Hub {int(hub_row.id_node)}) – "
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



def run_day_with_farthest_insertion(
    scenario_name: str,
    customers_df: pd.DataFrame,
    hubs_df: pd.DataFrame,
    out_dir: str
) -> Dict[str, float]:
    """Führt für ein Tages-Szenario den Fall 2 mit Farthest Insertion + Clustering aus."""
    df = customers_df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    # Kundenzahl begrenzen (falls gewünscht)
    if MAX_CUSTOMERS_PER_DAY > 0:
        df = df.head(MAX_CUSTOMERS_PER_DAY)

    # Sicherstellen, dass die Spalte num_packages existiert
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

    # Kunden den (noch ungeclusterten) Hubs zuordnen
    hub_to_customers_raw, c_to_hub = assign_customers_to_hubs(df, hubs_df)
    used_hubs = [h_idx for h_idx, rows in hub_to_customers_raw.items() if rows]
    if not used_hubs:
        return {}

    # Hubs zu Clustern zusammenfassen
    clusters, hub_to_cluster = cluster_hubs(hubs_df, used_hubs, HUB_CLUSTER_RADIUS_KM)

    # Kunden auf Cluster-Hubs abbilden (alle Hubs eines Clusters teilen sich einen Cluster-Hub)
    cluster_to_customers: Dict[int, List[int]] = {cid: [] for cid in range(len(clusters))}
    for h_idx, cust_idx_list in hub_to_customers_raw.items():
        if not cust_idx_list:
            continue
        cid = hub_to_cluster[h_idx]
        cluster_to_customers[cid].extend(cust_idx_list)

    # Repräsentativen Hub je Cluster wählen (hier: der Hub mit kleinster ID im Cluster)
    cluster_rep_hub: Dict[int, int] = {}
    for cid, hub_list in enumerate(clusters):
        rep = min(hub_list, key=lambda h: int(hubs_df.iloc[h].id_node))
        cluster_rep_hub[cid] = rep

    # Nachfrage je Cluster (für Fahrzeuge und Lastenräder)
    cluster_demand: Dict[int, int] = {}
    for cid, cust_idx_list in cluster_to_customers.items():
        cluster_demand[cid] = int(df.loc[cust_idx_list, "num_packages"].sum())

    # -------- VAN-Ebene: Depot -> Cluster-Hubs --------
    van_coords: List[Tuple[float, float]] = [(DEPOT_LAT, DEPOT_LON)]  # 0 = Depot
    van_demands: List[int] = [0]                                      # Nachfrage am Depot = 0
    van_node_to_cluster: Dict[int, int] = {}

    for v_idx, cid in enumerate(range(len(clusters)), start=1):
        hub_idx_rep = cluster_rep_hub[cid]
        hub_row = hubs_df.iloc[hub_idx_rep]
        van_coords.append((float(hub_row.lat), float(hub_row.lon)))
        van_demands.append(cluster_demand[cid])
        van_node_to_cluster[v_idx] = cid

    D_van = build_distance_matrix(van_coords)

    t0 = time.perf_counter()
    van_routes = farthest_insertion_vrp(van_demands, D_van, CAPACITY_VAN)
    van_routes = ga_improve_vrp_cost(
        van_demands,
        D_van,
        CAPACITY_VAN,
        van_routes,
        SPEED_VAN_KMPH,
        DRIVER_COST_VAN_EUR_PER_H,
        FUEL_L_PER_100KM,
    )
    t1 = time.perf_counter()
    runtime_van = t1 - t0

    van_eval = evaluate_van_routes(van_routes, D_van)

    # -------- BIKE-Ebene: Cluster-Hub -> Kunden --------
    bike_routes_per_cluster: Dict[int, List[List[int]]] = {}
    bike_coords_per_cluster: Dict[int, List[Tuple[float, float]]] = {}
    D_bike_per_cluster: Dict[int, List[List[float]]] = {}
    runtime_bikes = 0.0

    for cid, cust_idx_list in cluster_to_customers.items():
        if not cust_idx_list:
            continue

        hub_idx_rep = cluster_rep_hub[cid]
        hub_row = hubs_df.iloc[hub_idx_rep]

        coords = [(float(hub_row.lat), float(hub_row.lon))]  # Index 0 = Cluster-Hub
        demands = [0]

        for ci in cust_idx_list:
            row = df.loc[ci]
            coords.append((float(row.lat), float(row.lon)))
            demands.append(int(row["num_packages"]))

        D_bike = build_distance_matrix(coords)

        t0 = time.perf_counter()
        routes_bike = farthest_insertion_vrp(demands, D_bike, CAPACITY_BIKE)
        routes_bike = ga_improve_vrp_cost(
            demands,
            D_bike,
            CAPACITY_BIKE,
            routes_bike,
            SPEED_BIKE_KMPH,
            DRIVER_COST_BIKE_EUR_PER_H,
            0.0,  # Lastenrad: kein Kraftstoff
        )
        t1 = time.perf_counter()
        runtime_bikes += (t1 - t0)

        bike_routes_per_cluster[cid] = routes_bike
        bike_coords_per_cluster[cid] = coords
        D_bike_per_cluster[cid] = D_bike

    bike_eval = evaluate_bike_routes(bike_routes_per_cluster, D_bike_per_cluster)

    # -------- Kennzahlen / Zielfunktionen --------
    num_open_cluster_hubs = sum(1 for cid in range(len(clusters)) if cluster_demand[cid] > 0)
    hub_fix_cost = num_open_cluster_hubs * HUB_FIX_COST_EUR_PER_DAY

    total_cost = van_eval["cost_eur"] + bike_eval["cost_eur"] + hub_fix_cost
    total_co2 = van_eval["co2_kg"] + bike_eval["co2_kg"]

    objective_cost = total_cost
    objective_co2 = total_co2

    runtime_total = runtime_van + runtime_bikes

    # -------- Karte erzeugen --------
    map_path = os.path.join(out_dir, f"{scenario_name}_FI.html")
    build_map_for_day(
        scenario_name,
        df,
        hubs_df,
        clusters,
        cluster_rep_hub,
        cluster_to_customers,
        c_to_hub,
        van_routes,
        van_coords,
        van_node_to_cluster,
        bike_routes_per_cluster,
        bike_coords_per_cluster,
        map_path
    )

    return {
        "scenario": scenario_name,
        "customers": len(df),

        # Anzahl physisch genutzter Cluster-Hubs
        "open_hubs": num_open_cluster_hubs,

        # Anzahl Fahrzeuge / Lastenräder (Touren)
        "num_vans": van_eval["num_routes"],
        "num_bikes": bike_eval["num_routes"],

        # Arbeitszeit (h)
        "hours_vans": van_eval["hours"],
        "hours_bikes": bike_eval["hours"],

        # Strecken
        "van_km": van_eval["km"],
        "bike_km": bike_eval["km"],
        "total_km": van_eval["km"] + bike_eval["km"],

        # Kosten
        "cost_eur_vans": van_eval["cost_eur"],
        "cost_eur_bikes": bike_eval["cost_eur"],
        "cost_eur_hubs": hub_fix_cost,
        "cost_eur_total": total_cost,

        # Emissionen
        "co2_kg_vans": van_eval["co2_kg"],
        "co2_kg_total": total_co2,

        # Laufzeiten der Heuristiken
        "runtime_s": runtime_total,

        # Zielfunktionen
        "objective_cost": objective_cost,
        "objective_co2": objective_co2,

        # Kartenpfad
        "map_html": map_path,
    }


# --------------------------------------------------
# main(): Szenarien-Schleife
# --------------------------------------------------

def main():
    global XLSX_PATH, OUTPUT_DIR, MAX_CUSTOMERS_PER_DAY, FUEL_EUR_PER_L

    parser = argparse.ArgumentParser(
        description="Fall 2 – Farthest Insertion + 2-Opt mit Cluster-Hubs"
    )
    parser.add_argument("--xlsx", default=XLSX_PATH, help="Pfad zur Excel-Datei")
    parser.add_argument("--out", default=OUTPUT_DIR, help="Ausgabeverzeichnis")
    parser.add_argument("--max_customers", type=int, default=MAX_CUSTOMERS_PER_DAY,
                        help="-1 = alle Kunden, sonst Begrenzung pro Tag")
    parser.add_argument("--fuel", type=float, default=FUEL_EUR_PER_L,
                        help="Kraftstoffpreis €/l")

    args = parser.parse_args()

    XLSX_PATH = args.xlsx
    OUTPUT_DIR = args.out
    MAX_CUSTOMERS_PER_DAY = args.max_customers
    FUEL_EUR_PER_L = args.fuel

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    xls = pd.ExcelFile(XLSX_PATH, engine="openpyxl")
    hubs_df = load_hubs(xls)
    scenario_groups = find_scenario_sheets(xls)

    all_results = []

    for group, sheets in scenario_groups.items():
        print(f"\n===== Szenario-Gruppe {group} (Farthest Insertion) =====")
        gdir = os.path.join(OUTPUT_DIR, group)
        os.makedirs(gdir, exist_ok=True)

        rows = []
        for sheet in sheets:
            customers = pd.read_excel(xls, sheet_name=sheet, engine="openpyxl")
            res = run_day_with_farthest_insertion(sheet, customers, hubs_df, gdir)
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

