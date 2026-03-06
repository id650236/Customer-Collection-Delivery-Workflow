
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

# Sonstiges
FUEL_EUR_PER_L = 1.8
MAX_CUSTOMERS_PER_DAY = -1          # -1 = alle Kunden
OUTPUT_DIR = "case2_savings_ClusterHubs_TabuOnly_0.5km"

# Hubs, die näher als dieser Radius beieinander liegen,
# werden zu einem Cluster zusammengefasst (km).
HUB_CLUSTER_RADIUS_KM = 0.5


# --------------------------------------------------
# Geometrie / Distanz
# --------------------------------------------------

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


# --------------------------------------------------
# Savings-Heuristik (Eröffnungslösung)
# --------------------------------------------------

def route_distance(route: List[int], D: List[List[float]]) -> float:
    """Gesamtdistanz einer Route."""
    dist = 0.0
    for i in range(len(route) - 1):
        dist += D[route[i]][route[i + 1]]
    return dist


def solution_distance(routes: List[List[int]], D: List[List[float]]) -> float:
    """Gesamtdistanz aller Routen."""
    return sum(route_distance(r, D) for r in routes)


def savings_vrp(demands: List[int],
                D: List[List[float]],
                capacity: int) -> List[List[int]]:

    n = len(demands) - 1
    if n <= 0:
        return []

    # Startlösung: jede Kunde hat eigene Route [0, i, 0]
    routes: Dict[int, List[int]] = {i: [0, i, 0] for i in range(1, n + 1)}
    loads: Dict[int, int] = {i: demands[i] for i in range(1, n + 1)}
    cust_to_route: Dict[int, int] = {i: i for i in range(1, n + 1)}

    # Savings-Liste berechnen
    savings_list: List[Tuple[float, int, int]] = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            s = D[0][i] + D[0][j] - D[i][j]
            savings_list.append((s, i, j))

    # Absteigend sortieren (größtes Einsparpotential zuerst)
    savings_list.sort(reverse=True, key=lambda x: x[0])

    # Versuche, Routenpaare zu mergen
    for s, i, j in savings_list:
        ri = cust_to_route[i]
        rj = cust_to_route[j]
        if ri == rj:
            continue  # bereits in derselben Route

        route_i = routes[ri]
        route_j = routes[rj]
        new_load = loads[ri] + loads[rj]
        if new_load > capacity:
            continue  # Kapazität würde verletzt

        merged = None

        # Fall 1: i ist am Ende von Route_i, j am Anfang von Route_j
        if route_i[-2] == i and route_j[1] == j:
            merged = route_i[:-1] + route_j[1:]

        # Fall 2: j ist am Ende von Route_j, i am Anfang von Route_i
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



def compute_route_load(route: List[int], demands: List[int]) -> int:
    return sum(demands[n] for n in route if n != 0)


def compute_loads(routes: List[List[int]], demands: List[int]) -> List[int]:
    return [compute_route_load(r, demands) for r in routes]


def clone_routes(routes: List[List[int]]) -> List[List[int]]:
    return [r[:] for r in routes]


def solution_signature(routes: List[List[int]]) -> Tuple[Tuple[int, ...], ...]:
    return tuple(tuple(r) for r in routes)


def generate_neighbors_relocate(routes: List[List[int]],
                                demands: List[int],
                                capacity: int,
                                D: List[List[float]],
                                max_neighbors: int = 80):
    neighbors = []
    loads = compute_loads(routes, demands)
    num_routes = len(routes)

    for ri in range(num_routes):
        route_i = routes[ri]
        for pi in range(1, len(route_i) - 1):
            node = route_i[pi]
            demand_n = demands[node]

            for rj in range(num_routes):
                route_j = routes[rj]
                if ri == rj and len(route_i) <= 3:
                    continue

                for pj in range(1, len(route_j)):
                    if ri == rj and (pj == pi or pj == pi + 1):
                        continue

                    new_loads = loads[:]
                    if ri != rj:
                        new_loads[ri] -= demand_n
                        new_loads[rj] += demand_n
                        if new_loads[ri] > capacity or new_loads[rj] > capacity:
                            continue

                    new_routes = clone_routes(routes)
                    del new_routes[ri][pi]
                    if ri == rj and pj > pi:
                        pj -= 1
                    new_routes[rj].insert(pj, node)

                    move = (node, ri, rj)
                    neighbors.append((new_routes, move))

                    if len(neighbors) >= max_neighbors:
                        return neighbors

    return neighbors


def reactive_tabu_search_vrp(initial_routes: List[List[int]],
                             demands: List[int],
                             D: List[List[float]],
                             capacity: int,
                             max_iter: int = 200,
                             start_tabu_tenure: int = 10,
                             max_no_improve: int = 40):
    current = clone_routes(initial_routes)
    best = clone_routes(initial_routes)

    current_cost = solution_distance(current, D)
    best_cost = current_cost

    tabu: Dict[Tuple[int, int, int], int] = {}
    tenure = start_tabu_tenure

    visited: Dict[Tuple[Tuple[int, ...], ...], int] = {}
    visited[solution_signature(current)] = 0

    no_improve = 0

    for it in range(1, max_iter + 1):
        neighbors = generate_neighbors_relocate(current, demands, capacity, D)
        if not neighbors:
            break

        best_neighbor = None
        best_neighbor_cost = None
        best_neighbor_move = None

        for sol, move in neighbors:
            move_key = move
            if move_key in tabu and tabu[move_key] > it:
                cost = solution_distance(sol, D)
                if cost >= best_cost:
                    continue
            else:
                cost = solution_distance(sol, D)

            if (best_neighbor is None) or (cost < best_neighbor_cost):
                best_neighbor = sol
                best_neighbor_cost = cost
                best_neighbor_move = move_key

        if best_neighbor is None:
            break

        current = best_neighbor
        current_cost = best_neighbor_cost

        if best_neighbor_move is not None:
            tabu[best_neighbor_move] = it + tenure

        if current_cost + 1e-9 < best_cost:
            best = clone_routes(current)
            best_cost = current_cost
            no_improve = 0
        else:
            no_improve += 1

        sig = solution_signature(current)
        if sig in visited:
            tenure = min(tenure + 1, 50)
        else:
            visited[sig] = it

        if no_improve > max_no_improve:
            tenure = max(5, tenure - 1)
            no_improve = 0

    return best, best_cost



def evaluate_van_routes(routes: List[List[int]],
                        D: List[List[float]]) -> Dict[str, float]:
    km = solution_distance(routes, D)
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


def evaluate_bike_routes(routes_per_cluster: Dict[int, List[List[int]]],
                         D_per_cluster: Dict[int, List[List[float]]]) -> Dict[str, float]:
    km = 0.0
    hours = 0.0
    num_routes = 0

    for cid, routes in routes_per_cluster.items():
        D = D_per_cluster[cid]
        dist_cluster = solution_distance(routes, D)
        km += dist_cluster
        hours += dist_cluster / SPEED_BIKE_KMPH
        num_routes += len(routes)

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
        center = min(unassigned)
        unassigned.remove(center)
        cluster = [center]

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

    cluster_demand: Dict[int, int] = {}
    for cid, cust_idx_list in cluster_to_customers.items():
        cluster_demand[cid] = int(customers.loc[cust_idx_list, "num_packages"].sum())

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

    for idx, row in customers.iterrows():
        coord = (float(row.lat), float(row.lon))
        orig_hub_idx = c_to_hub[idx]
        cid = -1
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



def run_day_with_savings_tabu(
    scenario_name: str,
    customers_df: pd.DataFrame,
    hubs_df: pd.DataFrame,
    out_dir: str
) -> Dict[str, float]:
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

    hub_to_customers_raw, c_to_hub = assign_customers_to_hubs(df, hubs_df)
    used_hubs = [h_idx for h_idx, rows in hub_to_customers_raw.items() if rows]
    if not used_hubs:
        return {}

    clusters, hub_to_cluster = cluster_hubs(hubs_df, used_hubs, HUB_CLUSTER_RADIUS_KM)

    cluster_to_customers: Dict[int, List[int]] = {cid: [] for cid in range(len(clusters))}
    for h_idx, cust_idx_list in hub_to_customers_raw.items():
        if not cust_idx_list:
            continue
        cid = hub_to_cluster[h_idx]
        cluster_to_customers[cid].extend(cust_idx_list)

    cluster_rep_hub: Dict[int, int] = {}
    for cid, hub_list in enumerate(clusters):
        rep = min(hub_list, key=lambda h: int(hubs_df.iloc[h].id_node))
        cluster_rep_hub[cid] = rep

    cluster_demand: Dict[int, int] = {}
    for cid, cust_idx_list in cluster_to_customers.items():
        cluster_demand[cid] = int(df.loc[cust_idx_list, "num_packages"].sum())

    # VAN-Ebene
    van_coords: List[Tuple[float, float]] = [(DEPOT_LAT, DEPOT_LON)]
    van_demands: List[int] = [0]
    van_node_to_cluster: Dict[int, int] = {}

    for v_idx, cid in enumerate(range(len(clusters)), start=1):
        hub_idx_rep = cluster_rep_hub[cid]
        hub_row = hubs_df.iloc[hub_idx_rep]
        van_coords.append((float(hub_row.lat), float(hub_row.lon)))
        van_demands.append(cluster_demand[cid])
        van_node_to_cluster[v_idx] = cid

    D_van = build_distance_matrix(van_coords)

    t0 = time.perf_counter()
    van_routes_init = savings_vrp(van_demands, D_van, CAPACITY_VAN)
    van_routes, _ = reactive_tabu_search_vrp(
        van_routes_init, van_demands, D_van, CAPACITY_VAN
    )
    t1 = time.perf_counter()
    runtime_van = t1 - t0

    van_eval = evaluate_van_routes(van_routes, D_van)

    # BIKE-Ebene
    bike_routes_per_cluster: Dict[int, List[List[int]]] = {}
    bike_coords_per_cluster: Dict[int, List[Tuple[float, float]]] = {}
    D_bike_per_cluster: Dict[int, List[List[float]]] = {}
    runtime_bikes = 0.0

    for cid, cust_idx_list in cluster_to_customers.items():
        if not cust_idx_list:
            continue

        hub_idx_rep = cluster_rep_hub[cid]
        hub_row = hubs_df.iloc[hub_idx_rep]

        coords = [(float(hub_row.lat), float(hub_row.lon))]
        demands = [0]

        for ci in cust_idx_list:
            row = df.loc[ci]
            coords.append((float(row.lat), float(row.lon)))
            demands.append(int(row["num_packages"]))

        D_bike = build_distance_matrix(coords)

        t0 = time.perf_counter()
        routes_bike_init = savings_vrp(demands, D_bike, CAPACITY_BIKE)
        routes_bike, _ = reactive_tabu_search_vrp(
            routes_bike_init, demands, D_bike, CAPACITY_BIKE,
            max_iter=150
        )
        t1 = time.perf_counter()
        runtime_bikes += (t1 - t0)

        bike_routes_per_cluster[cid] = routes_bike
        bike_coords_per_cluster[cid] = coords
        D_bike_per_cluster[cid] = D_bike

    bike_eval = evaluate_bike_routes(bike_routes_per_cluster, D_bike_per_cluster)

    num_open_cluster_hubs = sum(1 for cid in range(len(clusters)) if cluster_demand[cid] > 0)
    hub_fix_cost = num_open_cluster_hubs * HUB_FIX_COST_EUR_PER_DAY

    total_cost = van_eval["cost_eur"] + bike_eval["cost_eur"] + hub_fix_cost
    total_co2 = van_eval["co2_kg"] + bike_eval["co2_kg"]

    objective_cost = total_cost
    objective_co2 = total_co2

    runtime_total = runtime_van + runtime_bikes

    map_path = os.path.join(out_dir, f"{scenario_name}_Savings_Tabu.html")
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
        "open_hubs": num_open_cluster_hubs,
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


# --------------------------------------------------
# main(): Szenarien-Schleife
# --------------------------------------------------

def main():
    global XLSX_PATH, OUTPUT_DIR, MAX_CUSTOMERS_PER_DAY, FUEL_EUR_PER_L

    parser = argparse.ArgumentParser(
        description="Fall 2 – Savings + Reactive Tabu Search mit Cluster-Hubs"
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
        print(f"\n===== Szenario-Gruppe {group} (Savings + Tabu) =====")
        gdir = os.path.join(OUTPUT_DIR, group)
        os.makedirs(gdir, exist_ok=True)

        rows = []
        for sheet in sheets:
            customers = pd.read_excel(xls, sheet_name=sheet, engine="openpyxl")
            res = run_day_with_savings_tabu(sheet, customers, hubs_df, gdir)
            if res:
                rows.append(res)

        if not rows:
            print("Keine gültigen Tagesinstanzen in dieser Gruppe.")
            continue

        df_group = pd.DataFrame(rows)
        csv_path = os.path.join(gdir, f"{group}_Savings_Tabu_results.csv")
        df_group.to_csv(csv_path, index=False)

        print(df_group.to_string(index=False))
        print("CSV:", csv_path)
        print("Karten im Ordner:", gdir)

        all_results.extend(rows)

    if not all_results:
        print("Keine Szenarien gefunden oder verarbeitet.")


if __name__ == "__main__":
    main()
