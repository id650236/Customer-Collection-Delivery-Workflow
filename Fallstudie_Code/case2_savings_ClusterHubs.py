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
CAPACITY_VAN = 250
SPEED_VAN_KMPH = 30.0
FUEL_L_PER_100KM = 11.9
CO2_G_PER_KM_VAN = 247.0
DRIVER_COST_VAN_EUR_PER_H = 30
CAPACITY_BIKE = 10
SPEED_BIKE_KMPH = 15.0
DRIVER_COST_BIKE_EUR_PER_H = 25.0
CO2_G_PER_KM_BIKE = 0.0
HUB_FIX_COST_EUR_PER_DAY = 100.0
FUEL_EUR_PER_L = 1.8
MAX_CUSTOMERS_PER_DAY = -1
OUTPUT_DIR = "case2_savings_ClusterHubs_1km"
HUB_CLUSTER_RADIUS_KM = 1
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    return DETOUR_FACTOR * haversine_km(a[0], a[1], b[0], b[1])
def build_distance_matrix(coords: List[Tuple[float, float]]) -> List[List[float]]:
    dist = 0.0
    for i in range(len(route) - 1):
        dist += D[route[i]][route[i + 1]]
    return dist
def two_opt_route(route: List[int], D: List[List[float]]) -> List[int]:
    return [two_opt_route(r, D) for r in routes]
def savings_vrp(demands: List[int],
                D: List[List[float]],
                capacity: int) -> List[List[int]]:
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
def evaluate_van_routes(routes: List[List[int]],
                        D: List[List[float]]) -> Dict[str, float]:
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
        "num_routes": num_routes,
    }
def load_hubs(xls: pd.ExcelFile) -> pd.DataFrame:
    Sucht Szenario-Blätter S1_1..S1_5, S2_1..S2_5, S3_1..S3_5.
    Rückgabe: {"S1": [...], "S2": [...], "S3": [...]}
    Ordnet jeden Kunden seinem nächsten Hub zu (vor dem Clustering).
    Rückgabe:
      hub_to_customers: HubIndex -> Liste von Kunden-Indizes
      c_to_hub: KundenIndex -> HubIndex
    Bildet Cluster von Hubs: alle Hubs, die innerhalb radius_km zueinander liegen,
    werden zu einem Cluster-Hub zusammengefasst.
    Rückgabe:
      clusters: Liste von Listen mit Hub-Indizes
      hub_to_cluster: HubIndex -> ClusterID
    <div style="position: fixed; bottom: 50px; left: 50px; width: 230px;
                z-index:9999; font-size:14px; background:white; border:2px solid grey; padding:10px;">
      <b>Legende</b><br>
      <i style="background:red;width:10px;height:10px;float:left;margin-right:5px;"></i> Depot<br>
      <i style="background:blue;width:10px;height:10px;float:left;margin-right:5px;"></i> Cluster-Hub<br>
      <i style="background:green;width:10px;height:10px;float:left;margin-right:5px;"></i> Kunde<br>
      <i style="background:
      <i style="background:orange;width:20px;height:3px;float:left;margin:5px 5px 0 0;"></i> Lastenrad-Route
    </div>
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
def run_day_with_savings(
    scenario_name: str,
    customers_df: pd.DataFrame,
    hubs_df: pd.DataFrame,
    out_dir: str
) -> Dict[str, float]: