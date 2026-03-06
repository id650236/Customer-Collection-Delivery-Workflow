"""
Fallstudie WS 2025/26 – Fall 2: Hubs + Lastenräder
Eröffnungsverfahren: Farthest Insertion + 2-Opt-Verbesserung (lokale Nachbarschaftssuche)

Dieses Skript:
- liest 'Daten_Knoten (1).xlsx'
- ordnet alle Kunden dem jeweils nächstgelegenen Hub zu
- plant Touren:
    * Lieferfahrzeuge: Depot -> mehrere Hubs -> Depot (VRP)
    * Lastenräder: Hub -> Kunden -> Hub (VRP)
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

# -----------------------------
# Globale Parameter (aus PDF)
# -----------------------------

XLSX_PATH = "Daten_Knoten.xlsx"

# Depot-Koordinaten
DEPOT_LAT = 52.2640589
DEPOT_LON = 10.5401095

# Umwegfaktor: Luftlinie -> reale Straßenentfernung
DETOUR_FACTOR = 1.28

# Lieferfahrzeug
CAPACITY_VAN = 250                 # Pakete
SPEED_VAN_KMPH = 30.0              # km/h
FUEL_L_PER_100KM = 11.9            # l/100km
CO2_G_PER_KM_VAN = 247.0           # g/km
DRIVER_COST_VAN_EUR_PER_H = 30.0   # €/h

# Lastenrad
CAPACITY_BIKE = 10                 # Pakete
SPEED_BIKE_KMPH = 15.0             # km/h
DRIVER_COST_BIKE_EUR_PER_H = 25.0  # €/h
CO2_G_PER_KM_BIKE = 0.0            # g/km (angenommen vernachlässigbar)

# Hubs
HUB_FIX_COST_EUR_PER_DAY = 100.0   # €/Hub/Tag

# Sonstiges
FUEL_EUR_PER_L = 1.8               # Annahme: Kraftstoffpreis
MAX_CUSTOMERS_PER_DAY = -1         # -1 = alle, sonst Begrenzung (z.B. für Tests)
OUTPUT_DIR = "case2_farthest_insertion"


# --------------------------------------------------
# Hilfsfunktionen: Geometrie / Distanz / Haversine
# --------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Berechnet die Luftlinienentfernung zweier GPS-Punkte in Kilometern
    mittels Haversine-Formel.
    """
    R = 6371.0  # Erdradius in km
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def road_distance_km(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """
    Reale Straßenentfernung als Luftlinie * Umwegfaktor.
    a und b sind (lat, lon)-Paare.
    """
    return DETOUR_FACTOR * haversine_km(a[0], a[1], b[0], b[1])


def build_distance_matrix(coords: List[Tuple[float, float]]) -> List[List[float]]:
    """
    Erzeugt eine symmetrische Distanzmatrix D[i][j] für eine Liste von Koordinaten.
    """
    n = len(coords)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            d = road_distance_km(coords[i], coords[j])
            D[i][j] = d
            D[j][i] = d
    return D


# --------------------------------------------------
# VRP-Heuristiken: Farthest Insertion + 2-Opt
# --------------------------------------------------

def farthest_insertion_vrp(demands: List[int], D: List[List[float]], capacity: int) -> List[List[int]]:
    """
    Farthest-Insertion-Heuristik für das Capacitated Vehicle Routing Problem (CVRP).

    demands: Liste der Nachfragen, Index 0 = Depot (0 Nachfrage)
    D: Distanzmatrix
    capacity: Kapazität des Fahrzeugs

    Rückgabe: Liste von Routen, jede Route ist eine Liste von Knotenindizes,
              beginnt und endet mit 0 (Depot/Hub).
    """
    # Setze alle Kunden (1..n) zunächst als "unrouted"
    unrouted = set(range(1, len(demands)))
    routes: List[List[int]] = []
    loads: List[int] = []

    while unrouted:
        # 1) Starte neue Route mit dem vom Depot am weitesten entfernten Knoten
        farthest = max(unrouted, key=lambda i: D[0][i])
        unrouted.remove(farthest)
        routes.append([0, farthest, 0])
        loads.append(demands[farthest])

        # 2) Füge iterativ weitere Kunden in diese und bereits existierende Routen ein
        improved = True
        while improved and unrouted:
            improved = False
            best_delta = None
            best_choice = None  # (node, route_index, insert_pos)

            # Um Laufzeit im Worst Case etwas zu begrenzen, könnte man hier sampeln.
            candidates = list(unrouted)

            for i in candidates:
                for r_idx, r in enumerate(routes):
                    # Kapazitätsprüfung
                    if loads[r_idx] + demands[i] > capacity:
                        continue

                    best_pos_for_i = None
                    best_inc_for_i = None

                    # Probiere alle Einfügepositionen zwischen den Knoten r[pos-1] und r[pos]
                    for pos in range(1, len(r)):
                        a = r[pos - 1]
                        b = r[pos]
                        inc = D[a][i] + D[i][b] - D[a][b]  # Mehrdistanz durch Einfügen von i

                        if best_inc_for_i is None or inc < best_inc_for_i:
                            best_inc_for_i = inc
                            best_pos_for_i = pos

                    if best_inc_for_i is not None:
                        if best_delta is None or best_inc_for_i < best_delta:
                            best_delta = best_inc_for_i
                            best_choice = (i, r_idx, best_pos_for_i)

            # Falls wir einen passenden Kunden gefunden haben, füge ihn in die Route ein
            if best_choice is not None:
                i, r_idx, pos = best_choice
                routes[r_idx].insert(pos, i)
                loads[r_idx] += demands[i]
                unrouted.remove(i)
                improved = True

    return routes


def route_distance(route: List[int], D: List[List[float]]) -> float:
    """
    Gesamtdistanz einer Route anhand der Distanzmatrix.
    """
    dist = 0.0
    for i in range(len(route) - 1):
        dist += D[route[i]][route[i + 1]]
    return dist


def two_opt_route(route: List[int], D: List[List[float]]) -> List[int]:
    """
    2-Opt-Verbesserung für eine einzelne Route.
    Kantenpaare werden vertauscht, wenn dies die Distanz reduziert.
    """
    best = route
    improved = True

    while improved:
        improved = False
        best_dist = route_distance(best, D)

        # i und j sind die Schnittpunkte der 2-Opt-Operation (innerhalb der Route)
        for i in range(1, len(best) - 2):
            for j in range(i + 1, len(best) - 1):
                # neue Route: Segment [i:j] wird umgedreht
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
    """
    Wendet 2-Opt auf jede Route separat an.
    """
    return [two_opt_route(r, D) for r in routes]


# --------------------------------------------------
# Auswertung: Kosten, Zeit, CO2
# --------------------------------------------------

def evaluate_van_routes(routes: List[List[int]], D: List[List[float]]) -> Dict[str, float]:
    """
    Bewertet alle Lieferfahrzeug-Routen:
    - Gesamtstrecke
    - Gesamtfahrzeit (Summe aller Fahrer-Stunden)
    - Kraftstoffkosten + Fahrerkosten
    - CO2
    - Anzahl Fahrzeuge (Routen)
    """
    total_km = sum(route_distance(r, D) for r in routes)
    total_hours = total_km / SPEED_VAN_KMPH

    fuel_l = total_km * (FUEL_L_PER_100KM / 100.0)
    fuel_cost = fuel_l * FUEL_EUR_PER_L

    driver_cost = total_hours * DRIVER_COST_VAN_EUR_PER_H
    total_cost = fuel_cost + driver_cost

    co2_kg = (CO2_G_PER_KM_VAN * total_km) / 1000.0

    return {
        "km": total_km,
        "hours": total_hours,
        "fuel_l": fuel_l,
        "fuel_cost_eur": fuel_cost,
        "driver_cost_eur": driver_cost,
        "cost_eur": total_cost,
        "co2_kg": co2_kg,
        "num_routes": len(routes),
    }



def evaluate_bike_routes(routes_per_hub: Dict[int, List[List[int]]],
                         D_per_hub: Dict[int, List[List[float]]]) -> Dict[str, float]:
    """
    Bewertet alle Lastenrad-Routen über alle Hubs:
    - Gesamtstrecke
    - Gesamtfahrzeit (Summe aller Fahrer-Stunden)
    - Fahrerkosten
    - (optional CO2, hier 0)
    - Anzahl Lastenräder (Routen)
    """
    total_km = 0.0
    total_hours = 0.0
    num_routes = 0

    for hub_idx, routes in routes_per_hub.items():
        D = D_per_hub[hub_idx]
        for r in routes:
            d = route_distance(r, D)
            total_km += d
            total_hours += d / SPEED_BIKE_KMPH
            num_routes += 1

    driver_cost = total_hours * DRIVER_COST_BIKE_EUR_PER_H
    total_cost = driver_cost
    co2_kg = (CO2_G_PER_KM_BIKE * total_km) / 1000.0

    return {
        "km": total_km,
        "hours": total_hours,
        "cost_eur": total_cost,
        "co2_kg": co2_kg,
        "num_routes": num_routes,
    }



# --------------------------------------------------
# Daten: Hubs einlesen, Szenarien, Zuordnung Kunde->Hub
# --------------------------------------------------

def load_hubs(xls: pd.ExcelFile) -> pd.DataFrame:
    """
    Lädt die Hubs-Tabelle (id_node, lat, lon, description).
    """
    hubs = pd.read_excel(xls, sheet_name="Hubs", engine="openpyxl")
    hubs.columns = [c.strip().lower() for c in hubs.columns]
    return hubs


def find_scenario_sheets(xls: pd.ExcelFile) -> Dict[str, List[str]]:
    """
    Findet alle Szenario-Blätter (S1_1..S1_5, S2_1..S2_5, S3_1..S3_5).

    Rückgabe: dict wie {"S1": ["S1_1", ..., "S1_5"], "S2": [...], ...}
    (maximal 5 pro Gruppe, nach Tag sortiert)
    """
    groups: Dict[str, List[Tuple[int, str]]] = {}
    for name in xls.sheet_names:
        m = re.match(r"^(S[123])[_-]?(\d+)$", name.strip())
        if not m:
            continue
        g = m.group(1)
        day = int(m.group(2))
        groups.setdefault(g, []).append((day, name))

    result: Dict[str, List[str]] = {}
    for g, lst in groups.items():
        ordered = [n for _, n in sorted(lst)]
        if len(ordered) >= 5:
            result[g] = ordered[:5]  # nur die ersten 5 Tage
    return result


def assign_customers_to_hubs(customers: pd.DataFrame,
                             hubs: pd.DataFrame) -> Tuple[Dict[int, List[int]], Dict[int, int]]:
    """
    Ordnet jeden Kunden dem nächstgelegenen Hub zu.

    Rückgabe:
    - mapping: hub_index -> Liste von Zeilenindizes in customers
    - customer_to_hub: kunden_index -> hub_index
    """
    hub_coords = [(float(row.lat), float(row.lon)) for _, row in hubs.iterrows()]
    mapping: Dict[int, List[int]] = {i: [] for i in range(len(hub_coords))}
    customer_to_hub: Dict[int, int] = {}

    for idx, row in customers.iterrows():
        c_coord = (float(row.lat), float(row.lon))
        # Finde den Hub mit minimaler Distanz
        best_hub = None
        best_dist = None
        for h_idx, h_coord in enumerate(hub_coords):
            d = road_distance_km(c_coord, h_coord)
            if best_dist is None or d < best_dist:
                best_dist = d
                best_hub = h_idx
        mapping[best_hub].append(idx)
        customer_to_hub[idx] = best_hub

    return mapping, customer_to_hub


# --------------------------------------------------
# Visualisierung mit Folium (Karte + Legende)
# --------------------------------------------------

def add_legend(m: folium.Map):
    """
    Fügt der Folium-Karte eine einfache Legende hinzu.
    """
    legend_html = """
    <div style="
        position: fixed; 
        bottom: 50px; left: 50px; width: 220px; 
        z-index:9999; font-size:14px;
        background-color: white;
        border:2px solid grey;
        padding: 10px;">
      <b>Legende</b><br>
      <i style="background:red;width:10px;height:10px;float:left;margin-right:5px;"></i> Depot<br>
      <i style="background:green;width:10px;height:10px;float:left;margin-right:5px;"></i> Hub<br>
      <i style="background:red;width:10px;height:10px;float:left;margin-right:5px;"></i> Kunde<br>
      <i style="background:grey;width:20px;height:3px;float:left;margin:5px 5px 0 0;"></i> Lieferfahrzeug-Route<br>
      <i style="background:blue;width:20px;height:3px;float:left;margin:5px 5px 0 0;"></i> Lastenrad-Route
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))


def build_map_for_day(
    scenario_name: str,
    customers: pd.DataFrame,
    hubs: pd.DataFrame,
    hub_to_customers: Dict[int, List[int]],
    customer_to_hub: Dict[int, int],
    van_routes: List[List[int]],
    van_coords: List[Tuple[float, float]],
    van_node_to_hub_index: Dict[int, int],
    bike_routes_per_hub: Dict[int, List[List[int]]],
    bike_coords_per_hub: Dict[int, List[Tuple[float, float]]],
    output_path: str
):

    """
    Erzeugt eine Folium-Karte für ein Szenario (ein Tag).
    """
    m = folium.Map(location=[DEPOT_LAT, DEPOT_LON], zoom_start=12, control_scale=True,
                   tiles="cartodbpositron")

    # Depot
    folium.Marker(
        location=[DEPOT_LAT, DEPOT_LON],
        popup="Depot",
        tooltip="Depot",
        icon=folium.Icon(color="red", icon="home")
    ).add_to(m)

    # Hubs
    # Wir merken uns zusätzlich die Anzahl Pakete pro Hub
    hub_demands = {}
    for h_idx, rows in hub_to_customers.items():
        demand = int(customers.loc[rows, "num_packages"].sum())
        hub_demands[h_idx] = demand

    for h_idx, row in hubs.iterrows():
        coord = (float(row.lat), float(row.lon))
        d_hub = hub_demands.get(h_idx, 0)
        folium.CircleMarker(
            location=coord,
            radius=5,
            color="green",
            fill=True,
            fill_opacity=0.9,
            tooltip=f"Hub {row.id_node} ({row.description}) – Pakete: {d_hub}",
            popup=f"Hub {row.id_node}<br>{row.description}<br>Pakete (Tag): {d_hub}"
        ).add_to(m)

    # Kunden
    for idx, row in customers.iterrows():
        coord = (float(row.lat), float(row.lon))
        hub_idx = customer_to_hub[idx]
        hub_row = hubs.iloc[hub_idx]
        folium.CircleMarker(
            location=coord,
            radius=2,
            color="red",
            fill=True,
            fill_opacity=0.9,
            tooltip=f"Kunde {int(row.id_house)} – Pakete: {int(row.num_packages)} – Hub: {hub_row.id_node}",
            popup=f"Kunde {int(row.id_house)}<br>Pakete: {int(row.num_packages)}<br>Hub: {hub_row.id_node}"
        ).add_to(m)

    # Fahrzeugrouten (Depot -> Hubs)
    for veh_id, r in enumerate(van_routes, start=1):
        coords = [van_coords[i] for i in r]
        hub_nodes = [i for i in r if i != 0]

        # Pakete pro Hub-Knoten in dieser Route
        node_demand = {}
        total_load = 0
        for vn in hub_nodes:
            hub_idx = van_node_to_hub_index[vn]
            delivered = hub_demands.get(hub_idx, 0)
            node_demand[vn] = delivered
            total_load += delivered

        # Verlauf der verbleibenden Pakete
        remaining = total_load
        steps = [f"Start Depot: {remaining} Pakete"]
        for vn in hub_nodes:
            hub_idx = van_node_to_hub_index[vn]
            hub_row = hubs.iloc[hub_idx]
            delivered = node_demand[vn]
            remaining -= delivered
            steps.append(f"Hub {hub_row.id_node}: liefert {delivered} → Rest {remaining}")
        steps.append(f"Ende Depot: Rest {remaining}")

        steps_html = "<br>".join(steps)
        tooltip = f"Lieferfahrzeug {veh_id} – Startpakete: {total_load}"
        popup = folium.Popup(f"{tooltip}<br>{steps_html}", max_width=320)

        folium.PolyLine(
            locations=coords,
            weight=3,
            color="grey",
            opacity=0.8,
            tooltip=tooltip,
            popup=popup
        ).add_to(m)

    # Lastenrad-Routen (Hub -> Kunden)
    bike_counter = 1  # globale Lastenradnummer über alle Hubs

    for h_idx, routes in bike_routes_per_hub.items():
        hub_row = hubs.iloc[h_idx]
        base_name = f"Lastenrad-Hub {hub_row.id_node}"
        coords_h = bike_coords_per_hub[h_idx]
        cust_idx_list = hub_to_customers[h_idx]

        for r in routes:
            bike_id = bike_counter
            bike_counter += 1

            coords = [coords_h[i] for i in r]
            cust_nodes = [i for i in r if i != 0]

            # Gesamtpakete und Verlauf
            total_load = 0
            node_info = []  # (house_id, demand, remaining)

            # zuerst Gesamtladung bestimmen
            for node in cust_nodes:
                df_idx = cust_idx_list[node - 1]
                demand_i = int(customers.loc[df_idx, "num_packages"])
                total_load += demand_i

            remaining = total_load
            steps = [f"Start Hub {hub_row.id_node}: {remaining} Pakete"]

            for node in cust_nodes:
                df_idx = cust_idx_list[node - 1]
                row_c = customers.loc[df_idx]
                demand_i = int(row_c["num_packages"])
                house_id = int(row_c["id_house"])
                remaining -= demand_i
                steps.append(f"Kunde {house_id}: liefert {demand_i} → Rest {remaining}")

            steps.append(f"Ende Hub {hub_row.id_node}: Rest {remaining}")
            steps_html = "<br>".join(steps)

            tooltip = f"Lastenrad {bike_id} (Hub {hub_row.id_node}) – Kunden: {len(cust_nodes)} – Startpakete: {total_load}"
            popup = folium.Popup(f"{tooltip}<br>{steps_html}", max_width=320)

            folium.PolyLine(
                locations=coords,
                weight=2,
                color="blue",
                opacity=0.8,
                tooltip=tooltip,
                popup=popup
            ).add_to(m)

    add_legend(m)
    m.save(output_path)


# --------------------------------------------------
# Hauptlogik pro Szenario / Tag
# --------------------------------------------------

def run_day_with_farthest_insertion(
    scenario_name: str,
    customers_df: pd.DataFrame,
    hubs_df: pd.DataFrame,
    out_dir: str
) -> Dict[str, float]:
    """
    Führt für ein Szenario  das zweistufige Tourenplanungsmodell aus
    (Lieferfahrzeuge + Lastenräder) mit Farthest Insertion + 2-Opt.
    """
    df = customers_df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    if MAX_CUSTOMERS_PER_DAY > 0:
        df = df.head(MAX_CUSTOMERS_PER_DAY)

    # Kunden -> Hubs zuordnen
    hub_to_customers, customer_to_hub = assign_customers_to_hubs(df, hubs_df)

    # VAN-Ebene: Depot + Hubs mit Nachfrage > 0
    used_hubs = [h_idx for h_idx, rows in hub_to_customers.items() if len(rows) > 0]
    if not used_hubs:
        # keine Nachfrage in diesem Szenario
        return {}

    van_coords = [(DEPOT_LAT, DEPOT_LON)]  # Index 0 = Depot
    van_demands = [0]  # Nachfrage am Depot = 0

    # Mapping: van_node_index -> hub_index
    van_node_to_hub_index = {}

    for v_idx, h_idx in enumerate(used_hubs, start=1):
        hub_row = hubs_df.iloc[h_idx]
        van_coords.append((float(hub_row.lat), float(hub_row.lon)))
        demand = int(df.loc[hub_to_customers[h_idx], "num_packages"].sum())
        van_demands.append(demand)
        van_node_to_hub_index[v_idx] = h_idx

    D_van = build_distance_matrix(van_coords)

    # Farthest Insertion + 2-Opt auf VAN-Ebene
    t0 = time.perf_counter()
    van_routes = farthest_insertion_vrp(van_demands, D_van, CAPACITY_VAN)
    van_routes = improve_routes_two_opt(van_routes, D_van)
    t1 = time.perf_counter()
    runtime_van = t1 - t0

    van_eval = evaluate_van_routes(van_routes, D_van)

    # BIKE-Ebene: Für jeden genutzten Hub ein eigenes VRP
    bike_routes_per_hub: Dict[int, List[List[int]]] = {}
    bike_coords_per_hub: Dict[int, List[Tuple[float, float]]] = {}
    D_bike_per_hub: Dict[int, List[List[float]]] = {}

    runtime_bike_total = 0.0

    for h_idx in used_hubs:
        cust_indices = hub_to_customers[h_idx]
        if not cust_indices:
            continue

        hub_row = hubs_df.iloc[h_idx]
        coords = [(float(hub_row.lat), float(hub_row.lon))]  # Index 0 = Hub
        demands = [0]

        # Liste der Kunden-Koordinaten und -Nachfragen für diesen Hub
        for ci in cust_indices:
            row = df.loc[ci]
            coords.append((float(row.lat), float(row.lon)))
            demands.append(int(row.num_packages))

        D_bike = build_distance_matrix(coords)

        t0 = time.perf_counter()
        routes_bike = farthest_insertion_vrp(demands, D_bike, CAPACITY_BIKE)
        routes_bike = improve_routes_two_opt(routes_bike, D_bike)
        t1 = time.perf_counter()
        runtime_bike_total += (t1 - t0)

        bike_routes_per_hub[h_idx] = routes_bike
        bike_coords_per_hub[h_idx] = coords
        D_bike_per_hub[h_idx] = D_bike

    bike_eval = evaluate_bike_routes(bike_routes_per_hub, D_bike_per_hub)

    # Hub-Fixkosten: nur Hubs mit Nachfrage zählen als "geöffnet"
    num_open_hubs = len(used_hubs)
    hub_fix_cost = num_open_hubs * HUB_FIX_COST_EUR_PER_DAY

    total_cost = van_eval["cost_eur"] + bike_eval["cost_eur"] + hub_fix_cost
    total_co2 = van_eval["co2_kg"] + bike_eval["co2_kg"]  # Bikes: meist 0

    # Zielfunktion 1: Kosten
    objective_cost = total_cost
    # Zielfunktion 2: CO2
    objective_co2 = total_co2

    runtime_total = runtime_van + runtime_bike_total

    # Karte schreiben
    map_path = os.path.join(out_dir, f"{scenario_name}_FI.html")
    build_map_for_day(
        scenario_name,
        df,
        hubs_df,
        hub_to_customers,
        customer_to_hub,
        van_routes,
        van_coords,
        van_node_to_hub_index,
        bike_routes_per_hub,
        bike_coords_per_hub,
        map_path
    )

    # Zusammenfassung für Konsole / CSV
    result = {
        "scenario": scenario_name,
        "customers": len(df),
        "open_hubs": num_open_hubs,

        # Anzahl Fahrzeuge / Lastenräder
        "num_vans": van_eval["num_routes"],
        "num_bikes": bike_eval["num_routes"],

        # Fahrzeiten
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

        # Laufzeit (Algorithmus)
        "runtime_s": runtime_total,

        # Zielfunktionen explizit
        "objective_cost": objective_cost,
        "objective_co2": objective_co2,

        # Karte
        "map_html": map_path,
    }

    return result


# --------------------------------------------------
# main(): Schleife über alle Szenarien / Tage
# --------------------------------------------------

def main():
    global XLSX_PATH, OUTPUT_DIR, MAX_CUSTOMERS_PER_DAY, FUEL_EUR_PER_L

    parser = argparse.ArgumentParser(description="Fall 2 – Farthest Insertion + 2-Opt (Hubs + Lastenräder)")
    parser.add_argument("--xlsx", default=XLSX_PATH, help="Pfad zur Excel-Datei")
    parser.add_argument("--out", default=OUTPUT_DIR, help="Ausgabeverzeichnis")
    parser.add_argument("--max_customers", type=int, default=MAX_CUSTOMERS_PER_DAY,
                        help="-1 = alle Kunden, sonst Begrenzung pro Tag")
    parser.add_argument("--fuel", type=float, default=FUEL_EUR_PER_L, help="Kraftstoffpreis €/l")

    args = parser.parse_args()

   # global XLSX_PATH, OUTPUT_DIR, MAX_CUSTOMERS_PER_DAY, FUEL_EUR_PER_L
    XLSX_PATH = args.xlsx
    OUTPUT_DIR = args.out
    MAX_CUSTOMERS_PER_DAY = args.max_customers
    FUEL_EUR_PER_L = args.fuel

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Excel-Datei öffnen (benötigt openpyxl)
    xls = pd.ExcelFile(XLSX_PATH, engine="openpyxl")
    hubs_df = load_hubs(xls)
    scenario_groups = find_scenario_sheets(xls)

    all_results = []

    for group_name, sheets in scenario_groups.items():
        print(f"\n===== Szenario-Gruppe {group_name} (Fall 2 – Farthest Insertion) =====")
        group_dir = os.path.join(OUTPUT_DIR, group_name)
        os.makedirs(group_dir, exist_ok=True)

        group_rows = []

        for sheet_name in sheets:
            customers = pd.read_excel(xls, sheet_name=sheet_name, engine="openpyxl")
            res = run_day_with_farthest_insertion(sheet_name, customers, hubs_df, group_dir)
            if not res:
                continue
            group_rows.append(res)

        if not group_rows:
            print("Keine gültigen Tagesinstanzen für diese Gruppe gefunden.")
            continue

        df_group = pd.DataFrame(group_rows)
        csv_path = os.path.join(group_dir, f"{group_name}_FI_results.csv")
        df_group.to_csv(csv_path, index=False)

        print(df_group.to_string(index=False))
        print("CSV:", csv_path)
        print("Karten im Ordner:", group_dir)

        all_results.extend(group_rows)

    if not all_results:
        print("Keine Szenarien gefunden oder verarbeitet.")


if __name__ == "__main__":
    main()
