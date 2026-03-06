import math, time, os, re, argparse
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
OUT_DIR = "case1_savings"

def haversine_km(a,b,c,d):
    R=6371.0
    p1=math.radians(a);p2=math.radians(c)
    dp=math.radians(c-a);dl=math.radians(d-b)
    x=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2*R*math.atan2(math.sqrt(x),math.sqrt(1-x))

def road_distance_km(a,b):
    return DETOUR_FACTOR*haversine_km(a[0],a[1],b[0],b[1])

def distance_matrix(coords):
    n=len(coords);D=[[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1,n):
            d=road_distance_km(coords[i],coords[j]);D[i][j]=d;D[j][i]=d
    return D

def metrics(routes,D):
    km=0.0
    for r in routes:
        for i in range(len(r)-1):
            km+=D[r[i]][r[i+1]]
    h=km/SPEED_VAN_KMPH
    fuel=km*(FUEL_L_PER_100KM/100.0)
    cost=fuel*FUEL_EUR_PER_L+h*DRIVER_COST_EUR_PER_H
    co2=(CO2_G_PER_KM/1000.0)*km
    return {"routes":len(routes),"distance_km":km,"time_h":h,"fuel_l":fuel,"total_cost_eur":cost,"co2_kg":co2}

def savings_vrp(dem,D,cap):
    n=len(dem)-1
    routes={i:[0,i,0] for i in range(1,n+1)}
    load={i:dem[i] for i in range(1,n+1)}
    owner={i:i for i in range(1,n+1)}
    S=[]
    for i in range(1,n+1):
        for j in range(i+1,n+1):
            S.append((D[0][i]+D[0][j]-D[i][j],i,j))
    S.sort(reverse=True)
    for s,i,j in S:
        ri=owner.get(i);rj=owner.get(j)
        if ri is None or rj is None or ri==rj:continue
        if routes[ri][-2]!=i or routes[rj][1]!=j:continue
        if load[ri]+load[rj]<=cap:
            merged=routes[ri][:-1]+routes[rj][1:]
            routes[ri]=merged;load[ri]+=load[rj]
            for node in routes[rj][1:-1]:
                owner[node]=ri
            del routes[rj];del load[rj]
    return list(routes.values())

def group_days(xls):
    groups={}
    for s in xls.sheet_names:
        m=re.match(r"^(S[123])[_-]?(\d+)$",s.strip())
        if not m:continue
        g=m.group(1);d=int(m.group(2))
        groups.setdefault(g,[]).append((d,s))
    for g in list(groups.keys()):
        groups[g]=[name for _,name in sorted(groups[g])[:5]]
        if len(groups[g])<5:del groups[g]
    return groups

def run_sheet(df,name,out_dir):
    df=df.copy();df.columns=[c.strip().lower() for c in df.columns]
    if MAX_CUSTOMERS and MAX_CUSTOMERS>0:df=df.head(MAX_CUSTOMERS)
    demand=df["num_package"].astype(int).tolist() if "num_package" in df.columns else [1]*len(df)
    coords=[(DEPOT_LAT,DEPOT_LON)]+[(float(r["lat"]),float(r["lon"])) for _,r in df.iterrows()]
    dem=[0]+demand
    D=distance_matrix(coords)
    t0=time.perf_counter();routes=savings_vrp(dem,D,CAPACITY_VAN);t1=time.perf_counter()
    m=metrics(routes,D);m["runtime_s"]=t1-t0
    m["customers"]=len(coords)-1
    m["scenario"]=name
    mp=os.path.join(out_dir,f"{name}_Savings.html")
    fol=folium.Map(location=[DEPOT_LAT,DEPOT_LON],zoom_start=12,tiles="cartodbpositron",control_scale=True)
    folium.Marker([DEPOT_LAT,DEPOT_LON],tooltip="Depot",icon=folium.Icon(color="red",icon="home")).add_to(fol)
    for i in range(1,len(coords)):
        folium.CircleMarker(location=list(coords[i]),radius=1,tooltip=f"C{i}",fill=True).add_to(fol)
    for k,r in enumerate(routes,1):
        folium.PolyLine([coords[i] for i in r],weight=2,tooltip=f"Route {k}").add_to(fol)
    fol.save(mp);m["map_html"]=mp
    return m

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
    for g, names in groups.items():
        rows = []
        gdir = os.path.join(OUT_DIR, g)
        os.makedirs(gdir, exist_ok=True)
        for s in names:
            df = pd.read_excel(xls, s)
            if {"lat","lon"}.issubset({c.strip().lower() for c in df.columns}):
                rows.append(run_sheet(df, s, gdir))
        df_out = pd.DataFrame(rows)
        csv = os.path.join(gdir, f"{g}_Savings_results.csv")
        df_out.to_csv(csv, index=False)
        print(g)
        print(df_out.to_string(index=False))
        print("CSV:", csv, "Maps:", gdir)
    if not groups:
        print("Keine vollständigen 5-Tage-Gruppen gefunden.")

if __name__ == "__main__":
            main()
