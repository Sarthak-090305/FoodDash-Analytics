"""
Generate synthetic delivery_data.csv that mimics the Kaggle Food Delivery Dataset schema.
Run once, then delete this file.
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 10000

cities_lat_lon = {
    "Metropolitian": (28.6139, 77.2090),
    "Urban": (19.0760, 72.8777),
    "Semi-Urban": (26.9124, 75.7873),
}

traffic = ["Low", "Medium", "High", "Jam"]
weather = ["Sunny", "Cloudy", "Windy", "Fog", "Sandstorms", "Stormy"]
order_type = ["Snack", "Meal", "Drinks", "Buffet"]
vehicle = ["motorcycle", "scooter", "electric_scooter", "bicycle"]
festival = ["Yes", "No"]
city_names = list(cities_lat_lon.keys())

rows = []
for _ in range(N):
    city = np.random.choice(city_names, p=[0.4, 0.4, 0.2])
    base_lat, base_lon = cities_lat_lon[city]
    r_lat = base_lat + np.random.uniform(-0.15, 0.15)
    r_lon = base_lon + np.random.uniform(-0.15, 0.15)
    d_lat = r_lat + np.random.uniform(-0.08, 0.08)
    d_lon = r_lon + np.random.uniform(-0.08, 0.08)

    age = int(np.random.normal(30, 6))
    age = max(18, min(50, age))
    rating = round(np.clip(np.random.normal(4.5, 0.5), 1.0, 5.0), 1)
    traf = np.random.choice(traffic, p=[0.2, 0.35, 0.3, 0.15])
    weath = np.random.choice(weather, p=[0.30, 0.25, 0.15, 0.15, 0.05, 0.10])
    otype = np.random.choice(order_type)
    veh = np.random.choice(vehicle, p=[0.35, 0.30, 0.20, 0.15])
    multi = int(np.random.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.2, 0.1]))
    fest = np.random.choice(festival, p=[0.1, 0.9])

    # Compute rough distance in km (Euclidean approx)
    dist_km = np.sqrt((r_lat - d_lat)**2 + (r_lon - d_lon)**2) * 111
    dist_km = round(max(0.5, dist_km), 2)

    # Simulate delivery time
    base_time = 15 + dist_km * 1.5
    base_time += {"Low": 0, "Medium": 5, "High": 10, "Jam": 18}[traf]
    base_time += {"Sunny": 0, "Cloudy": 2, "Windy": 4, "Fog": 8, "Sandstorms": 12, "Stormy": 15}[weath]
    base_time += multi * 5
    if fest == "Yes":
        base_time += 8
    base_time += np.random.normal(0, 3)
    time_taken = int(max(10, min(80, base_time)))

    rows.append({
        "ID": f"DEL{_:05d}",
        "Delivery_person_ID": f"DP{np.random.randint(1,500):04d}",
        "Delivery_person_Age": age,
        "Delivery_person_Ratings": rating,
        "Restaurant_latitude": round(r_lat, 6),
        "Restaurant_longitude": round(r_lon, 6),
        "Delivery_location_latitude": round(d_lat, 6),
        "Delivery_location_longitude": round(d_lon, 6),
        "Order_Date": f"{np.random.randint(1,29):02d}-{np.random.randint(1,13):02d}-2022",
        "Time_Orderd": f"{np.random.randint(8,23):02d}:{np.random.randint(0,60):02d}",
        "Time_Order_picked": f"{np.random.randint(8,23):02d}:{np.random.randint(0,60):02d}",
        "Weatherconditions": f"conditions {weath}",
        "Road_traffic_density": traf,
        "Vehicle_condition": np.random.randint(0, 3),
        "Type_of_order": otype,
        "Type_of_vehicle": veh,
        "multiple_deliveries": multi,
        "Festival": fest,
        "City": city,
        "Time_taken(min)": f"(min) {time_taken}",
    })

df = pd.DataFrame(rows)
df.to_csv("dataset/delivery_data.csv", index=False)
print(f"✅ Generated {len(df)} rows → dataset/delivery_data.csv")
