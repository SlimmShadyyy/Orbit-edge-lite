"""AIS helpers: simulated AIS for a scene, nearest-vessel matching, optional live AISStream feed."""
import asyncio, json, math

R_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * R_KM * math.asin(math.sqrt(a))


def simulate_ais(ships, bounds, rng, dark_count=2, extra=3):
    """Every ship broadcasts AIS except `dark_count` of them. Adds a few AIS-only vessels."""
    lat0, lon0, lat1, lon1 = bounds
    dark = set(rng.sample([s["id"] for s in ships], min(dark_count, max(0, len(ships) - 1))))
    recs = []
    for s in ships:
        if s["id"] in dark:
            continue
        recs.append({"mmsi": s["mmsi"], "name": s["name"],
                     "lat": s["lat"] + rng.uniform(-0.002, 0.002),
                     "lon": s["lon"] + rng.uniform(-0.002, 0.002)})
    for _ in range(extra):  # vessels with AIS that are too small / out of view for the radar
        recs.append({"mmsi": str(rng.randint(200000000, 799999999)), "name": f"FV-{rng.randint(100, 999)}",
                     "lat": rng.uniform(lat0, lat1), "lon": rng.uniform(lon0, lon1)})
    return recs, dark


def match_detection(lat, lon, ais, max_km=1.0):
    """Nearest AIS record within max_km, else None (= dark vessel)."""
    best, best_d = None, 1e9
    for r in ais:
        d = haversine_km(lat, lon, r["lat"], r["lon"])
        if d < best_d:
            best, best_d = r, d
    return (best, best_d) if best_d <= max_km else (None, best_d)


class LiveAIS:
    """Optional live feed from AISStream.io (free key). Used for the map overlay only,
    because live positions do not line up in time with an archived radar scene."""

    def __init__(self, key, bounds):
        self.key, self.bounds, self.ships, self.status = key, bounds, {}, "off"

    async def run(self):
        if not self.key:
            return
        import websockets
        lat0, lon0, lat1, lon1 = self.bounds
        sub = {"APIKey": self.key, "BoundingBoxes": [[[lat0, lon0], [lat1, lon1]]],
               "FilterMessageTypes": ["PositionReport"]}
        while True:
            try:
                async with websockets.connect("wss://stream.aisstream.io/v0/stream") as ws:
                    await ws.send(json.dumps(sub))
                    self.status = "connected"
                    async for raw in ws:
                        m = json.loads(raw)
                        pr = m.get("Message", {}).get("PositionReport")
                        if not pr:
                            continue
                        meta = m.get("MetaData", {})
                        self.ships[meta.get("MMSI")] = {"name": (meta.get("ShipName") or "").strip(),
                                                        "lat": pr["Latitude"], "lon": pr["Longitude"]}
            except Exception:
                self.status = "reconnecting"
                await asyncio.sleep(5)
