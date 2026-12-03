"""
Animal Identification in Rescue Shelters  (v2: with GPS / location tracking)
----------------------------------------------------------------------------
- Register dogs with photos  -> AI fingerprint + unique Dog ID
- Identify a dog from a photo -> closest matches
- NEW: Find a dog by Dog ID  -> profile, last known location, map, history
- NEW: Log sightings (lat/lon) manually or auto-filled from the photo's GPS EXIF

Run:  streamlit run app.py
"""
import json
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torchvision import models

DATA_DIR = Path("data")
IMG_DIR = DATA_DIR / "images"
DB_FILE = DATA_DIR / "dogs.json"
IMG_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_LAT, DEFAULT_LON = 12.9716, 77.5946  # Bengaluru; change to your shelter


# ---------- Model ----------
@st.cache_resource
def load_model():
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    return model, weights.transforms()


def embed(img: Image.Image) -> np.ndarray:
    model, preprocess = load_model()
    with torch.no_grad():
        vec = model(preprocess(img.convert("RGB")).unsqueeze(0)).squeeze(0).numpy()
    return vec / np.linalg.norm(vec)


# ---------- GPS from photo (EXIF) ----------
def _to_degrees(value, ref):
    d, m, s = (float(x) for x in value)
    deg = d + m / 60 + s / 3600
    return -deg if ref in ("S", "W") else deg


def get_photo_gps(file):
    """Return (lat, lon) from a photo's EXIF GPS tags, or None if not present."""
    try:
        file.seek(0)
        gps = Image.open(file).getexif().get_ifd(0x8825)  # GPSInfo block
        file.seek(0)
        if gps and 2 in gps and 4 in gps:
            return _to_degrees(gps[2], gps[1]), _to_degrees(gps[4], gps[3])
    except Exception:
        pass
    return None


# ---------- Simple JSON "database" ----------
def load_db() -> list:
    return json.loads(DB_FILE.read_text()) if DB_FILE.exists() else []


def save_db(db: list) -> None:
    DB_FILE.write_text(json.dumps(db, indent=2))


def register_dog(name, breed, notes, files, location=None) -> str:
    dog_id = "DOG-" + uuid.uuid4().hex[:6].upper()
    photos, embeddings = [], []
    for i, f in enumerate(files):
        f.seek(0)
        img = Image.open(f).convert("RGB")
        path = IMG_DIR / f"{dog_id}_{i}.jpg"
        img.save(path)
        photos.append(str(path))
        embeddings.append(embed(img).tolist())
    dog = {
        "id": dog_id, "name": name, "breed": breed, "notes": notes,
        "registered": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "photos": photos, "embeddings": embeddings, "locations": [],
    }
    if location:
        dog["locations"].append({
            "lat": location[0], "lon": location[1],
            "time": dog["registered"], "note": "Registered / rescued here",
        })
    db = load_db()
    db.append(dog)
    save_db(db)
    return dog_id


def get_dog(dog_id: str):
    for d in load_db():
        if d["id"].upper() == dog_id.strip().upper():
            return d
    return None


def add_location(dog_id: str, lat: float, lon: float, note: str) -> None:
    db = load_db()
    for d in db:
        if d["id"] == dog_id:
            d.setdefault("locations", []).append({
                "lat": lat, "lon": lon, "note": note,
                "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
            })
    save_db(db)


def find_matches(query_img: Image.Image, top_k: int = 3) -> list:
    q = embed(query_img)
    results = []
    for dog in load_db():
        score = max(float(np.dot(q, np.array(e))) for e in dog["embeddings"])
        results.append((score, dog))
    results.sort(key=lambda x: x[0], reverse=True)
    return results[:top_k]


# ---------- UI ----------
st.set_page_config(page_title="Shelter Dog ID", page_icon="🐕")
st.title("🐕 Shelter Dog Identification")
st.caption("Photo-based ID with location tracking")

tab_find, tab_reg, tab_gps, tab_all = st.tabs(
    ["🔍 Identify by photo", "➕ Register a dog", "📍 Find by Dog ID", "📋 All dogs"]
)

# ----- Identify by photo -----
with tab_find:
    st.subheader("Upload a photo of the dog")
    q_file = st.file_uploader("Photo", type=["jpg", "jpeg", "png"], key="query")
    if q_file:
        q_img = Image.open(q_file).convert("RGB")
        st.image(q_img, width=250, caption="Query photo")
        if not load_db():
            st.warning("No dogs registered yet.")
        else:
            with st.spinner("Searching..."):
                matches = find_matches(q_img)
            st.subheader("Top matches")
            for score, dog in matches:
                c1, c2 = st.columns([1, 2])
                c1.image(dog["photos"][0], width=150)
                c2.markdown(f"**{dog['name']}** (`{dog['id']}`)")
                c2.write(f"Breed: {dog['breed']}")
                c2.write(f"Notes: {dog['notes']}")
                c2.progress(min(max(score, 0.0), 1.0), text=f"Similarity: {score:.0%}")
                if score >= 0.85:
                    c2.success("Likely match")
                elif score >= 0.70:
                    c2.info("Possible match - verify manually")
                else:
                    c2.error("Unlikely match")
            st.info("Matched a dog? Go to the 'Find by Dog ID' tab and log where you saw it.")

# ----- Register -----
with tab_reg:
    st.subheader("Register a new dog")
    name = st.text_input("Name / temporary name")
    breed = st.text_input("Breed (or 'mixed')")
    notes = st.text_area("Notes (color, scars, behaviour, vaccination, etc.)")
    files = st.file_uploader("Upload 2-5 photos (different angles)",
                             type=["jpg", "jpeg", "png"], accept_multiple_files=True)

    use_loc = st.checkbox("Add the location where the dog was found")
    location = None
    if use_loc:
        exif = get_photo_gps(files[0]) if files else None
        if exif:
            st.success("Location auto-filled from the photo's GPS data.")
        d_lat, d_lon = exif if exif else (DEFAULT_LAT, DEFAULT_LON)
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude", value=float(d_lat), format="%.6f", key="reg_lat")
        lon = c2.number_input("Longitude", value=float(d_lon), format="%.6f", key="reg_lon")
        location = (lat, lon)

    if st.button("Register"):
        if not name or not files:
            st.error("Please give a name and at least one photo.")
        else:
            with st.spinner("Creating AI fingerprint..."):
                dog_id = register_dog(name, breed, notes, files, location)
            st.success(f"Registered! Dog ID: {dog_id}")

# ----- Find by Dog ID (GPS) -----
with tab_gps:
    st.subheader("Find a dog by its Dog ID")
    dog_id_in = st.text_input("Enter Dog ID (e.g. DOG-4F9A2C)")
    if dog_id_in:
        dog = get_dog(dog_id_in)
        if not dog:
            st.error("No dog found with that ID.")
        else:
            c1, c2 = st.columns([1, 2])
            c1.image(dog["photos"][0], width=150)
            c2.markdown(f"**{dog['name']}** (`{dog['id']}`) - {dog['breed']}")
            c2.caption(dog["notes"])

            locs = dog.get("locations", [])
            if locs:
                last = locs[-1]
                st.success(f"Last seen: {last['time']} - {last['note'] or 'no note'}")
                st.markdown(
                    f"[Open in Google Maps](https://www.google.com/maps?q={last['lat']},{last['lon']})"
                )
                df = pd.DataFrame(locs)
                st.map(df[["lat", "lon"]])
                st.write("**Location history**")
                st.dataframe(df[["time", "lat", "lon", "note"]].iloc[::-1],
                             use_container_width=True)
            else:
                st.warning("No location recorded for this dog yet.")

            st.divider()
            st.write("**Log a new sighting**")
            photo = st.file_uploader("Optional: photo taken at the location (GPS auto-fill)",
                                     type=["jpg", "jpeg", "png"], key="sight_photo")
            exif = get_photo_gps(photo) if photo else None
            if exif:
                st.success("Location auto-filled from the photo's GPS data.")
            base = exif or ((locs[-1]["lat"], locs[-1]["lon"]) if locs else (DEFAULT_LAT, DEFAULT_LON))
            c1, c2 = st.columns(2)
            s_lat = c1.number_input("Latitude", value=float(base[0]), format="%.6f", key="s_lat")
            s_lon = c2.number_input("Longitude", value=float(base[1]), format="%.6f", key="s_lon")
            s_note = st.text_input("Note (e.g. 'near bus stand, looked healthy')")
            if st.button("Save sighting"):
                add_location(dog["id"], s_lat, s_lon, s_note)
                st.success("Sighting saved. Re-enter the ID or refresh to see it on the map.")

# ----- All dogs -----
with tab_all:
    db = load_db()
    st.write(f"Total dogs: **{len(db)}**")
    all_pts = [{"lat": d["locations"][-1]["lat"], "lon": d["locations"][-1]["lon"]}
               for d in db if d.get("locations")]
    if all_pts:
        st.write("**Last known location of every dog**")
        st.map(pd.DataFrame(all_pts))
    for dog in db:
        c1, c2 = st.columns([1, 3])
        c1.image(dog["photos"][0], width=100)
        c2.markdown(f"**{dog['name']}** (`{dog['id']}`) - {dog['breed']}")
        c2.caption(f"{dog['notes']} | Registered: {dog['registered']}")