import os
import re
import time
import json
import gzip
import shutil
import zipfile
import base64
import subprocess
from pathlib import Path
from datetime import datetime, timezone

import boto3
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
import requests

# ===================== КОНФІГУРАЦІЯ =====================
MAPBOX_USERNAME = os.environ["MAPBOX_USERNAME"].strip()
MAPBOX_SECRET_TOKEN = os.environ["MAPBOX_SECRET_TOKEN"].strip()
MAPBOX_PUBLIC_TOKEN = os.getenv("MAPBOX_PUBLIC_TOKEN", "").strip()
MAPBOX_STYLE_NAME = os.getenv("MAPBOX_STYLE_NAME", "Population_ZK_20220630").strip()

APP_NAME = "zakarpattia_ova_population_map"
APP_EMAIL = os.getenv("HAPI_CONTACT_EMAIL", "gis@carpathia.gov.ua").strip()
HAPI_BASE = "https://hapi.humdata.org/api/v2"
HDX_CKAN_API = "https://data.humdata.org/api/3/action/package_show"

CACHED_BASE_GPKG = Path("cache/zakarpattia_base_h3_v2.gpkg")
NSZU_CACHE_JSON = Path("cache/nszu_age_sex_zk.json")
SNAPSHOT_LOG_CSV = Path("history/snapshots_summary.csv")
WEB_CONFIG_JSON = Path("web_config.json")

RAW_DIR = Path("raw_data")
BUILD_DIR = Path("build")
METRIC_CRS = "EPSG:32634"  # UTM Zone 34N

FALLBACK_ADM2_2026 = {
    "UA2102": 209_500.0,  # Берегівський
    "UA2104": 258_400.0,  # Мукачівський
    "UA2106": 83_200.0,   # Рахівський
    "UA2108": 185_100.0,  # Тячівський
    "UA2110": 269_800.0,  # Ужгородський
    "UA2112": 259_000.0,  # Хустський
}

LOCAL_DEMO_PROFILE = {
    "female_share": 0.524,
    "age_shares": {
        "age_0_5": 0.063,
        "age_6_17": 0.151,
        "age_18_39": 0.304,
        "age_40_64": 0.328,
        "age_65_plus": 0.154,
    },
}

IDP_DEMO_PROFILE = {
    "female_share": 0.618,
    "age_shares": {
        "age_0_5": 0.072,
        "age_6_17": 0.178,
        "age_18_39": 0.265,
        "age_40_64": 0.295,
        "age_65_plus": 0.190,
    },
}

EXPORT_NUM_COLS = [
    "population",
    "pop_2022",
    "pop_2023",
    "pop_2024",
    "pop_2025",
    "pop_2026",
    "delta_22",
    "idp_est",
    "female",
    "male",
    "age_0_5",
    "age_6_17",
    "age_18_39",
    "age_40_64",
    "age_65_plus",
]
# ========================================================


def get_hapi_app_identifier() -> str:
    return base64.b64encode(f"{APP_NAME}:{APP_EMAIL}".encode("utf-8")).decode("utf-8")


def fetch_hapi_endpoint(theme_path: str) -> pd.DataFrame:
    """Посторінково завантажує дані Закарпаття (UA21*) з HDX HAPI v2."""
    app_id = get_hapi_app_identifier()
    headers = {"X-HDX-HAPI-APP-IDENTIFIER": app_id, "Accept": "application/json"}
    limit = 1000

    attempts = [
        {"location_code": "UKR", "admin1_code": "UA21", "app_identifier": app_id},
        {"location_code": "UKR", "app_identifier": app_id},
    ]

    for base_params in attempts:
        rows = []
        offset = 0
        schema_err = False
        try:
            while True:
                params = {**base_params, "output_format": "json", "limit": limit, "offset": offset}
                resp = requests.get(f"{HAPI_BASE}/{theme_path}", headers=headers, params=params, timeout=45)
                if resp.status_code == 422:
                    schema_err = True
                    break
                resp.raise_for_status()
                batch = resp.json().get("data", [])
                rows.extend(batch)
                if len(batch) < limit:
                    break
                offset += limit
        except Exception as exc:
            print(f"[HAPI] Попередження при запиті {theme_path}: {exc}")
            return pd.DataFrame()

        if schema_err:
            continue

        df = pd.DataFrame(rows)
        if not df.empty and "admin1_code" in df.columns:
            df = df[df["admin1_code"].astype(str).str.startswith("UA21")].copy()
        if not df.empty:
            return df

    return pd.DataFrame()


def map_nszu_age_bucket(label: str) -> str | None:
    s = str(label).lower().strip()
    if any(k in s for k in ("0-5", "0–5", "до 5", "0-4", "0-1", "1-5")):
        return "age_0_5"
    if any(k in s for k in ("6-17", "6–17", "5-17", "7-17", "6-14", "15-17")):
        return "age_6_17"
    if any(k in s for k in ("18-39", "18–39", "18-34", "18-24", "25-39")):
        return "age_18_39"
    if any(k in s for k in ("40-64", "40–64", "40-59", "35-64")):
        return "age_40_64"
    if any(k in s for k in ("65", "60+", "70+", "старш")):
        return "age_65_plus"
    nums = [int(n) for n in re.findall(r"\d+", s)]
    if nums:
        v = nums[0]
        if v <= 5:
            return "age_0_5"
        if v <= 17:
            return "age_6_17"
        if v <= 39:
            return "age_18_39"
        if v <= 64:
            return "age_40_64"
        return "age_65_plus"
    return None


def fetch_nszu_demographics_datagov() -> dict | None:
    ckan_url = "https://data.gov.ua/api/3/action/package_show?id=a8228262-5576-4a14-beb8-789573573546"
    headers = {"User-Agent": "ZakarpattiaOVA-PopulationSync/2.0"}
    try:
        r = requests.get(ckan_url, headers=headers, timeout=15)
        r.raise_for_status()
        resources = r.json().get("result", {}).get("resources", [])
        csv_urls = [res["url"] for res in resources if str(res.get("format", "")).upper() == "CSV"]
        if not csv_urls:
            raise ValueError("CSV ресурси у пакеті НСЗУ відсутні")

        female_cnt, male_cnt = 0, 0
        age_totals = {k: 0 for k in LOCAL_DEMO_PROFILE["age_shares"]}

        for chunk in pd.read_csv(csv_urls[-1], chunksize=100_000, low_memory=False):
            cols = {c.lower(): c for c in chunk.columns}
            reg_col = cols.get("registration_area") or cols.get("area") or cols.get("oblast")
            if not reg_col:
                break
            zk = chunk[chunk[reg_col].astype(str).str.contains("ЗАКАРПАТ", case=False, na=False)]
            if zk.empty:
                continue

            cnt_col = cols.get("declaration_count") or cols.get("count") or zk.columns[-1]
            sex_col = cols.get("person_gender") or cols.get("gender")
            age_col = cols.get("person_age_group") or cols.get("age_group")

            counts = pd.to_numeric(zk[cnt_col], errors="coerce").fillna(0)
            if sex_col:
                s_up = zk[sex_col].astype(str).str.upper()
                female_cnt += int(counts[s_up.str.contains("ЖІН|FEM|F")].sum())
                male_cnt += int(counts[s_up.str.contains("ЧОЛ|MAL|M")].sum())
            if age_col:
                for grp_name, grp_val in zk.assign(_c=counts).groupby(age_col)["_c"].sum().items():
                    b = map_nszu_age_bucket(str(grp_name))
                    if b:
                        age_totals[b] += int(grp_val)

        tot_sex = female_cnt + male_cnt
        tot_age = sum(age_totals.values())
        if tot_sex > 100_000 and tot_age > 100_000:
            calibrated = {
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "female_share": round(female_cnt / tot_sex, 4),
                "age_shares": {k: round(v / tot_age, 4) for k, v in age_totals.items()},
            }
            NSZU_CACHE_JSON.parent.mkdir(parents=True, exist_ok=True)
            NSZU_CACHE_JSON.write_text(json.dumps(calibrated, ensure_ascii=False, indent=2), encoding="utf-8")
            print("[OSINT НСЗУ] Оновлено вікові та статеві пропорції з data.gov.ua.")
            return calibrated
    except Exception as exc:
        print(f"[OSINT НСЗУ] Прямий доступ обмежений ({exc}); використовуємо кеш/HAPI.")

    if NSZU_CACHE_JSON.exists():
        return json.loads(NSZU_CACHE_JSON.read_text(encoding="utf-8"))
    return None


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=240) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)


def resolve_hdx_resource_url(package_id: str, suffixes: tuple[str, ...]) -> str:
    resp = requests.get(HDX_CKAN_API, params={"id": package_id}, timeout=30)
    resp.raise_for_status()
    resources = resp.json().get("result", {}).get("resources", [])
    for suf in suffixes:
        for res in resources:
            url = res.get("url", "")
            name = res.get("name", "")
            if url.lower().endswith(suf) or name.lower().endswith(suf):
                return url
    raise RuntimeError(f"Не знайдено файл {suffixes} у пакеті HDX '{package_id}'")


def pick_best_name_col(columns: list[str], prefix: str) -> str | None:
    low = {c.lower(): c for c in columns}
    for cand in (f"{prefix}_ua", f"{prefix}_name_uk", f"{prefix}_name1", f"{prefix}_name", f"{prefix}_en"):
        if cand in low:
            return low[cand]
    return None


def find_polygon_admin_file(extract_dir: Path, level_tags: tuple[str, ...]) -> Path | None:
    candidates = [
        p for p in extract_dir.rglob("*")
        if p.suffix.lower() in (".geojson", ".shp")
        and any(tag in p.stem.lower() for tag in level_tags)
        and "admbndl" not in p.stem.lower()
        and "admbndp" not in p.stem.lower()
    ]
    for cand in sorted(candidates, key=lambda x: (0 if "admbnda" in x.stem.lower() else 1, x.name)):
        try:
            info = pyogrio.read_info(cand)
            gtype = str(info.get("geometry_type", "")).lower()
            if "polygon" in gtype or gtype == "" or "unknown" in gtype:
                return cand
        except Exception:
            continue
    return None


def ensure_base_grid() -> gpd.GeoDataFrame:
    if CACHED_BASE_GPKG.exists():
        print(f"[Cache] Читаємо кешовану сітку H3 Закарпаття: {CACHED_BASE_GPKG}")
        return gpd.read_file(CACHED_BASE_GPKG)

    print("[HDX] Первинна підготовка сітки H3 Закарпаття (Kontur + COD-AB)...")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHED_BASE_GPKG.parent.mkdir(parents=True, exist_ok=True)

    cod_url = resolve_hdx_resource_url("cod-ab-ukr", ("_shp.zip", ".shp.zip", "geojson.zip", ".zip"))
    cod_zip = RAW_DIR / "cod_ab_ukr.zip"
    download_file(cod_url, cod_zip)

    cod_extract = RAW_DIR / "cod_ab"
    with zipfile.ZipFile(cod_zip, "r") as zf:
        zf.extractall(cod_extract)

    target_adm_file = (
        find_polygon_admin_file(cod_extract, ("admin3", "adm3"))
        or find_polygon_admin_file(cod_extract, ("admin2", "adm2"))
    )
    if not target_adm_file:
        raise FileNotFoundError("В архіві cod-ab-ukr не знайдено полігональних меж ADM3 або ADM2.")

    adm_raw = gpd.read_file(target_adm_file)
    adm_raw = adm_raw[adm_raw.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    col_map = {c.lower(): c for c in adm_raw.columns}

    c_adm1 = col_map.get("adm1_pcode")
    c_adm2 = col_map.get("adm2_pcode")
    c_adm3 = col_map.get("adm3_pcode")
    c_adm2_name = pick_best_name_col(list(adm_raw.columns), "adm2")
    c_adm3_name = pick_best_name_col(list(adm_raw.columns), "adm3")

    if not (c_adm1 and c_adm2):
        raise KeyError(f"Не знайдено колонки ADM1/ADM2 у {target_adm_file.name}: {list(adm_raw.columns)}")

    adm = adm_raw[adm_raw[c_adm1].astype(str).str.startswith("UA21")].copy()
    adm["ADM1_KEY"] = "UA21"
    adm["ADM2_KEY"] = adm[c_adm2].astype(str).str[:6]
    adm["ADM2_UA"] = adm[c_adm2_name].astype(str) if c_adm2_name else adm["ADM2_KEY"]
    adm["ADM3_KEY"] = adm[c_adm3].astype(str) if c_adm3 else adm["ADM2_KEY"]
    adm["ADM3_UA"] = adm[c_adm3_name].astype(str) if c_adm3_name else ""

    adm_wgs84 = adm[["ADM1_KEY", "ADM2_KEY", "ADM2_UA", "ADM3_KEY", "ADM3_UA", "geometry"]].to_crs("EPSG:4326")

    try:
        kontur_url = resolve_hdx_resource_url("kontur-population-ukraine", (".gpkg.gz", ".gpkg"))
    except Exception:
        kontur_url = "https://geodata-eu-central-1-kontur-public.s3.amazonaws.com/kontur_datasets/kontur_population_UA_20231101.gpkg.gz"

    kontur_dl = RAW_DIR / "kontur_download.bin"
    kontur_gpkg = RAW_DIR / "kontur_ua.gpkg"
    download_file(kontur_url, kontur_dl)

    with open(kontur_dl, "rb") as f_chk:
        is_gzipped = f_chk.read(2) == b"\x1f\x8b"

    if is_gzipped:
        with gzip.open(kontur_dl, "rb") as f_in, open(kontur_gpkg, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    else:
        shutil.move(str(kontur_dl), str(kontur_gpkg))

    kontur_crs = pyogrio.read_info(kontur_gpkg).get("crs") or "EPSG:3857"
    bbox_native = tuple(adm_wgs84.to_crs(kontur_crs).total_bounds)
    hex_gdf = gpd.read_file(kontur_gpkg, bbox=bbox_native).to_crs("EPSG:4326")
    hex_gdf["hex_uid"] = np.arange(len(hex_gdf))

    adm_p = adm_wgs84.to_crs(METRIC_CRS)
    hex_p = hex_gdf[["hex_uid", "geometry"]].to_crs(METRIC_CRS)
    hex_p["hex_area"] = hex_p.geometry.area

    ov = gpd.overlay(hex_p, adm_p, how="intersection")
    ov["ov_area"] = ov.geometry.area
    in_ua21 = ov.groupby("hex_uid")["ov_area"].transform("sum")
    ov = ov[in_ua21 >= 0.5 * ov["hex_area"]]

    best = ov.sort_values("ov_area", ascending=False).drop_duplicates("hex_uid")
    merged = hex_gdf.merge(
        best[["hex_uid", "ADM1_KEY", "ADM2_KEY", "ADM2_UA", "ADM3_KEY", "ADM3_UA"]],
        on="hex_uid",
        how="inner",
    )
    merged["pop_base"] = pd.to_numeric(merged["population"], errors="coerce").fillna(0.0)
    if "h3" not in merged.columns:
        merged["h3"] = merged.index.astype(str)

    keep = ["h3", "ADM1_KEY", "ADM2_KEY", "ADM2_UA", "ADM3_KEY", "ADM3_UA", "pop_base", "geometry"]
    base_zak = merged[merged["pop_base"] > 0][keep].reset_index(drop=True)
    base_zak.to_file(CACHED_BASE_GPKG, driver="GPKG")
    print(f"[Cache] Базову сітку збережено: {len(base_zak):,} населених гексагонів.")
    return base_zak


def extract_history_and_demographics(base_gdf: gpd.GeoDataFrame) -> tuple[dict[int, dict[str, float]], dict]:
    hn_df = fetch_hapi_endpoint("affected-people/humanitarian-needs")
    idp_df = fetch_hapi_endpoint("affected-people/idps")

    local_demo = fetch_nszu_demographics_datagov() or LOCAL_DEMO_PROFILE.copy()

    raion_grid_weights = base_gdf.groupby("ADM2_KEY")["pop_base"].sum().to_dict()
    total_grid_base = sum(raion_grid_weights.values()) or 1.0
    raion_shares = {k: v / total_grid_base for k, v in raion_grid_weights.items()}

    hn_clean = hn_df.copy()
    if not hn_clean.empty:
        if "population_status" in hn_clean.columns:
            m = hn_clean["population_status"].astype(str).str.lower() == "all"
            if m.any():
                hn_clean = hn_clean[m]
        for sc in ("sector_code", "sector_name"):
            if sc in hn_clean.columns:
                m = hn_clean[sc].astype(str).str.lower() == "intersectoral"
                if m.any():
                    hn_clean = hn_clean[m]
                    break
        if "category" in hn_clean.columns:
            m = hn_clean["category"].astype(str).str.lower().isin(["all", "total", ""]) | hn_clean["category"].isna()
            if m.any():
                hn_clean = hn_clean[m]

    t0_date = None
    base_adm2_t0: dict[str, float] = {}

    if not hn_clean.empty and "admin_level" in hn_clean.columns and (hn_clean["admin_level"] == 2).any():
        sub = hn_clean[hn_clean["admin_level"] == 2].copy()
        sub["adm2_k"] = sub["admin2_code"].astype(str).str[:6]
        t0_date = sub["reference_period_start"].max()
        base_adm2_t0 = sub[sub["reference_period_start"] == t0_date].groupby("adm2_k")["population"].max().astype(float).to_dict()
    elif not hn_clean.empty:
        sub = hn_clean[hn_clean["admin_level"] == 1] if "admin_level" in hn_clean.columns else hn_clean
        if not sub.empty:
            t0_date = sub["reference_period_start"].max()
            adm1_val = float(sub[sub["reference_period_start"] == t0_date]["population"].max())
            base_adm2_t0 = {k: adm1_val * sh for k, sh in raion_shares.items()}

    if not base_adm2_t0:
        base_adm2_t0 = FALLBACK_ADM2_2026.copy()
        t0_date = "2025-01-01"

    for rk,
