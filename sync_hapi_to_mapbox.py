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

# Резервні калібровані оцінки по 6 районах Закарпаття (на випадок недоступності HAPI)
FALLBACK_ADM2_2026 = {
    "UA2102": 209_500.0,  # Берегівський
    "UA2104": 258_400.0,  # Мукачівський
    "UA2106": 83_200.0,   # Рахівський
    "UA2108": 185_100.0,  # Тячівський
    "UA2110": 269_800.0,  # Ужгородський
    "UA2112": 259_000.0,  # Хустський
}

# Демографічні профілі (місцеве населення vs структура ВПО за даними НСЗУ / МОМ)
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
    """Посторінково завантажує дані Закарпаття (UA21) з HDX HAPI v2."""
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

        if not schema_err:
            df = pd.DataFrame(rows)
            if not df.empty and "admin1_code" in df.columns:
                df = df[df["admin1_code"].astype(str).str.startswith("UA21")].copy()
            return df

    return pd.DataFrame()


def map_nszu_age_bucket(label: str) -> str | None:
    """Мапить текстові вікові групи декларацій НСЗУ у 5 стандартних когорт."""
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
    """Оновлює статево-вікові пропорції Закарпаття з відкритих даних НСЗУ (data.gov.ua)."""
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
            print("[OSINT НСЗУ] Успішно оновлено вікові та статеві пропорції з data.gov.ua.")
            return calibrated
    except Exception as exc:
        print(f"[OSINT НСЗУ] Прямий доступ із хмарного IP обмежений ({exc}); використовуємо кеш/HAPI.")

    if NSZU_CACHE_JSON.exists():
        return json.loads(NSZU_CACHE_JSON.read_text(encoding="utf-8"))
    return None


def download_file(url:
