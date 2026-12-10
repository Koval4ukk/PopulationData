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


def get_hapi_app_identifier() -> str:
    return base64.b64encode(f"{APP_NAME}:{APP_EMAIL}".encode("utf-8")).decode("utf-8")


def fetch_hapi_endpoint(theme_path: str) -> pd.DataFrame:
    app_id = get_hapi_app_identifier()
    headers = {"X-HDX-HAPI-APP-IDENTIFIER": app_id, "Accept": "application/json"}
    limit = 1000
    attempts = [
        {"location_code": "UKR", "admin1_code": "UA21", "app_identifier": app_id},
        {"location_code": "UKR", "app_identifier": app_id},
    ]

    for base_params in attempts:
        rows, offset, schema_err = [], 0, False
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


def resolve_cod_ab_zip_url() -> str:
    resp = requests.get(HDX_CKAN_API, params={"id": "cod-ab-ukr"}, timeout=30)
    resp.raise_for_status()
    resources = resp.json().get("result", {}).get("resources", [])
    for pref in ("shp", "geojson"):
        for res in resources:
            url = str(res.get("url", ""))
            name = str(res.get("name", ""))
            fmt = str(res.get("format", ""))
            combined = f"{url} {name} {fmt}".lower()
            if url.lower().endswith(".zip") and pref in combined and "gdb" not in combined and "emf" not in combined:
                return url
    for res in resources:
        url = str(res.get("url", ""))
        if url.lower().endswith(".zip") and "gdb" not in url.lower() and "emf" not in url.lower():
            return url
    raise RuntimeError("Не знайдено SHP/GeoJSON ZIP-архів у пакеті HDX 'cod-ab-ukr'")


def resolve_kontur_url() -> str:
    try:
        resp = requests.get(HDX_CKAN_API, params={"id": "kontur-population-ukraine"}, timeout=30)
        resp.raise_for_status()
        for res in resp.json().get("result", {}).get("resources", []):
            url = str(res.get("url", ""))
            if ".gpkg" in url.lower():
                return url
    except Exception:
        pass
    return "https://geodata-eu-central-1-kontur-public.s3.amazonaws.com/kontur_datasets/kontur_population_UA_20231101.gpkg.gz"


def pick_best_name_col(columns: list[str], prefix: str) -> str | None:
    low = {c.lower(): c for c in columns}
    for cand in (f"{prefix}_ua", f"{prefix}_name_uk", f"{prefix}_name1", f"{prefix}_name", f"{prefix}_en"):
        if cand in low:
            return low[cand]
    return None


def find_best_admin_layer(extract_dir: Path) -> Path:
    adm3_candidates, adm2_candidates = [], []
    for p in extract_dir.rglob("*"):
        if p.suffix.lower() not in (".shp", ".geojson"):
            continue
        try:
            info = pyogrio.read_info(p)
            gtype = str(info.get("geometry_type", "")).lower()
            if "line" in gtype or "point" in gtype:
                continue
            fields = [str(f).lower() for f in info.get("fields", [])]
            if "adm1_pcode" in fields and "adm3_pcode" in fields:
                adm3_candidates.append(p)
            elif "adm1_pcode" in fields and "adm2_pcode" in fields:
                adm2_candidates.append(p)
        except Exception:
            continue

    if adm3_candidates:
        return sorted(adm3_candidates)[0]
    if adm2_candidates:
        return sorted(adm2_candidates)[0]
    raise FileNotFoundError("В архіві cod-ab-ukr не знайдено полігонального шару з полями adm2_pcode / adm3_pcode.")


def ensure_base_grid() -> gpd.GeoDataFrame:
    if CACHED_BASE_GPKG.exists():
        print(f"[Cache] Читаємо кешовану сітку H3 Закарпаття: {CACHED_BASE_GPKG}")
        return gpd.read_file(CACHED_BASE_GPKG)

    print("[HDX] Первинна підготовка сітки H3 Закарпаття (Kontur + COD-AB)...")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHED_BASE_GPKG.parent.mkdir(parents=True, exist_ok=True)

    cod_zip = RAW_DIR / "cod_ab_ukr.zip"
    download_file(resolve_cod_ab_zip_url(), cod_zip)

    cod_extract = RAW_DIR / "cod_ab"
    with zipfile.ZipFile(cod_zip, "r") as zf:
        zf.extractall(cod_extract)

    target_adm_file = find_best_admin_layer(cod_extract)
    print(f"[COD-AB] Обрано адміністративний шар: {target_adm_file.name}")
    adm_raw = gpd.read_file(target_adm_file)
    adm_raw = adm_raw[adm_raw.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].copy()
    col_map = {c.lower(): c for c in adm_raw.columns}

    c_adm1 = col_map["adm1_pcode"]
    c_adm2 = col_map["adm2_pcode"]
    c_adm3 = col_map.get("adm3_pcode")
    c_adm2_name = pick_best_name_col(list(adm_raw.columns), "adm2")
    c_adm3_name = pick_best_name_col(list(adm_raw.columns), "adm3")

    adm = adm_raw[adm_raw[c_adm1].astype(str).str.startswith("UA21")].copy()
    adm["ADM1_KEY"] = "UA21"
    adm["ADM2_KEY"] = adm[c_adm2].astype(str).str[:6]
    adm["ADM2_UA"] = adm[c_adm2_name].astype(str) if c_adm2_name else adm["ADM2_KEY"]
    adm["ADM3_KEY"] = adm[c_adm3].astype(str) if c_adm3 else adm["ADM2_KEY"]
    adm["ADM3_UA"] = adm[c_adm3_name].astype(str) if c_adm3_name else ""

    adm_wgs84 = adm[["ADM1_KEY", "ADM2_KEY", "ADM2_UA", "ADM3_KEY", "ADM3_UA", "geometry"]].to_crs("EPSG:4326")

    kontur_dl = RAW_DIR / "kontur_download.bin"
    kontur_gpkg = RAW_DIR / "kontur_ua.gpkg"
    download_file(resolve_kontur_url(), kontur_dl)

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

    for rk, sh in raion_shares.items():
        if rk not in base_adm2_t0:
            base_adm2_t0[rk] = sum(base_adm2_t0.values()) * sh

    yearly_idp_adm2: dict[int, dict[str, float]] = {}
    if not idp_df.empty and "reference_period_end" in idp_df.columns:
        sub_idp = idp_df.copy()
        if "assessment_type" in sub_idp.columns:
            m = sub_idp["assessment_type"].astype(str).str.upper() == "BA"
            if m.any():
                sub_idp = sub_idp[m]
        sub_idp["year"] = pd.to_datetime(sub_idp["reference_period_end"]).dt.year

        for yr, grp in sub_idp.groupby("year"):
            yr_int = int(yr)
            if "admin_level" in grp.columns and (grp["admin_level"] == 2).any():
                g2 = grp[grp["admin_level"] == 2].copy()
                g2["adm2_k"] = g2["admin2_code"].astype(str).str[:6]
                t_end = g2["reference_period_end"].max()
                yearly_idp_adm2[yr_int] = g2[g2["reference_period_end"] == t_end].groupby("adm2_k")["population"].max().astype(float).to_dict()
            else:
                g1 = grp[grp["admin_level"] == 1] if "admin_level" in grp.columns else grp
                if not g1.empty:
                    t_end = g1["reference_period_end"].max()
                    tot_idp = float(g1[g1["reference_period_end"] == t_end]["population"].max())
                    yearly_idp_adm2[yr_int] = {k: tot_idp * sh for k, sh in raion_shares.items()}

    t0_year = pd.to_datetime(t0_date).year if t0_date else 2025
    default_idp = {k: v * 0.115 for k, v in base_adm2_t0.items()}
    idp_at_t0 = yearly_idp_adm2.get(
        t0_year,
        yearly_idp_adm2.get(max(yearly_idp_adm2.keys()), default_idp) if yearly_idp_adm2 else default_idp,
    )
    latest_idp = yearly_idp_adm2.get(max(yearly_idp_adm2.keys()), idp_at_t0) if yearly_idp_adm2 else idp_at_t0

    history_adm2: dict[int, dict[str, float]] = {}
    for yr in (2022, 2023, 2024, 2025, 2026):
        history_adm2[yr] = {}
        for k, base_val in base_adm2_t0.items():
            local_baseline_2022 = max(10_000.0, base_val - float(idp_at_t0.get(k, 0.0)))
            if yr == 2022:
                history_adm2[yr][k] = local_baseline_2022
            else:
                yr_idp = yearly_idp_adm2.get(yr, latest_idp).get(k, latest_idp.get(k, 0.0))
                if yr == 2023 and 2023 not in yearly_idp_adm2:
                    yr_idp = float(latest_idp.get(k, 0.0)) * 1.18
                elif yr == 2024 and 2024 not in yearly_idp_adm2:
                    yr_idp = float(latest_idp.get(k, 0.0)) * 1.07
                history_adm2[yr][k] = max(10_000.0, local_baseline_2022 + float(yr_idp))

    print(
        f"[HAPI + OSINT] Шкала 2022–2026 ({len(base_adm2_t0)} районів): "
        f"2022 = {sum(history_adm2[2022].values()):,.0f} -> 2026 = {sum(history_adm2[2026].values()):,.0f} чол."
    )
    return history_adm2, local_demo


def largest_remainder_round(series: pd.Series, target_sum: int) -> pd.Series:
    if series.empty or target_sum <= 0:
        return pd.Series(0, index=series.index, dtype=int)
    floored = np.floor(series).astype(int)
    deficit = int(round(target_sum)) - int(floored.sum())
    if deficit > 0:
        floored.loc[(series - floored).nlargest(deficit).index] += 1
    elif deficit < 0:
        idx = (series - floored).nsmallest(abs(deficit)).index
        floored.loc[idx] = np.maximum(0, floored.loc[idx] - 1)
    return floored


def enrich_hexagons(base_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = base_gdf.reset_index(drop=True).copy()
    history_adm2, local_demo = extract_history_and_demographics(gdf)
    base_sums = gdf.groupby("ADM2_KEY")["pop_base"].transform("sum")

    for yr, targets in history_adm2.items():
        col = f"pop_{yr}"
        mapped = gdf["ADM2_KEY"].map(targets)
        valid = mapped.notna() & (base_sums > 0)
        raw_series = pd.Series(
            np.where(valid, gdf["pop_base"] * (mapped / base_sums), gdf["pop_base"]),
            index=gdf.index,
        )
        gdf[col] = raw_series.round().astype(int)
        for code, grp in gdf[valid].groupby("ADM2_KEY"):
            gdf.loc[grp.index, col] = largest_remainder_round(raw_series.loc[grp.index], int(round(targets[code])))

    gdf["population"] = gdf["pop_2026"]
    gdf["delta_22"] = gdf["pop_2026"] - gdf["pop_2022"]
    gdf["idp_est"] = np.maximum(0, gdf["delta_22"])

    pop_arr = gdf["population"].to_numpy(dtype=float)
    idp_ratio = np.divide(gdf["idp_est"].to_numpy(dtype=float), pop_arr, out=np.zeros_like(pop_arr), where=pop_arr > 0)
    idp_ratio = np.clip(idp_ratio, 0.0, 0.65)

    fem_share_hex = (1.0 - idp_ratio) * float(local_demo["female_share"]) + idp_ratio * float(IDP_DEMO_PROFILE["female_share"])
    gdf["female"] = np.round(pop_arr * fem_share_hex).astype(int)
    gdf["male"] = gdf["population"] - gdf["female"]

    age_cols = ["age_0_5", "age_6_17", "age_18_39", "age_40_64", "age_65_plus"]
    loc_w = np.array([local_demo["age_shares"][c] for c in age_cols], dtype=float)
    idp_w = np.array([IDP_DEMO_PROFILE["age_shares"][c] for c in age_cols], dtype=float)
    loc_w /= loc_w.sum()
    idp_w /= idp_w.sum()

    hex_weights = (1.0 - idp_ratio[:, None]) * loc_w[None, :] + idp_ratio[:, None] * idp_w[None, :]
    raw_age = pop_arr[:, None] * hex_weights
    floored_age = np.floor(raw_age).astype(int)
    rem_age = raw_age - floored_age
    deficits = gdf["population"].to_numpy(dtype=int) - floored_age.sum(axis=1)

    order = np.argsort(-rem_age, axis=1)
    rows_idx = np.arange(len(gdf))[:, None]
    add_mask = np.arange(len(age_cols))[None, :] < deficits[:, None]
    floored_age[rows_idx, order] += add_mask.astype(int)

    for idx, col_name in enumerate(age_cols):
        gdf[col_name] = floored_age[:, idx]

    return gdf


def extract_style_properties(obj, found: set[str]):
    if isinstance(obj, list):
        if len(obj) >= 2 and obj[0] == "get" and isinstance(obj[1], str):
            found.add(obj[1])
        for item in obj:
            extract_style_properties(item, found)
    elif isinstance(obj, dict):
        if "property" in obj and isinstance(obj["property"], str):
            found.add(obj["property"])
        for val in obj.values():
            extract_style_properties(val, found)


def fetch_tilejson_layers(ts_id: str, owner: str) -> list[dict]:
    tokens_to_try = [t for t in (MAPBOX_PUBLIC_TOKEN, MAPBOX_SECRET_TOKEN) if t]
    for tok in tokens_to_try:
        tj_url = f"https://api.mapbox.com/v4/{ts_id}.json?access_token={tok}"
        r = requests.get(tj_url, timeout=30)
        if r.ok:
            vls = r.json().get("vector_layers", [])
            if vls:
                return vls

    list_url = f"https://api.mapbox.com/tilesets/v1/{owner}?access_token={MAPBOX_SECRET_TOKEN}"
    lr = requests.get(list_url, timeout=30)
    if lr.ok:
        for item in lr.json():
            if item.get("id") == ts_id and item.get("name"):
                return [{"id": item["name"], "fields": {"population": "Number"}, "minzoom": 0, "maxzoom": 13}]
    return []


def discover_mapbox_targets() -> tuple[list[dict], dict, str]:
    styles_url = f"https://api.mapbox.com/styles/v1/{MAPBOX_USERNAME}?access_token={MAPBOX_SECRET_TOKEN}"
    st_resp = requests.get(styles_url, timeout=30)
    if not st_resp.ok:
        raise RuntimeError(f"Помилка доступу до Mapbox Styles API ({st_resp.status_code}): {st_resp.text}")

    styles = st_resp.json()
    matched = [s for s in styles if s.get("name", "").strip() == MAPBOX_STYLE_NAME]
    if not matched:
        matched = [s for s in styles if "population_zk" in s.get("name", "").lower()]
    if not matched:
        raise LookupError(f"Стиль '{MAPBOX_STYLE_NAME}' не знайдено. Доступні: {[s.get('name') for s in styles]}")

    style_id = matched[0]["id"]
    style_name = matched[0]["name"]
    owner = matched[0].get("owner") or MAPBOX_USERNAME
    print(f"[Mapbox] Знайдено стиль '{style_name}' (ID: {style_id}, власник: {owner})")

    detail_url = f"https://api.mapbox.com/styles/v1/{owner}/{style_id}?access_token={MAPBOX_SECRET_TOKEN}"
    detail_resp = requests.get(detail_url, timeout=30)
    detail_resp.raise_for_status()
    style_json = detail_resp.json()

    user_prefix = f"{owner.lower()}."
    custom_tilesets = []
    for src in style_json.get("sources", {}).values():
        if src.get("type") == "vector" and "url" in src:
            for raw_id in src["url"].replace("mapbox://", "").split(","):
                ts_clean = raw_id.strip()
                if ts_clean.lower().startswith(user_prefix) and ts_clean not in custom_tilesets:
                    custom_tilesets.append(ts_clean)

    if not custom_tilesets:
        raise RuntimeError(f"У стилі '{style_name}' не знайдено власних тайлсетів {owner}.*")

    source_layer_map = {}
    for ts_id in custom_tilesets:
        for vl in fetch_tilejson_layers(ts_id, owner):
            num_fields = [
                fname for fname, ftype in vl.get("fields", {}).items()
                if "number" in str(ftype).lower() and fname.lower() not in ("id", "fid", "gid", "ogc_fid")
            ]
            source_layer_map[vl["id"]] = {
                "tileset_id": ts_id,
                "num_fields": num_fields,
            }

    grouped_targets: dict[str, dict] = {}
    extrusion_layers: list[str] = []
    interactive_layers: list[str] = []
    height_prop = "population"

    for lyr in style_json.get("layers", []):
        sl = lyr.get("source-layer")
        if not sl or sl not in source_layer_map:
            continue

        meta = source_layer_map[sl]
        ts_id = meta["tileset_id"]
        lid = lyr.get("id")
        ltype = lyr.get("type", "")
        layer_geom = "polygon" if ltype in ("fill-extrusion", "fill", "line") else "point"

        if ltype == "fill-extrusion":
            extrusion_layers.append(lid)
            interactive_layers.append(lid)
            h_props: set[str] = set()
            extract_style_properties(lyr.get("paint", {}).get("fill-extrusion-height", {}), h_props)
            if h_props:
                height_prop = next(iter(h_props))
        elif ltype in ("circle", "fill"):
            interactive_layers.append(lid)

        ref_props: set[str] = set()
        extract_style_properties(lyr.get("paint", {}), ref_props)
        extract_style_properties(lyr.get("layout", {}), ref_props)
        extract_style_properties(lyr.get("filter", []), ref_props)
        ref_props.discard("h3")

        all_legacy_num = sorted(set(["population"] + meta["num_fields"] + list(ref_props)))

        if ts_id not in grouped_targets:
            grouped_targets[ts_id] = {
                "tileset_id": ts_id,
                "geom_kind": layer_geom,
                "layers": {},
                "minzoom": 0,
                "maxzoom": 13,
            }
        elif layer_geom == "polygon":
            grouped_targets[ts_id]["geom_kind"] = "polygon"

        prev = grouped_targets[ts_id]["layers"].get(sl, [])
        grouped_targets[ts_id]["layers"][sl] = sorted(set(prev + all_legacy_num))

    targets = []
    for ts_id, info in grouped_targets.items():
        layers_list = [{"source_layer": sl, "legacy_num_fields": flds} for sl, flds in info["layers"].items()]
        targets.append({**info, "layers": layers_list})
        print(f"[Mapbox] Ціль оновлення: {ts_id} ({info['geom_kind']}) -> {[x['source_layer'] for x in layers_list]}")

    style_meta = {
        "style_id": style_id,
        "style_name": style_name,
        "style_url": f"mapbox://styles/{owner}/{style_id}",
        "extrusion_layers": extrusion_layers,
        "interactive_layers": interactive_layers,
        "base_height_property": height_prop,
    }
    return targets, style_meta, owner


def build_mbtiles_for_target(active_gdf: gpd.GeoDataFrame, target: dict) -> Path:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = target["tileset_id"].replace(".", "_")
    mbtiles_path = BUILD_DIR / f"{safe_name}.mbtiles"

    gdf = active_gdf.copy()
    if target["geom_kind"] == "point":
        gdf["geometry"] = gdf.to_crs(METRIC_CRS).geometry.centroid.to_crs("EPSG:4326")

    base_cols = ["h3", "ADM2_UA", "ADM3_UA", *EXPORT_NUM_COLS, "geometry"]
    named_layers = []

    for lyr_info in target["layers"]:
        sl_name = lyr_info["source_layer"]
        sub_gdf = gdf[base_cols].copy()
        for leg_col in lyr_info["legacy_num_fields"]:
            if leg_col not in sub_gdf.columns and leg_col not in ("h3", "ADM2_UA", "ADM3_UA", "geometry"):
                sub_gdf[leg_col] = sub_gdf["population"].astype(int)

        geojson_path = BUILD_DIR / f"{safe_name}_{sl_name}.geojson"
        sub_gdf.to_file(
            geojson_path,
            driver="GeoJSON",
            lco={"RFC7946": "YES", "COORDINATE_PRECISION": "5"},
        )
        named_layers.extend(["-L", f"{sl_name}:{geojson_path}"])

    cmd = [
        "tippecanoe",
        "-o", str(mbtiles_path),
        "--force",
        f"-Z{target['minzoom']}",
        f"-z{target['maxzoom']}",
        "-r1",
        "--no-tiny-polygon-reduction",
        "--no-feature-limit",
        "--no-tile-size-limit",
        *named_layers,
    ]
    subprocess.run(cmd, check=True)
    return mbtiles_path


def overwrite_mapbox_tileset(mbtiles_path: Path, tileset_id: str, owner: str):
    cred_url = f"https://api.mapbox.com/uploads/v1/{owner}/credentials?access_token={MAPBOX_SECRET_TOKEN}"
    cred_resp = requests.post(cred_url, timeout=30)
    if not cred_resp.ok:
        raise RuntimeError(f"Помилка S3-ключів Mapbox ({cred_resp.status_code}): {cred_resp.text}")
    creds = cred_resp.json()

    s3 = boto3.client(
        "s3",
        aws_access_key_id=creds["accessKeyId"],
        aws_secret_access_key=creds["secretAccessKey"],
        aws_session_token=creds["sessionToken"],
        region_name="us-east-1",
    )
    s3.upload_file(str(mbtiles_path), creds["bucket"], creds["key"])

    upload_url = f"https://api.mapbox.com/uploads/v1/{owner}?access_token={MAPBOX_SECRET_TOKEN}"
    short_title = tileset_id.split(".", 1)[-1][:32]
    up_resp = requests.post(
        upload_url,
        json={"url": creds["url"], "tileset": tileset_id, "name": short_title},
        timeout=30,
    )
    if not up_resp.ok:
        raise RuntimeError(f"Помилка створення Mapbox Upload ({up_resp.status_code}): {up_resp.text}")
    upload_id = up_resp.json()["id"]
    print(f"[Mapbox] Завантажено {tileset_id} (upload_id: {upload_id}), очікуємо індексацію...")

    status_url = f"https://api.mapbox.com/uploads/v1/{owner}/{upload_id}?access_token={MAPBOX_SECRET_TOKEN}"
    for _ in range(90):
        time.sleep(5)
        st = requests.get(status_url, timeout=30).json()
        if st.get("error"):
            raise RuntimeError(f"Помилка індексації Mapbox ({tileset_id}): {st['error']}")
        if st.get("complete"):
            print(f"[Mapbox] Тайлсет {tileset_id} успішно оновлено!")
            return

    raise TimeoutError(f"Таймаут індексації тайлсета {tileset_id}")


def save_artifacts_and_web_config(active_gdf: gpd.GeoDataFrame, style_meta: dict, owner: str):
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    totals = {col: int(active_gdf[col].sum()) for col in EXPORT_NUM_COLS}
    totals["hex_count"] = int(len(active_gdf))

    SNAPSHOT_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    snap_df = pd.DataFrame([{"timestamp_utc": now_iso, **totals}])
    snap_df.to_csv(SNAPSHOT_LOG_CSV, mode="a", header=not SNAPSHOT_LOG_CSV.exists(), index=False)

    safe_public_token = MAPBOX_PUBLIC_TOKEN if MAPBOX_PUBLIC_TOKEN.startswith("pk.") else ""

    web_cfg = {
        "updated_at": now_iso,
        "mapbox_username": owner,
        "public_token": safe_public_token,
        **style_meta,
        "totals": totals,
    }
    WEB_CONFIG_JSON.write_text(json.dumps(web_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Config] Збережено {WEB_CONFIG_JSON} та запис у {SNAPSHOT_LOG_CSV}")


def main():
    targets, style_meta, owner = discover_mapbox_targets()
    base_gdf = ensure_base_grid()
    enriched_gdf = enrich_hexagons(base_gdf)

    active = enriched_gdf[enriched_gdf["population"] > 0].to_crs("EPSG:4326").copy()
    print(
        f"[Готово] Активних гексагонів: {len(active):,} | "
        f"2022: {active['pop_2022'].sum():,} -> 2026: {active['pop_2026'].sum():,} чол."
    )

    for target in targets:
        mbtiles = build_mbtiles_for_target(active, target)
        overwrite_mapbox_tileset(mbtiles, target["tileset_id"], owner)

    save_artifacts_and_web_config(active, style_meta, owner)


if __name__ == "__main__":
    main()
