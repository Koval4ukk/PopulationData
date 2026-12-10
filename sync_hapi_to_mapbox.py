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
from shapely.geometry import Point, box

MAPBOX_USERNAME = os.environ["MAPBOX_USERNAME"].strip()
MAPBOX_SECRET_TOKEN = os.environ["MAPBOX_SECRET_TOKEN"].strip()
MAPBOX_PUBLIC_TOKEN = os.getenv("MAPBOX_PUBLIC_TOKEN", "").strip()
MAPBOX_STYLE_NAME = os.getenv("MAPBOX_STYLE_NAME", "Population_ZK_20220630").strip()

APP_NAME = "zakarpattia_ova_population_map"
APP_EMAIL = os.getenv("HAPI_CONTACT_EMAIL", "gis@carpathia.gov.ua").strip()
HAPI_BASE = "https://hapi.humdata.org/api/v2"
HDX_CKAN_API = "https://data.humdata.org/api/3/action/package_show"

CACHED_BASE_GPKG = Path("cache/zakarpattia_base_h3_v3.gpkg")
LIVE_HEX_GEOJSON = Path("cache/zakarpattia_hex_2026.geojson")
LIVE_PTS_GEOJSON = Path("cache/zakarpattia_pts_2026.geojson")
SNAPSHOT_LOG_CSV = Path("history/snapshots_summary.csv")
WEB_CONFIG_JSON = Path("web_config.json")
RAW_DIR = Path("raw_data")
BUILD_DIR = Path("build")
METRIC_CRS = "EPSG:32634"
ZK_FALLBACK_BBOX = (22.05, 47.85, 24.65, 49.05)

HOMOGLYPHS = str.maketrans("УАКРСуакрс", "UAKPCuakpc")

RAION_UA_NAMES = {
    "UA2102": "Берегівський",
    "UA2104": "Мукачівський",
    "UA2106": "Рахівський",
    "UA2108": "Тячівський",
    "UA2110": "Ужгородський",
    "UA2112": "Хустський",
}

RAION_CENTERS = {
    "UA2102": (22.644, 48.206),
    "UA2104": (22.718, 48.442),
    "UA2106": (24.205, 48.055),
    "UA2108": (23.572, 48.016),
    "UA2110": (22.295, 48.621),
    "UA2112": (23.299, 48.181),
}

BASELINE_LOCAL_2022 = {
    "UA2102": 206_500.0,
    "UA2104": 251_200.0,
    "UA2106": 82_100.0,
    "UA2108": 183_700.0,
    "UA2110": 254_800.0,
    "UA2112": 265_700.0,
}

LOCAL_AGE = {"age_0_5": 0.063, "age_6_17": 0.151, "age_18_39": 0.304, "age_40_64": 0.328, "age_65_plus": 0.154}
IDP_AGE = {"age_0_5": 0.072, "age_6_17": 0.178, "age_18_39": 0.265, "age_40_64": 0.295, "age_65_plus": 0.190}
LOCAL_FEM, IDP_FEM = 0.524, 0.618

EXPORT_NUM_COLS = [
    "population", "pop_2022", "pop_2023", "pop_2024", "pop_2025", "pop_2026",
    "delta_22", "idp_est", "female", "male",
    "age_0_5", "age_6_17", "age_18_39", "age_40_64", "age_65_plus",
]


def norm_code(val) -> str:
    return re.sub(r"[\s\-_.]", "", str(val or "")).translate(HOMOGLYPHS).upper()


def canonical_raion(code, name, lon: float | None = None, lat: float | None = None) -> str:
    nc = norm_code(code)
    for k in RAION_UA_NAMES:
        if nc.startswith(k):
            return k
    nm = f"{code} {name}".lower()
    stems = [
        (("берег", "bereh", "bereg"), "UA2102"),
        (("мукач", "mukach"), "UA2104"),
        (("рахів", "рахов", "rakh", "rahiv"), "UA2106"),
        (("тячів", "тячев", "tiach", "tyach", "tachiv"), "UA2108"),
        (("ужгор", "uzhhor", "uzhgor", "uzhor"), "UA2110"),
        (("хуст", "khust", "hust"), "UA2112"),
    ]
    for keys, target in stems:
        if any(s in nm for s in keys):
            return target
    if lon is not None and lat is not None:
        return min(RAION_CENTERS, key=lambda k: (RAION_CENTERS[k][0] - lon) ** 2 + (RAION_CENTERS[k][1] - lat) ** 2)
    return "UA2110"


def is_zakarpattia_text(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().str.contains("zakarp|transcarp|закарпат", regex=True, na=False)


def inspect_mapbox_secret_token() -> list[str]:
    """Перевіряє тип і список дозволів (scopes) токена Mapbox без виводу самого секрету."""
    try:
        r = requests.get(f"https://api.mapbox.com/tokens/v2?access_token={MAPBOX_SECRET_TOKEN}", timeout=20)
        data = r.json()
        tok_info = data.get("token", {})
        usage = tok_info.get("usage", "unknown")
        scopes = tok_info.get("scopes", [])
        print(f"[Mapbox Token] Код перевірки: {data.get('code')} | Тип: {usage} | Права (scopes): {scopes}")
        return scopes
    except Exception as exc:
        print(f"[Mapbox Token] Не вдалося перевірити scopes через /tokens/v2: {exc}")
        return []


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=240) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1024 * 1024):
                if chunk:
                    f.write(chunk)


def resolve_cod_ab_zip_url() -> str:
    r = requests.get(HDX_CKAN_API, params={"id": "cod-ab-ukr"}, timeout=30)
    r.raise_for_status()
    resources = r.json().get("result", {}).get("resources", [])
    for pref in ("shp", "geojson", ""):
        for res in resources:
            url = str(res.get("url", ""))
            tag = f"{url} {res.get('name', '')} {res.get('format', '')}".lower()
            if url.lower().endswith(".zip") and pref in tag and "gdb" not in tag and "emf" not in tag:
                return url
    raise RuntimeError("Не знайдено ZIP-архів у cod-ab-ukr")


def resolve_kontur_url() -> str:
    try:
        r = requests.get(HDX_CKAN_API, params={"id": "kontur-population-ukraine"}, timeout=30)
        r.raise_for_status()
        for res in r.json().get("result", {}).get("resources", []):
            url = str(res.get("url", ""))
            if ".gpkg" in url.lower():
                return url
    except Exception:
        pass
    return "https://geodata-eu-central-1-kontur-public.s3.amazonaws.com/kontur_datasets/kontur_population_UA_20231101.gpkg.gz"


def pick_name_col(columns: list[str], level_tag: str) -> str | None:
    low = {c.lower(): c for c in columns}
    prefs = (f"{level_tag}_ua", f"{level_tag}_name_uk", f"{level_tag}_name1", f"{level_tag}_name", f"{level_tag}_en")
    for cand in prefs:
        if cand in low:
            return low[cand]
    for cl, orig in low.items():
        if level_tag in cl and "pcode" not in cl and "date" not in cl and "lang" not in cl:
            return orig
    return None


def write_clean_geojson(gdf: gpd.GeoDataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        gdf.to_file(path, driver="GeoJSON", COORDINATE_PRECISION=5, RFC7946="YES")
    except Exception:
        gdf.to_file(path, driver="GeoJSON")


def ensure_base_grid() -> gpd.GeoDataFrame:
    if CACHED_BASE_GPKG.exists():
        cached = gpd.read_file(CACHED_BASE_GPKG)
        if len(cached) > 0:
            print(f"[Cache] Завантажено збережену сітку Закарпаття: {len(cached):,} гексагонів.")
            return cached

    print("[HDX] Первинна підготовка сітки H3 Закарпаття (Kontur + COD-AB)...")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHED_BASE_GPKG.parent.mkdir(parents=True, exist_ok=True)

    cod_zip = RAW_DIR / "cod_ab_ukr.zip"
    download_file(resolve_cod_ab_zip_url(), cod_zip)
    cod_extract = RAW_DIR / "cod_ab"
    with zipfile.ZipFile(cod_zip, "r") as zf:
        zf.extractall(cod_extract)

    adm3_list, adm2_list = [], []
    for p in cod_extract.rglob("*"):
        if p.suffix.lower() not in (".shp", ".geojson"):
            continue
        try:
            info = pyogrio.read_info(p)
            gt = str(info.get("geometry_type", "")).lower()
            if "line" in gt or "point" in gt:
                continue
            flds = [str(f).lower() for f in info.get("fields", [])]
            if "adm1_pcode" in flds and "adm3_pcode" in flds:
                adm3_list.append(p)
            elif "adm1_pcode" in flds and "adm2_pcode" in flds:
                adm2_list.append(p)
        except Exception:
            continue

    target_adm = sorted(adm3_list)[0] if adm3_list else sorted(adm2_list)[0]
    adm_raw = gpd.read_file(target_adm)
    adm_raw = adm_raw[adm_raw.geometry.notna() & ~adm_raw.geometry.is_empty].copy()
    adm_raw["geometry"] = adm_raw.geometry.make_valid()
    adm_raw = adm_raw.set_crs("EPSG:4326") if adm_raw.crs is None else adm_raw.to_crs("EPSG:4326")

    cols = list(adm_raw.columns)
    low_cols = {c.lower(): c for c in cols}
    c_adm1, c_adm2 = low_cols["adm1_pcode"], low_cols["adm2_pcode"]
    c_adm2_nm = pick_name_col(cols, "adm2")
    c_adm3_nm = pick_name_col(cols, "adm3")

    mask = adm_raw[c_adm1].map(norm_code).str.startswith("UA21")
    if not mask.any():
        for col in cols:
            if "adm1" in col.lower() and col != "geometry":
                mask = mask | is_zakarpattia_text(adm_raw[col])
    if not mask.any():
        uzh, muk = Point(22.295, 48.621), Point(22.718, 48.442)
        hit = adm_raw[adm_raw.geometry.contains(uzh) | adm_raw.geometry.contains(muk)]
        if not hit.empty:
            mask = adm_raw[c_adm1].astype(str).isin(set(hit[c_adm1].astype(str)))

    adm = adm_raw[mask].copy()
    reps = adm.geometry.representative_point()
    raw_a2 = adm[c_adm2_nm].astype(str) if c_adm2_nm else pd.Series("", index=adm.index)
    adm["ADM1_RAW"] = adm[c_adm1].astype(str)
    adm["ADM2_KEY"] = [canonical_raion(c, n, pt.x, pt.y) for c, n, pt in zip(adm[c_adm2], raw_a2, reps)]
    adm["ADM2_UA"] = [RAION_UA_NAMES.get(k, n) for k, n in zip(adm["ADM2_KEY"], raw_a2)]
    adm["ADM3_UA"] = adm[c_adm3_nm].astype(str) if c_adm3_nm else ""
    print(f"[COD-AB] Полігонів Закарпаття: {len(adm)} | Райони: {sorted(adm['ADM2_KEY'].unique().tolist())}")

    adm_wgs84 = adm[["ADM1_RAW", "ADM2_KEY", "ADM2_UA", "ADM3_UA", "geometry"]].copy()

    kontur_dl, kontur_gpkg = RAW_DIR / "kontur_dl.bin", RAW_DIR / "kontur_ua.gpkg"
    download_file(resolve_kontur_url(), kontur_dl)
    with open(kontur_dl, "rb") as fc:
        is_gz = fc.read(2) == b"\x1f\x8b"
    if is_gz:
        with gzip.open(kontur_dl, "rb") as fi, open(kontur_gpkg, "wb") as fo:
            shutil.copyfileobj(fi, fo)
    else:
        shutil.move(str(kontur_dl), str(kontur_gpkg))

    b4326 = adm_wgs84.total_bounds if len(adm_wgs84) else np.array(ZK_FALLBACK_BBOX)
    kontur_crs = pyogrio.read_info(kontur_gpkg).get("crs") or "EPSG:3857"
    bbox_native = tuple(gpd.GeoSeries([box(*b4326)], crs="EPSG:4326").to_crs(kontur_crs).total_bounds)

    hex_gdf = gpd.read_file(kontur_gpkg, bbox=bbox_native).to_crs("EPSG:4326")
    hex_gdf = hex_gdf[hex_gdf.geometry.notna() & ~hex_gdf.geometry.is_empty].copy()
    hex_gdf["geometry"] = hex_gdf.geometry.make_valid()
    hex_gdf["hex_uid"] = np.arange(len(hex_gdf))

    adm_p = adm_wgs84.to_crs(METRIC_CRS)
    hex_p = hex_gdf[["hex_uid", "geometry"]].to_crs(METRIC_CRS)
    hex_p["hex_area"] = hex_p.geometry.area

    ov = gpd.overlay(hex_p, adm_p, how="intersection", keep_geom_type=False)
    ov["ov_area"] = ov.geometry.area
    ov = ov[ov.groupby("hex_uid")["ov_area"].transform("sum") >= 0.5 * ov["hex_area"]]

    best = ov.sort_values("ov_area", ascending=False).drop_duplicates("hex_uid")
    merged = hex_gdf.merge(best[["hex_uid", "ADM1_RAW", "ADM2_KEY", "ADM2_UA", "ADM3_UA"]], on="hex_uid", how="inner")
    merged["pop_base"] = pd.to_numeric(merged["population"], errors="coerce").fillna(0.0)
    if "h3" not in merged.columns:
        merged["h3"] = merged.index.astype(str)

    base_zak = merged[merged["pop_base"] > 0][["h3", "ADM1_RAW", "ADM2_KEY", "ADM2_UA", "ADM3_UA", "pop_base", "geometry"]].reset_index(drop=True)
    base_zak.to_file(CACHED_BASE_GPKG, driver="GPKG")
    print(f"[Cache] Збережено базову сітку: {len(base_zak):,} населених гексагонів.")
    return base_zak


def fetch_hapi_zk(theme_path: str, known_adm1: set[str]) -> pd.DataFrame:
    app_id = base64.b64encode(f"{APP_NAME}:{APP_EMAIL}".encode("utf-8")).decode("utf-8")
    headers = {"X-HDX-HAPI-APP-IDENTIFIER": app_id, "Accept": "application/json"}
    adm1_candidates = list(dict.fromkeys([*sorted(known_adm1), "UKR.007", "UA21"]))

    query_plans = [
        *[{"admin1_code": c} for c in adm1_candidates],
        {"admin_level": 2},
        {"admin_level": 1},
    ]

    known_norm = {norm_code(x) for x in adm1_candidates}
    for extra in query_plans:
        for pass_in_query in (False, True):
            rows, offset, limit = [], 0, 1000
            bad_schema = False
            try:
                while offset < 30000:
                    params = {"location_code": "UKR", **extra, "limit": limit, "offset": offset}
                    if pass_in_query:
                        params["app_identifier"] = app_id
                    r = requests.get(f"{HAPI_BASE}/{theme_path}", headers=headers, params=params, timeout=40)
                    if r.status_code in (401, 422):
                        bad_schema = True
                        break
                    if not r.ok:
                        break
                    batch = r.json().get("data", [])
                    rows.extend(batch)
                    if len(batch) < limit:
                        break
                    offset += limit
            except Exception:
                break

            if bad_schema:
                continue
            if not rows:
                break

            df = pd.DataFrame(rows)
            m = pd.Series(False, index=df.index)
            if "admin1_code" in df.columns:
                nc = df["admin1_code"].map(norm_code)
                m = m | nc.str.startswith("UA21") | nc.isin(known_norm)
            if "admin1_name" in df.columns:
                m = m | is_zakarpattia_text(df["admin1_name"])
            sub = df[m].copy()
            if not sub.empty:
                print(f"[HAPI] {theme_path} ({extra}): отримано {len(sub)} записів по Закарпаттю.")
                return sub
            break

    print(f"[HAPI] {theme_path}: прямих записів UA21/UKR.007 не повернуто, застосовуємо калібрований профіль ОВА.")
    return pd.DataFrame()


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


def extract_age_shares_from_hapi(bp_df: pd.DataFrame) -> dict[str, float] | None:
    if bp_df.empty or "age_range" not in bp_df.columns or "min_age" not in bp_df.columns:
        return None
    sub = bp_df[bp_df["age_range"].astype(str).str.lower() != "all"].copy()
    if "gender" in sub.columns and (sub["gender"].astype(str).str.lower() == "all").any():
        sub = sub[sub["gender"].astype(str).str.lower() == "all"]
    if sub.empty:
        return None
    te = sub["reference_period_end"].max()
    sub = sub[sub["reference_period_end"] == te]
    buckets = {"age_0_5": 0.0, "age_6_17": 0.0, "age_18_39": 0.0, "age_40_64": 0.0, "age_65_plus": 0.0}
    for _, row in sub.iterrows():
        if pd.isna(row.get("min_age")):
            continue
        a0 = int(row["min_age"])
        a1 = int(row["max_age"]) if pd.notna(row.get("max_age")) else max(a0 + 10, 85)
        per_yr = float(row["population"]) / max(1, a1 - a0 + 1)
        for age in range(a0, a1 + 1):
            if age <= 5:
                buckets["age_0_5"] += per_yr
            elif age <= 17:
                buckets["age_6_17"] += per_yr
            elif age <= 39:
                buckets["age_18_39"] += per_yr
            elif age <= 64:
                buckets["age_40_64"] += per_yr
            else:
                buckets["age_65_plus"] += per_yr
    tot = sum(buckets.values())
    return {k: v / tot for k, v in buckets.items()} if tot > 100_000 else None


def enrich_hexagons(base_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    gdf = base_gdf.reset_index(drop=True).copy()
    known_adm1 = set(gdf["ADM1_RAW"].astype(str).unique()) if "ADM1_RAW" in gdf.columns else {"UA21", "UKR.007"}

    bp_df = fetch_hapi_zk("geography-infrastructure/baseline-population", known_adm1)
    idp_df = fetch_hapi_zk("affected-people/idps", known_adm1)

    raion_w = gdf.groupby("ADM2_KEY")["pop_base"].sum().to_dict()
    tot_w = sum(raion_w.values()) or 1.0
    raion_sh = {k: v / tot_w for k, v in raion_w.items()}

    yearly_idp: dict[int, dict[str, float]] = {}
    if not idp_df.empty and "reference_period_end" in idp_df.columns:
        if "assessment_type" in idp_df.columns and (idp_df["assessment_type"].astype(str).str.upper() == "BA").any():
            idp_df = idp_df[idp_df["assessment_type"].astype(str).str.upper() == "BA"].copy()
        idp_df["year"] = pd.to_datetime(idp_df["reference_period_end"]).dt.year
        for yr, grp in idp_df.groupby("year"):
            if "admin_level" in grp.columns and (grp["admin_level"] == 2).any():
                g2 = grp[grp["admin_level"] == 2].copy()
                g2["rk"] = [canonical_raion(c, n) for c, n in zip(g2.get("admin2_code", ""), g2.get("admin2_name", ""))]
                te = g2["reference_period_end"].max()
                yearly_idp[int(yr)] = g2[g2["reference_period_end"] == te].groupby("rk")["population"].max().astype(float).to_dict()
            else:
                te = grp["reference_period_end"].max()
                tot_i = float(grp[grp["reference_period_end"] == te]["population"].max())
                yearly_idp[int(yr)] = {k: tot_i * sh for k, sh in raion_sh.items()}

    default_idp_2026 = {k: 126_000.0 * raion_sh.get(k, 1 / 6) for k in BASELINE_LOCAL_2022}
    latest_idp = yearly_idp.get(max(yearly_idp), default_idp_2026) if yearly_idp else default_idp_2026

    local_fem = LOCAL_FEM
    local_age = extract_age_shares_from_hapi(bp_df) or LOCAL_AGE.copy()
    local_2022 = BASELINE_LOCAL_2022.copy()

    if not bp_df.empty:
        if "age_range" in bp_df.columns and "gender" in bp_df.columns:
            sex_rows = bp_df[bp_df["age_range"].astype(str).str.lower() == "all"]
            f_sum = float(sex_rows[sex_rows["gender"].astype(str).str.lower() == "f"]["population"].sum())
            m_sum = float(sex_rows[sex_rows["gender"].astype(str).str.lower() == "m"]["population"].sum())
            if (f_sum + m_sum) > 100_000:
                local_fem = round(f_sum / (f_sum + m_sum), 4)

        g_all = bp_df["gender"].astype(str).str.lower() == "all" if "gender" in bp_df.columns else True
        a_all = bp_df["age_range"].astype(str).str.lower() == "all" if "age_range" in bp_df.columns else True
        tot_bp = bp_df[g_all & a_all].copy()
        if not tot_bp.empty:
            te = tot_bp["reference_period_end"].max()
            bp_yr = pd.to_datetime(te).year
            sub_t = tot_bp[tot_bp["reference_period_end"] == te].copy()
            if "admin_level" in sub_t.columns and (sub_t["admin_level"] == 2).any():
                s2 = sub_t[sub_t["admin_level"] == 2].copy()
                s2["rk"] = [canonical_raion(c, n) for c, n in zip(s2.get("admin2_code", ""), s2.get("admin2_name", ""))]
                cand = s2.groupby("rk")["population"].max().astype(float).to_dict()
            else:
                v1 = float(sub_t["population"].max())
                cand = {k: v1 * sh for k, sh in raion_sh.items()}

            if sum(cand.values()) >= 1_050_000:
                if bp_yr <= 2022:
                    local_2022.update(cand)
                else:
                    idp_bp = yearly_idp.get(bp_yr, latest_idp)
                    for k, val in cand.items():
                        local_2022[k] = max(20_000.0, val - float(idp_bp.get(k, 0.0)))

    wave_mult = {2023: 1.22, 2024: 1.09, 2025: 1.03, 2026: 1.00}
    base_sums = gdf.groupby("ADM2_KEY")["pop_base"].transform("sum")
    for yr in (2022, 2023, 2024, 2025, 2026):
        if yr == 2022:
            targets = local_2022.copy()
        else:
            targets = {
                k: bval + (float(yearly_idp[yr].get(k, 0.0)) if yr in yearly_idp else float(latest_idp.get(k, 0.0)) * wave_mult[yr])
                for k, bval in local_2022.items()
            }
        mapped = gdf["ADM2_KEY"].map(targets)
        valid = mapped.notna() & (base_sums > 0)
        raw_s = pd.Series(np.where(valid, gdf["pop_base"] * (mapped / base_sums), gdf["pop_base"]), index=gdf.index)
        col = f"pop_{yr}"
        gdf[col] = raw_s.round().astype(int)
        for code, grp in gdf[valid].groupby("ADM2_KEY"):
            gdf.loc[grp.index, col] = largest_remainder_round(raw_s.loc[grp.index], int(round(targets[code])))

    gdf["population"] = gdf["pop_2026"]
    gdf["delta_22"] = gdf["pop_2026"] - gdf["pop_2022"]
    gdf["idp_est"] = np.maximum(0, gdf["delta_22"])

    pop_arr = gdf["population"].to_numpy(dtype=float)
    idp_r = np.clip(np.divide(gdf["idp_est"].to_numpy(dtype=float), pop_arr, out=np.zeros_like(pop_arr), where=pop_arr > 0), 0.0, 0.65)
    gdf["female"] = np.round(pop_arr * ((1.0 - idp_r) * local_fem + idp_r * IDP_FEM)).astype(int)
    gdf["male"] = gdf["population"] - gdf["female"]

    age_cols = ["age_0_5", "age_6_17", "age_18_39", "age_40_64", "age_65_plus"]
    lw = np.array([local_age[c] for c in age_cols], dtype=float)
    iw = np.array([IDP_AGE[c] for c in age_cols], dtype=float)
    raw_age = pop_arr[:, None] * ((1.0 - idp_r[:, None]) * (lw / lw.sum())[None, :] + idp_r[:, None] * (iw / iw.sum())[None, :])
    fl_age = np.floor(raw_age).astype(int)
    defs = gdf["population"].to_numpy(dtype=int) - fl_age.sum(axis=1)
    order = np.argsort(-(raw_age - fl_age), axis=1)
    fl_age[np.arange(len(gdf))[:, None], order] += (np.arange(len(age_cols))[None, :] < defs[:, None]).astype(int)
    for i, c in enumerate(age_cols):
        gdf[c] = fl_age[:, i]

    return gdf


def extract_props(obj, found: set[str]):
    if isinstance(obj, list):
        if len(obj) >= 2 and obj[0] == "get" and isinstance(obj[1], str):
            found.add(obj[1])
        for x in obj:
            extract_props(x, found)
    elif isinstance(obj, dict):
        if isinstance(obj.get("property"), str):
            found.add(obj["property"])
        for v in obj.values():
            extract_props(v, found)


def discover_mapbox_targets() -> tuple[list[dict], dict, str]:
    r = requests.get(f"https://api.mapbox.com/styles/v1/{MAPBOX_USERNAME}?access_token={MAPBOX_SECRET_TOKEN}", timeout=30)
    r.raise_for_status()
    styles = r.json()
    matched = [s for s in styles if s.get("name", "").strip() == MAPBOX_STYLE_NAME] or [s for s in styles if "population_zk" in s.get("name", "").lower()]
    style_id, style_name = matched[0]["id"], matched[0]["name"]
    owner = matched[0].get("owner") or MAPBOX_USERNAME

    sjson = requests.get(f"https://api.mapbox.com/styles/v1/{owner}/{style_id}?access_token={MAPBOX_SECRET_TOKEN}", timeout=30).json()
    custom_ts = []
    for src in sjson.get("sources", {}).values():
        if src.get("type") == "vector" and "url" in src:
            for tid in src["url"].replace("mapbox://", "").split(","):
                t = tid.strip()
                if t.lower().startswith(f"{owner.lower()}.") and t not in custom_ts:
                    custom_ts.append(t)

    sl_map = {}
    for ts_id in custom_ts:
        for tok in [t for t in (MAPBOX_PUBLIC_TOKEN, MAPBOX_SECRET_TOKEN) if t]:
            tr = requests.get(f"https://api.mapbox.com/v4/{ts_id}.json?access_token={tok}", timeout=30)
            if tr.ok and tr.json().get("vector_layers"):
                for vl in tr.json()["vector_layers"]:
                    nf = [fn for fn, ft in vl.get("fields", {}).items() if "number" in str(ft).lower() and fn.lower() not in ("id", "fid", "gid")]
                    sl_map[vl["id"]] = {"tileset_id": ts_id, "num_fields": nf}
                break

    grouped, ext_layers, int_layers, h_prop = {}, [], [], "population"
    poly_sl_names, pt_sl_names = [], []

    for lyr in sjson.get("layers", []):
        sl = lyr.get("source-layer")
        if not sl or sl not in sl_map:
            continue
        ts_id, lid, ltype = sl_map[sl]["tileset_id"], lyr.get("id"), lyr.get("type", "")
        gkind = "polygon" if ltype in ("fill-extrusion", "fill", "line") else "point"
        if gkind == "polygon" and sl not in poly_sl_names:
            poly_sl_names.append(sl)
        elif gkind == "point" and sl not in pt_sl_names:
            pt_sl_names.append(sl)

        if ltype == "fill-extrusion":
            ext_layers.append(lid)
            int_layers.append(lid)
            hp: set[str] = set()
            extract_props(lyr.get("paint", {}).get("fill-extrusion-height", {}), hp)
            if hp:
                h_prop = next(iter(hp))
        elif ltype in ("circle", "fill"):
            int_layers.append(lid)

        rp: set[str] = set()
        for k in ("paint", "layout", "filter"):
            extract_props(lyr.get(k, {}), rp)
        rp.discard("h3")
        grouped.setdefault(ts_id, {"tileset_id": ts_id, "geom_kind": gkind, "layers": {}})
        if gkind == "polygon":
            grouped[ts_id]["geom_kind"] = "polygon"
        grouped[ts_id]["layers"][sl] = sorted(set(grouped[ts_id]["layers"].get(sl, []) + ["population"] + sl_map[sl]["num_fields"] + list(rp)))

    targets = sorted(
        [{"tileset_id": k, "geom_kind": v["geom_kind"], "layers": [{"source_layer": s, "legacy_num_fields": f} for s, f in v["layers"].items()]} for k, v in grouped.items()],
        key=lambda x: 0 if x["geom_kind"] == "polygon" else 1,
    )
    meta = {
        "style_id": style_id,
        "style_name": style_name,
        "style_url": f"mapbox://styles/{owner}/{style_id}",
        "extrusion_layers": ext_layers,
        "interactive_layers": int_layers,
        "polygon_source_layers": poly_sl_names,
        "point_source_layers": pt_sl_names,
        "base_height_property": h_prop,
    }
    return targets, meta, owner


def get_mapbox_s3_credentials(owner: str) -> dict:
    """Отримує тимчасові S3-ключі Mapbox Uploads API (пробує POST та GET із детальною діагностикою)."""
    cred_url = f"https://api.mapbox.com/uploads/v1/{owner}/credentials?access_token={MAPBOX_SECRET_TOKEN}"
    last_status, last_body = 0, ""

    for method in ("POST", "GET"):
        resp = requests.request(method, cred_url, headers={"Content-Type": "application/json"}, timeout=30)
        last_status, last_body = resp.status_code, resp.text
        try:
            data = resp.json()
            if isinstance(data, dict) and "accessKeyId" in data:
                return data
        except Exception:
            pass

    raise PermissionError(
        f"Mapbox Uploads API (/uploads/v1/{owner}/credentials) повернув HTTP {last_status}: {last_body}. "
        f"Перевірте, чи у секретному токені MAPBOX_SECRET_TOKEN увімкнено галочки UPLOADS:WRITE та UPLOADS:READ!"
    )


def build_and_upload(active_gdf: gpd.GeoDataFrame, target: dict, owner: str):
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    ts_id = target["tileset_id"]
    safe = ts_id.replace(".", "_")
    mbtiles = BUILD_DIR / f"{safe}.mbtiles"
    gdf = active_gdf.copy()
    if target["geom_kind"] == "point":
        gdf["geometry"] = gdf.to_crs(METRIC_CRS).geometry.centroid.to_crs("EPSG:4326")

    named = []
    for li in target["layers"]:
        sl = li["source_layer"]
        sub = gdf[["h3", "ADM2_UA", "ADM3_UA", *EXPORT_NUM_COLS, "geometry"]].copy()
        for lc in li["legacy_num_fields"]:
            if lc not in sub.columns and lc not in ("h3", "ADM2_UA", "ADM3_UA", "geometry"):
                sub[lc] = sub["population"].astype(int)
        gj = BUILD_DIR / f"{safe}_{sl}.geojson"
        write_clean_geojson(sub, gj)
        named.extend(["-L", f"{sl}:{gj}"])

    drop_flag = "--drop-smallest-as-needed" if target["geom_kind"] == "polygon" else "--drop-densest-as-needed"
    subprocess.run(["tippecanoe", "-o", str(mbtiles), "--force", "-Z5", "-z13", drop_flag, *named], check=True)

    creds = get_mapbox_s3_credentials(owner)
    boto3.client(
        "s3",
        aws_access_key_id=creds["accessKeyId"],
        aws_secret_access_key=creds["secretAccessKey"],
        aws_session_token=creds["sessionToken"],
        region_name="us-east-1",
    ).upload_file(str(mbtiles), creds["bucket"], creds["key"])

    up = requests.post(
        f"https://api.mapbox.com/uploads/v1/{owner}?access_token={MAPBOX_SECRET_TOKEN}",
        json={"url": creds["url"], "tileset": ts_id, "name": ts_id.split(".", 1)[-1][:32]},
        timeout=30,
    )
    if not up.ok:
        raise RuntimeError(f"Mapbox Upload ({ts_id}): HTTP {up.status_code} {up.text}")
    uid = up.json()["id"]
    print(f"[Mapbox] Індексація {ts_id} (upload_id: {uid})...")
    for _ in range(90):
        time.sleep(5)
        st = requests.get(f"https://api.mapbox.com/uploads/v1/{owner}/{uid}?access_token={MAPBOX_SECRET_TOKEN}", timeout=30).json()
        if st.get("error"):
            raise RuntimeError(f"Mapbox ({ts_id}): {st['error']}")
        if st.get("complete"):
            print(f"[Mapbox] Успішно оновлено тайлсет {ts_id}!")
            return


def export_live_geojson_bundle(active_gdf: gpd.GeoDataFrame, targets: list[dict]):
    """Зберігає актуальні GeoJSON у cache/ для миттєвої роботи index.html на GitHub Pages."""
    legacy_cols: set[str] = set()
    for t in targets:
        for li in t["layers"]:
            legacy_cols.update(li["legacy_num_fields"])

    hex_out = active_gdf[["h3", "ADM2_UA", "ADM3_UA", *EXPORT_NUM_COLS, "geometry"]].copy()
    for lc in sorted(legacy_cols):
        if lc not in hex_out.columns and lc not in ("h3", "ADM2_UA", "ADM3_UA", "geometry"):
            hex_out[lc] = hex_out["population"].astype(int)

    write_clean_geojson(hex_out, LIVE_HEX_GEOJSON)

    pts_out = hex_out.copy()
    pts_out["geometry"] = pts_out.to_crs(METRIC_CRS).geometry.centroid.to_crs("EPSG:4326")
    write_clean_geojson(pts_out, LIVE_PTS_GEOJSON)
    print(f"[GeoJSON] Збережено живі шари для вебмапи: {LIVE_HEX_GEOJSON} та {LIVE_PTS_GEOJSON}")


def main():
    scopes = inspect_mapbox_secret_token()
    targets, style_meta, owner = discover_mapbox_targets()
    active = enrich_hexagons(ensure_base_grid())
    active = active[active["population"] > 0].to_crs("EPSG:4326").copy()
    print(f"[Готово] Гексагонів: {len(active):,} | 2022: {active['pop_2022'].sum():,} -> 2026: {active['pop_2026'].sum():,} чол.")

    # 1. Завжди зберігаємо GeoJSON-шари в cache/, щоб вебмапа GitHub Pages працювала за будь-яких умов
    export_live_geojson_bundle(active, targets)

    # 2. Оновлюємо векторні тайлсети у Mapbox Studio
    mapbox_tiles_updated = True
    upload_error_msg = ""
    if scopes and "uploads:write" not in scopes:
        mapbox_tiles_updated = False
        upload_error_msg = (
            f"У токені MAPBOX_SECRET_TOKEN відсутній дозвіл 'uploads:write' (наявні: {scopes}). "
            f"Створіть новий Secret token із галочками UPLOADS:WRITE та UPLOADS:READ для перезапису тайлсетів Mapbox."
        )
        print(f"::warning title=Потрібен дозвіл UPLOADS:WRITE у Mapbox::{upload_error_msg}")
    else:
        for idx, t in enumerate(targets):
            try:
                build_and_upload(active, t, owner)
            except Exception as exc:
                if idx == 0:
                    mapbox_tiles_updated = False
                    upload_error_msg = str(exc)
                    print(f"::warning title=Mapbox Uploads API::{upload_error_msg}")
                    break
                print(f"[Mapbox] Попередження для допоміжного шару {t['tileset_id']}: {exc}")

    # 3. Записуємо історію та web_config.json
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    totals = {col: int(active[col].sum()) for col in EXPORT_NUM_COLS}
    totals["hex_count"] = int(len(active))
    SNAPSHOT_LOG_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"timestamp_utc": now_iso, **totals}]).to_csv(SNAPSHOT_LOG_CSV, mode="a", header=not SNAPSHOT_LOG_CSV.exists(), index=False)

    pk = MAPBOX_PUBLIC_TOKEN if MAPBOX_PUBLIC_TOKEN.startswith("pk.") else ""
    cfg_payload = {
        "updated_at": now_iso,
        "mapbox_username": owner,
        "public_token": pk,
        "mapbox_tiles_updated": mapbox_tiles_updated,
        "mapbox_upload_note": upload_error_msg,
        "live_hex_geojson": "./cache/zakarpattia_hex_2026.geojson",
        "live_pts_geojson": "./cache/zakarpattia_pts_2026.geojson",
        **style_meta,
        "totals": totals,
    }
    WEB_CONFIG_JSON.write_text(json.dumps(cfg_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Config] Збережено web_config.json (mapbox_tiles_updated={mapbox_tiles_updated}) та історичний зріз!")


if __name__ == "__main__":
    main()
