import os
import time
import json
import gzip
import shutil
import zipfile
import base64
import subprocess
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
import requests

# ===================== КОНФІГУРАЦІЯ =====================
MAPBOX_USERNAME = os.environ["MAPBOX_USERNAME"].strip()
MAPBOX_SECRET_TOKEN = os.environ["MAPBOX_SECRET_TOKEN"].strip()

# Точна назва вашого стилю з Mapbox Studio (скрипт сам знайде всі його Tileset ID)
MAPBOX_STYLE_NAME = os.getenv("MAPBOX_STYLE_NAME", "Population_ZK_20220630")

# Опціонально: якщо захочете задати Tileset ID вручну замість автопошуку по стилю
MANUAL_HEX_TILESET_ID = None      # напр. f"{MAPBOX_USERNAME}.07qosg..."
MANUAL_HEX_SOURCE_LAYER = None    # напр. "population-hex-07qosg"
MANUAL_PTS_TILESET_ID = None      # напр. f"{MAPBOX_USERNAME}.popdensity..."
MANUAL_PTS_SOURCE_LAYER = None    # напр. "populationdensity"

# Налаштування відкритого гуманітарного API ООН — HDX HAPI v2
APP_NAME = "zakarpattia_ova_population_map"
APP_EMAIL = os.getenv("HAPI_CONTACT_EMAIL", "gis@carpathia.gov.ua").strip()
HAPI_BASE = "https://hapi.humdata.org/api/v2"
HDX_CKAN_API = "https://data.humdata.org/api/3/action/package_show"

CACHED_BASE_GPKG = Path("cache/zakarpattia_base_h3_adm2.gpkg")
RAW_DIR = Path("raw_data")
BUILD_DIR = Path("build")
METRIC_CRS = "EPSG:32634"         # UTM Zone 34N для точних площ і центроїдів Закарпаття
DEFAULT_ZAKARPATTIA_POP = 1_255_000
# ========================================================


def get_hapi_app_identifier() -> str:
    raw = f"{APP_NAME}:{APP_EMAIL}".encode("utf-8")
    return base64.b64encode(raw).decode("utf-8")


def fetch_hapi_endpoint(theme_path: str, extra_params: dict | None = None) -> pd.DataFrame:
    """Посторінково завантажує дані з HDX HAPI v2 із захистом від помилок фільтрації."""
    app_id = get_hapi_app_identifier()
    limit = 1000

    # Спершу пробуємо запит із фільтром admin1_code=UA21, у разі 422 — забираємо по location_code=UKR
    param_attempts = [
        {"location_code": "UKR", "admin1_code": "UA21", **(extra_params or {})},
        {"location_code": "UKR"},
    ]

    for base_params in param_attempts:
        rows = []
        offset = 0
        failed_schema = False
        while True:
            params = {
                **base_params,
                "app_identifier": app_id,
                "output_format": "json",
                "limit": limit,
                "offset": offset,
            }
            resp = requests.get(f"{HAPI_BASE}/{theme_path}", params=params, timeout=45)
            if resp.status_code == 422:
                failed_schema = True
                break
            resp.raise_for_status()
            batch = resp.json().get("data", [])
            rows.extend(batch)
            if len(batch) < limit:
                break
            offset += limit

        if not failed_schema:
            df = pd.DataFrame(rows)
            if not df.empty and "admin1_code" in df.columns:
                df = df[df["admin1_code"] == "UA21"].copy()
            return df

    return pd.DataFrame()


def get_zakarpattia_targets_from_hapi() -> tuple[str, dict[str, float]]:
    """
    Розраховує актуальне населення районів (ADM2) або області (ADM1) з HDX HAPI v2:
    Базова оцінка наявного населення OCHA HPC (humanitarian-needs, status=all)
    + дельта ВПО за останнім раундом МОМ (IOM DTM, idps) без подвійного обліку.
    """
    hn_df = fetch_hapi_endpoint("affected-people/humanitarian-needs")
    idp_df = fetch_hapi_endpoint("affected-people/idps")

    if not hn_df.empty:
        if "population_status" in hn_df.columns:
            all_mask = hn_df["population_status"].astype(str).str.lower() == "all"
            if all_mask.any():
                hn_df = hn_df[all_mask].copy()
        for sec_col in ("sector_code", "sector_name"):
            if sec_col in hn_df.columns:
                sec_mask = hn_df[sec_col].astype(str).str.lower() == "intersectoral"
                if sec_mask.any():
                    hn_df = hn_df[sec_mask].copy()
                    break
        if "category" in hn_df.columns:
            cat_mask = hn_df["category"].astype(str).str.lower().isin(["all", "total", ""]) | hn_df["category"].isna()
            if cat_mask.any():
                hn_df = hn_df[cat_mask].copy()

    if not idp_df.empty and "assessment_type" in idp_df.columns:
        ba_mask = idp_df["assessment_type"].astype(str).str.upper() == "BA"
        if ba_mask.any():
            idp_df = idp_df[ba_mask].copy()

    # 1. Пріоритет: районний рівень (ADM2 — 6 районів Закарпаття)
    if not hn_df.empty and "admin_level" in hn_df.columns and (hn_df["admin_level"] == 2).any():
        adm2_hn = hn_df[hn_df["admin_level"] == 2].copy()
        t0 = adm2_hn["reference_period_start"].max()
        targets = (
            adm2_hn[adm2_hn["reference_period_start"] == t0]
            .groupby("admin2_code")["population"]
            .max()
            .astype(float)
            .to_dict()
        )

        if not idp_df.empty and "admin_level" in idp_df.columns and (idp_df["admin_level"] == 2).any():
            adm2_idp = idp_df[idp_df["admin_level"] == 2].copy()
            t_now = adm2_idp["reference_period_end"].max()
            adm2_idp["dt_diff"] = (
                pd.to_datetime(adm2_idp["reference_period_end"]) - pd.to_datetime(t0)
            ).abs()
            t_base = adm2_idp.loc[adm2_idp["dt_diff"].idxmin(), "reference_period_end"]

            idp_now = adm2_idp[adm2_idp["reference_period_end"] == t_now].groupby("admin2_code")["population"].max()
            idp_base = adm2_idp[adm2_idp["reference_period_end"] == t_base].groupby("admin2_code")["population"].max()

            for code in list(targets.keys()):
                delta = float(idp_now.get(code, 0.0)) - float(idp_base.get(code, 0.0))
                targets[code] = max(1000.0, targets[code] + delta)

        print(f"[HAPI] Отримано районні дані ADM2 ({len(targets)} районів): {sum(targets.values()):,.0f} чол.")
        return "ADM2", targets

    # 2. Каскад на обласний рівень (ADM1 — UA21)
    if not hn_df.empty:
        adm1_hn = hn_df[hn_df["admin_level"] == 1] if "admin_level" in hn_df.columns else hn_df
        if not adm1_hn.empty:
            t0 = adm1_hn["reference_period_start"].max()
            oblast_pop = float(adm1_hn[adm1_hn["reference_period_start"] == t0]["population"].max())

            if not idp_df.empty:
                adm1_idp = idp_df[idp_df["admin_level"] == 1].copy() if "admin_level" in idp_df.columns else idp_df.copy()
                if not adm1_idp.empty:
                    t_now = adm1_idp["reference_period_end"].max()
                    adm1_idp["dt_diff"] = (
                        pd.to_datetime(adm1_idp["reference_period_end"]) - pd.to_datetime(t0)
                    ).abs()
                    t_base = adm1_idp.loc[adm1_idp["dt_diff"].idxmin(), "reference_period_end"]
                    delta = (
                        float(adm1_idp[adm1_idp["reference_period_end"] == t_now]["population"].max())
                        - float(adm1_idp[adm1_idp["reference_period_end"] == t_base]["population"].max())
                    )
                    oblast_pop = max(100_000.0, oblast_pop + delta)

            print(f"[HAPI] Отримано обласний таргет ADM1 (UA21): {oblast_pop:,.0f} чол.")
            return "ADM1", {"UA21": oblast_pop}

    # 3. Перевірка baseline-population як додаткового джерела
    bp_df = fetch_hapi_endpoint("geography-infrastructure/baseline-population")
    if not bp_df.empty:
        if "gender" in bp_df.columns:
            bp_df = bp_df[bp_df["gender"].astype(str).str.lower() == "all"]
        if "age_range" in bp_df.columns:
            bp_df = bp_df[bp_df["age_range"].astype(str).str.lower() == "all"]
        if "admin_level" in bp_df.columns and (bp_df["admin_level"] == 2).any():
            sub = bp_df[bp_df["admin_level"] == 2]
            t_max = sub["reference_period_end"].max()
            targets = sub[sub["reference_period_end"] == t_max].groupby("admin2_code")["population"].max().astype(float).to_dict()
            if targets:
                print(f"[HAPI] Отримано baseline ADM2: {sum(targets.values()):,.0f} чол.")
                return "ADM2", targets

    print(f"[HAPI] Використано резервну оцінку для UA21: {DEFAULT_ZAKARPATTIA_POP:,} чол.")
    return "ADM1", {"UA21": float(DEFAULT_ZAKARPATTIA_POP)}


def download_file(url: str, dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            shutil.copyfileobj(r.raw, f)


def resolve_hdx_resource_url(package_id: str, suffixes: tuple[str, ...]) -> str:
    """Знаходить актуальне посилання на файл у датасеті HDX через CKAN API."""
    resp = requests.get(HDX_CKAN_API, params={"id": package_id}, timeout=30)
    resp.raise_for_status()
    resources = resp.json().get("result", {}).get("resources", [])
    for suf in suffixes:
        for res in resources:
            url = res.get("url", "")
            name = res.get("name", "")
            if url.lower().endswith(suf) or name.lower().endswith(suf):
                return url
    raise RuntimeError(f"Не знайдено ресурс {suffixes} у пакеті HDX '{package_id}'")


def ensure_base_grid() -> gpd.GeoDataFrame:
    """Завантажує з HDX Kontur Population + межі районів COD-AB та кешує сітку H3 Закарпаття."""
    if CACHED_BASE_GPKG.exists():
        print(f"[Cache] Завантажуємо готову базову сітку H3 із {CACHED_BASE_GPKG}")
        return gpd.read_file(CACHED_BASE_GPKG)

    print("[HDX] Перший запуск: завантажуємо межі районів COD-AB Ukraine та Kontur Population...")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHED_BASE_GPKG.parent.mkdir(parents=True, exist_ok=True)

    # 1. Завантажуємо офіційні межі районів України (cod-ab-ukr)
    cod_url = resolve_hdx_resource_url("cod-ab-ukr", (".geojson.zip", ".shp.zip"))
    cod_zip = RAW_DIR / "cod_ab_ukr.zip"
    download_file(cod_url, cod_zip)

    cod_extract = RAW_DIR / "cod_ab"
    with zipfile.ZipFile(cod_zip, "r") as zf:
        zf.extractall(cod_extract)

    adm2_files = [
        p for p in cod_extract.rglob("*")
        if p.suffix.lower() in (".geojson", ".shp")
        and ("admin2" in p.stem.lower() or "adm2" in p.stem.lower())
    ]
    if not adm2_files:
        raise FileNotFoundError("У архіві cod-ab-ukr не знайдено шар районів (admin2 / adm2).")

    adm2_raw = gpd.read_file(adm2_files[0])
    col_map = {c.lower(): c for c in adm2_raw.columns}

    c_adm1 = col_map.get("adm1_pcode")
    c_adm2 = col_map.get("adm2_pcode")
    c_name = col_map.get("adm2_name1") or col_map.get("adm2_ua") or col_map.get("adm2_name")
    if not (c_adm1 and c_adm2):
        raise KeyError(f"Невідома схема колонок COD-AB: {list(adm2_raw.columns)}")

    adm2 = adm2_raw[adm2_raw[c_adm1] == "UA21"].copy()
    adm2["ADM1_PCODE"] = adm2[c_adm1].astype(str)
    adm2["ADM2_PCODE"] = adm2[c_adm2].astype(str)
    adm2["ADM2_UA"] = adm2[c_name].astype(str) if c_name else adm2["ADM2_PCODE"]
    adm2_wgs84 = adm2[["ADM1_PCODE", "ADM2_PCODE", "ADM2_UA", "geometry"]].to_crs("EPSG:4326")

    # 2. Завантажуємо Kontur Population Ukraine (.gpkg.gz)
    try:
        kontur_url = resolve_hdx_resource_url("kontur-population-ukraine", (".gpkg.gz", ".gpkg"))
    except Exception:
        kontur_url = "https://geodata-eu-central-1-kontur-public.s3.amazonaws.com/kontur_datasets/kontur_population_UA_20231101.gpkg.gz"

    kontur_gpkg = RAW_DIR / "kontur_ua.gpkg"
    if kontur_url.lower().endswith(".gz"):
        kontur_gz = RAW_DIR / "kontur_ua.gpkg.gz"
        download_file(kontur_url, kontur_gz)
        with gzip.open(kontur_gz, "rb") as f_in, open(kontur_gpkg, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
    else:
        download_file(kontur_url, kontur_gpkg)

    # Kontur зберігається в EPSG:3857 — переводимо bbox Закарпаття у нативну проєкцію файлу перед читанням
    kontur_crs = pyogrio.read_info(kontur_gpkg).get("crs") or "EPSG:3857"
    bbox_native = tuple(adm2_wgs84.to_crs(kontur_crs).total_bounds)
    hex_gdf = gpd.read_file(kontur_gpkg, bbox=bbox_native).to_crs("EPSG:4326")
    hex_gdf["hex_uid"] = np.arange(len(hex_gdf))

    # 3. Прив'язуємо цілі гексагони до районів за найбільшою площею перекриття (без розрізання шестикутників)
    adm_p = adm2_wgs84.to_crs(METRIC_CRS)
    hex_p = hex_gdf[["hex_uid", "geometry"]].to_crs(METRIC_CRS)
    hex_p["hex_area"] = hex_p.geometry.area

    ov = gpd.overlay(hex_p, adm_p, how="intersection")
    ov["ov_area"] = ov.geometry.area
    in_ua21_area = ov.groupby("hex_uid")["ov_area"].transform("sum")
    ov = ov[in_ua21_area >= 0.5 * ov["hex_area"]]

    best_adm = ov.sort_values("ov_area", ascending=False).drop_duplicates("hex_uid")
    merged = hex_gdf.merge(
        best_adm[["hex_uid", "ADM1_PCODE", "ADM2_PCODE", "ADM2_UA"]],
        on="hex_uid",
        how="inner",
    )
    merged["pop_base"] = merged["population"].astype(float)
    keep_cols = [c for c in ["h3", "ADM1_PCODE", "ADM2_PCODE", "ADM2_UA", "pop_base", "geometry"] if c in merged.columns]
    base_zak = merged[merged["pop_base"] > 0][keep_cols].copy()

    base_zak.to_file(CACHED_BASE_GPKG, driver="GPKG")
    print(f"[Cache] Збережено базову сітку Закарпаття: {len(base_zak):,} населених гексагонів.")
    return base_zak


def extract_style_properties(obj, found: set[str]):
    """Рекурсивно знаходить імена полів даних у виразах Mapbox GL (['get', 'field'] або {'property': 'field'})."""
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


def discover_mapbox_targets() -> list[dict]:
    """
    Автоматично читає стиль Population_ZK_20220630 у Mapbox і визначає точні Tileset ID,
    назви source-layer, тип геометрії (polygon / point) та числові атрибути.
    """
    if MANUAL_HEX_TILESET_ID and MANUAL_HEX_SOURCE_LAYER:
        targets = [{
            "tileset_id": MANUAL_HEX_TILESET_ID,
            "geom_kind": "polygon",
            "layers": [{"source_layer": MANUAL_HEX_SOURCE_LAYER, "num_fields": ["population"]}],
            "minzoom": 4,
            "maxzoom": 13,
        }]
        if MANUAL_PTS_TILESET_ID and MANUAL_PTS_SOURCE_LAYER:
            targets.append({
                "tileset_id": MANUAL_PTS_TILESET_ID,
                "geom_kind": "point",
                "layers": [{"source_layer": MANUAL_PTS_SOURCE_LAYER, "num_fields": ["population"]}],
                "minzoom": 4,
                "maxzoom": 13,
            })
        return targets

    # 1. Знаходимо ID стилю Population_ZK_20220630
    styles_url = f"https://api.mapbox.com/styles/v1/{MAPBOX_USERNAME}?access_token={MAPBOX_SECRET_TOKEN}"
    st_resp = requests.get(styles_url, timeout=30)
    if st_resp.status_code in (401, 403):
        raise PermissionError(
            "Токен MAPBOX_SECRET_TOKEN не має прав styles:list / styles:read. "
            "Увімкніть scopes: styles:list, styles:read, uploads:read, uploads:write у Mapbox!"
        )
    st_resp.raise_for_status()

    styles = st_resp.json()
    matched = [s for s in styles if s.get("name") == MAPBOX_STYLE_NAME]
    if not matched:
        matched = [s for s in styles if "population_zk" in s.get("name", "").lower()]
    if not matched:
        available = [s.get("name") for s in styles]
        raise LookupError(f"Стиль '{MAPBOX_STYLE_NAME}' не знайдено. Доступні стилі: {available}")

    style_id = matched[0]["id"]
    print(f"[Mapbox] Знайдено стиль '{matched[0]['name']}' (ID: {style_id})")

    # 2. Завантажуємо JSON стилю та витягуємо всі користувацькі Tileset ID
    detail_url = f"https://api.mapbox.com/styles/v1/{MAPBOX_USERNAME}/{style_id}?access_token={MAPBOX_SECRET_TOKEN}"
    style_json = requests.get(detail_url, timeout=30).json()

    user_prefix = f"{MAPBOX_USERNAME.lower()}."
    custom_tilesets = []
    for src in style_json.get("sources", {}).values():
        if src.get("type") == "vector" and "url" in src:
            raw_ids = src["url"].replace("mapbox://", "").split(",")
            for ts_id in raw_ids:
                ts_clean = ts_id.strip()
                if ts_clean.lower().startswith(user_prefix) and ts_clean not in custom_tilesets:
                    custom_tilesets.append(ts_clean)

    if not custom_tilesets:
        raise RuntimeError(f"У стилі '{MAPBOX_STYLE_NAME}' не знайдено власних векторних тайлсетів {MAPBOX_USERNAME}.*")

    # 3. Читаємо TileJSON кожного власного тайлсета, щоб дізнатися його source-layer та поля
    source_layer_map = {}
    for ts_id in custom_tilesets:
        tj_url = f"https://api.mapbox.com/v4/{ts_id}.json?access_token={MAPBOX_SECRET_TOKEN}"
        tj_resp = requests.get(tj_url, timeout=30)
        tj_resp.raise_for_status()
        tj = tj_resp.json()
        for vl in tj.get("vector_layers", []):
            num_fields = [
                fname for fname, ftype in vl.get("fields", {}).items()
                if "number" in str(ftype).lower()
                and fname.lower() not in ("id", "fid", "gid", "ogc_fid", "osm_id")
            ]
            source_layer_map[vl["id"]] = {
                "tileset_id": ts_id,
                "num_fields": num_fields,
                "minzoom": vl.get("minzoom", 4),
                "maxzoom": vl.get("maxzoom", 13),
            }

    # 4. Зіставляємо шари стилю (3D-гексагони vs точкові центроїди / heatmap)
    grouped_targets: dict[str, dict] = {}
    for lyr in style_json.get("layers", []):
        sl = lyr.get("source-layer")
        if not sl or sl not in source_layer_map:
            continue

        meta = source_layer_map[sl]
        ts_id = meta["tileset_id"]
        ltype = lyr.get("type", "")
        layer_geom = "polygon" if ltype in ("fill-extrusion", "fill", "line") else "point"

        ref_props: set[str] = set()
        extract_style_properties(lyr.get("paint", {}), ref_props)
        extract_style_properties(lyr.get("layout", {}), ref_props)
        extract_style_properties(lyr.get("filter", []), ref_props)
        ref_props.discard("h3")

        all_num_fields = sorted(set(["population"] + meta["num_fields"] + list(ref_props)))

        if ts_id not in grouped_targets:
            grouped_targets[ts_id] = {
                "tileset_id": ts_id,
                "geom_kind": layer_geom,
                "layers": {},
                "minzoom": min(4, int(meta["minzoom"])),
                "maxzoom": max(13, min(14, int(meta["maxzoom"]))),
            }
        else:
            # Якщо один тайлсет використовується і для 3D-полігонів, і для підписів — зберігаємо полігони
            if layer_geom == "polygon":
                grouped_targets[ts_id]["geom_kind"] = "polygon"

        existing_fields = grouped_targets[ts_id]["layers"].get(sl, [])
        grouped_targets[ts_id]["layers"][sl] = sorted(set(existing_fields + all_num_fields))

    results = []
    for ts_id, info in grouped_targets.items():
        layers_list = [{"source_layer": sl, "num_fields": flds} for sl, flds in info["layers"].items()]
        results.append({**info, "layers": layers_list})
        print(f"[Mapbox] Ціль оновлення: {ts_id} | тип: {info['geom_kind']} | шари: {layers_list}")

    return results


def largest_remainder_round(series: pd.Series, target_sum: int) -> pd.Series:
    """Цілочисельне округлення зі збереженням точної суми населення по кожному району."""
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


def build_mbtiles_for_target(base_active: gpd.GeoDataFrame, target: dict) -> Path:
    """Генерує .mbtiles із точними іменами source-layer та атрибутами старого стилю."""
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = target["tileset_id"].replace(".", "_")
    mbtiles_path = BUILD_DIR / f"{safe_name}.mbtiles"

    gdf = base_active.copy()
    if target["geom_kind"] == "point":
        gdf["geometry"] = gdf.to_crs(METRIC_CRS).geometry.centroid.to_crs("EPSG:4326")

    named_layer_args = []
    for lyr_info in target["layers"]:
        sl_name = lyr_info["source_layer"]
        layer_gdf = gdf[["h3", "ADM2_UA", "population", "geometry"]].copy()
        for num_col in lyr_info["num_fields"]:
            if num_col not in ("h3", "ADM2_UA", "geometry"):
                layer_gdf[num_col] = layer_gdf["population"].astype(int)

        geojson_path = BUILD_DIR / f"{safe_name}_{sl_name}.geojson"
        layer_gdf.to_file(
            geojson_path,
            driver="GeoJSON",
            lco={"RFC7946": "YES", "COORDINATE_PRECISION": "5"},
        )
        named_layer_args.extend(["-L", f"{sl_name}:{geojson_path}"])

    cmd = [
        "tippecanoe",
        "-o", str(mbtiles_path),
        "--force",
        f"-Z{target['minzoom']}",
        f"-z{target['maxzoom']}",
        "--no-feature-limit",
        "--no-tile-size-limit",
        *named_layer_args,
    ]
    subprocess.run(cmd, check=True)
    return mbtiles_path


def overwrite_mapbox_tileset(mbtiles_path: Path, tileset_id: str):
    """Завантажує .mbtiles на S3-стейджинг Mapbox та перезаписує існуючий Tileset ID."""
    cred_url = f"https://api.mapbox.com/uploads/v1/{MAPBOX_USERNAME}/credentials?access_token={MAPBOX_SECRET_TOKEN}"
    cred_resp = requests.post(cred_url, timeout=30)
    cred_resp.raise_for_status()
    creds = cred_resp.json()

    s3 = boto3.client(
        "s3",
        aws_access_key_id=creds["accessKeyId"],
        aws_secret_access_key=creds["secretAccessKey"],
        aws_session_token=creds["sessionToken"],
        region_name="us-east-1",
    )
    s3.upload_file(str(mbtiles_path), creds["bucket"], creds["key"])

    upload_url = f"https://api.mapbox.com/uploads/v1/{MAPBOX_USERNAME}?access_token={MAPBOX_SECRET_TOKEN}"
    short_title = tileset_id.split(".", 1)[-1][:32]
    up_resp = requests.post(
        upload_url,
        json={"url": creds["url"], "tileset": tileset_id, "name": short_title},
        timeout=30,
    )
    up_resp.raise_for_status()
    upload_id = up_resp.json()["id"]
    print(f"[Mapbox] Розпочато обробку {tileset_id} (upload_id: {upload_id})...")

    status_url = f"https://api.mapbox.com/uploads/v1/{MAPBOX_USERNAME}/{upload_id}?access_token={MAPBOX_SECRET_TOKEN}"
    for _ in range(80):
        time.sleep(5)
        st = requests.get(status_url, timeout=30).json()
        if st.get("error"):
            raise RuntimeError(f"Помилка Mapbox Upload ({tileset_id}): {st['error']}")
        if st.get("complete"):
            print(f"[Mapbox] Тайлсет {tileset_id} успішно оновлено!")
            return

    raise TimeoutError(f"Час очікування обробки {tileset_id} у Mapbox вичерпано.")


def main():
    mapbox_targets = discover_mapbox_targets()
    gdf = ensure_base_grid()
    level, pop_targets = get_zakarpattia_targets_from_hapi()

    group_col = "ADM2_PCODE" if level == "ADM2" else "ADM1_PCODE"
    gdf["target_total"] = gdf[group_col].map(pop_targets)
    base_sums = gdf.groupby(group_col)["pop_base"].transform("sum")

    valid = gdf["target_total"].notna() & (base_sums > 0)
    gdf["pop_raw"] = np.where(
        valid,
        gdf["pop_base"] * (gdf["target_total"] / base_sums),
        gdf["pop_base"],
    )

    gdf["population"] = gdf["pop_raw"].round().astype(int)
    for code, grp in gdf[valid].groupby(group_col):
        gdf.loc[grp.index, "population"] = largest_remainder_round(grp["pop_raw"], int(round(pop_targets[code])))

    if "h3" not in gdf.columns:
        gdf["h3"] = gdf.index.astype(str)

    active = gdf[gdf["population"] > 0][["h3", "ADM2_UA", "population", "geometry"]].to_crs("EPSG:4326")
    print(f"[Re-weighting] Готово! Активних гексагонів: {len(active):,} | Сумарне населення: {active['population'].sum():,} чол.")

    for target in mapbox_targets:
        mbtiles_file = build_mbtiles_for_target(active, target)
        overwrite_mapbox_tileset(mbtiles_file, target["tileset_id"])


if __name__ == "__main__":
    main()
