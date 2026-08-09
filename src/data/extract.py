# -*- coding: utf-8 -*-
"""
Data extraction module — Sentinel-3 OLCI Level-1 EFR from CDSE.

Downloads Sentinel-3 OL_1_EFR products from the Copernicus Data Space
Ecosystem (CDSE) using OAuth2 password-grant authentication.

Environment variables (set in .env or shell before running):
    DATA_API_USERNAME   CDSE username (Copernicus account e-mail)
    DATA_API_PASSWORD   CDSE password

Usage (CLI):
    python src/data/extract.py --output_dir data/raw

    All query parameters default to values in configs/data.yaml.
    Individual settings can be overridden on the command line.

Or call main() programmatically from the Airflow DAG
(airflow/dags/ml_pipeline_dag.py).
"""

import os
import uuid
import zipfile
from pathlib import Path

import requests

# ---------------------------------------------------------------------------
# CDSE endpoints
# ---------------------------------------------------------------------------
TOKEN_URL = (
    "https://identity.dataspace.copernicus.eu/auth/realms/CDSE" "/protocol/openid-connect/token"
)
CATALOGUE_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD_URL = "https://download.dataspace.copernicus.eu/odata/v1/Products"


# ---------------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------------


def get_access_token(username, password):
    """
    Obtain an OAuth2 bearer token from CDSE using the password grant.

    Parameters
    ----------
    username : str
        Copernicus account e-mail (DATA_API_USERNAME).
    password : str
        Copernicus account password (DATA_API_PASSWORD).

    Returns
    -------
    str
        Bearer token valid for ~10 minutes.
    """
    data = {
        "grant_type": "password",
        "username": username,
        "password": password,
        "client_id": "cdse-public",
    }
    response = requests.post(TOKEN_URL, data=data, timeout=30)
    response.raise_for_status()
    return response.json()["access_token"]


# ---------------------------------------------------------------------------
# Product discovery
# ---------------------------------------------------------------------------


def search_products(
    start_date,
    end_date,
    token,
    collection="SENTINEL-3",
    product_type="OL_1_EFR",
    roi_polygon=None,
    product_name=None,
    **_filters,
):
    """
    Query the CDSE OData catalogue for Sentinel-3 OL_1_EFR products.

    Parameters
    ----------
    start_date, end_date : str
        Date range in YYYY-MM-DD format.
    token : str
        Bearer token from get_access_token().
    collection : str
        Satellite collection, e.g. "SENTINEL-3".
    product_type : str
        Product type identifier, e.g. "OL_1_EFR".
    roi_polygon : str or None
        WKT POLYGON string for spatial filtering.  Pass None to skip.
    product_name : str or None
        Product name used to pin a specific scene (without .SEN3 extension).
        The sensing-start timestamp is extracted from the name and used with a
        contains() filter so that any processing baseline (NRT, reprocessed, etc.)
        of the same scene is matched.  This avoids "0 results" when CDSE has
        replaced an older processing baseline with a newer reprocessed version.
        Example: 'S3A_OL_1_EFR____20180307T054004_..._LN1_O_NT_002' will match
                 'S3A_OL_1_EFR____20180307T054004_..._MAR_R_NT_004' as well.

    Returns
    -------
    list of dict
        Each dict has at least 'Id' and 'Name' keys.
    """
    # Build OData $filter expression
    if product_name:
        # Extract the sensing-start timestamp from the product name so we can
        # use contains() instead of an exact Name eq match.  CDSE frequently
        # replaces older NRT products with reprocessed baselines; the sensing
        # start (YYYYMMDDTHHMMSS after the '____' separator) uniquely identifies
        # the scene regardless of which processing baseline is available.
        _clean = product_name.replace(".SEN3", "")
        if "____" in _clean:
            _sensing_start = _clean.split("____")[1][:15]  # 'YYYYMMDDTHHMMSS'
        else:
            _sensing_start = _clean[:15]
        filters = [
            f"Collection/Name eq '{collection}'",
            f"contains(Name,'{product_type}')",
            f"contains(Name,'{_sensing_start}')",
        ]
        print(f"  Searching for scene with sensing start: {_sensing_start}")
    else:
        filters = [
            f"Collection/Name eq '{collection}'",
            f"contains(Name,'{product_type}')",
            f"ContentDate/Start ge {start_date}T00:00:00.000Z",
            f"ContentDate/Start le {end_date}T23:59:59.999Z",
        ]
    if roi_polygon and not product_name:
        filters.append(f"OData.CSC.Intersects(area=geography'SRID=4326;{roi_polygon}')")

    params = {
        "$filter": " and ".join(filters),
        "$orderby": "ContentDate/Start asc",
        "$top": 100,
    }
    headers = {"Authorization": f"Bearer {token}"}
    response = requests.get(CATALOGUE_URL, params=params, headers=headers, timeout=60)
    response.raise_for_status()

    products = response.json().get("value", [])
    print(f"Found {len(products)} product(s) for {start_date} → {end_date}")
    return products


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def download_product(product_id, name, output_dir, token):
    """
    Download one Sentinel-3 product ZIP and extract its .SEN3 directory.

    Skips the download if the .SEN3 folder already exists (idempotent).

    Parameters
    ----------
    product_id : str
        CDSE product UUID returned by search_products().
    name : str
        Product name (used to derive the .SEN3 directory name).
    output_dir : str
        Local directory where products are extracted.
    token : str
        Bearer token from get_access_token().

    Returns
    -------
    str
        Path to the extracted .SEN3 directory.
    """
    # CDSE delivers products as ZIP files containing a single .SEN3 directory
    sen3_name = name if name.endswith(".SEN3") else f"{name}.SEN3"
    extract_path = os.path.join(output_dir, sen3_name)

    if os.path.exists(extract_path):
        print(f"Already exists, skipping: {sen3_name}")
        return extract_path

    tmp_path = os.path.join(output_dir, f"{uuid.uuid4().hex[:8]}.zip.tmp")
    url = f"{DOWNLOAD_URL}({product_id})/$value"
    headers = {"Authorization": f"Bearer {token}"}

    print(f"Downloading {name} ...")
    with requests.get(url, headers=headers, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    fh.write(chunk)

    print(f"Extracting {tmp_path} ...")
    with zipfile.ZipFile(tmp_path, "r") as zf:
        zf.extractall(output_dir)
    try:
        os.remove(tmp_path)
    except OSError:
        pass

    print(f"Extracted to: {extract_path}")
    return extract_path


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def main(
    username,
    password,
    output_dir,
    start_date,
    end_date,
    collection="SENTINEL-3",
    product_type="OL_1_EFR",
    roi_polygon=None,
    product_name=None,
):
    """
    Authenticate, discover, and download all matching Sentinel-3 products.

    Called by src/data/ingest_data.py and by the Airflow ingest_data task.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    print("Authenticating with CDSE ...")
    token = get_access_token(username, password)

    products = search_products(
        start_date,
        end_date,
        token,
        collection=collection,
        product_type=product_type,
        roi_polygon=roi_polygon,
        product_name=product_name,
    )
    if not products:
        print("No products found for the given criteria.  Check your query parameters.")
        return

    for product in products:
        product_id = product.get("Id")
        name = product.get("Name", f"product_{product_id}")
        download_product(product_id, name, output_dir, token)

    print("Download complete.")


if __name__ == "__main__":
    import argparse
    import sys
    from pathlib import Path as _Path

    # Make project root importable when running as a script
    _ROOT = _Path(__file__).resolve().parent.parent.parent
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

    # Load .env if present
    try:
        from dotenv import load_dotenv

        load_dotenv(_ROOT / ".env")
    except ImportError:
        pass

    from src.utils.config_loader import load_config

    _cfg = load_config()
    _query = _cfg.get("query", {})
    _ing = _cfg.get("ingestion", {})

    parser = argparse.ArgumentParser(
        description="Download Sentinel-3 OL_1_EFR products from CDSE into data/raw/."
    )
    parser.add_argument("--username", default=None, help="Override DATA_API_USERNAME env var")
    parser.add_argument("--password", default=None, help="Override DATA_API_PASSWORD env var")
    parser.add_argument(
        "--output_dir",
        default="data/raw",
        help="Local directory to store raw .SEN3 downloads (default: data/raw)",
    )
    parser.add_argument(
        "--start_date",
        default=_query.get("start_date", "2018-03-07"),
        help="Query start date YYYY-MM-DD (default: from configs/data.yaml)",
    )
    parser.add_argument(
        "--end_date",
        default=_query.get("end_date", "2018-03-07"),
        help="Query end date YYYY-MM-DD (default: from configs/data.yaml)",
    )
    parser.add_argument("--collection", default=_query.get("collection", "SENTINEL-3"))
    parser.add_argument("--product_type", default=_query.get("product_type", "OL_1_EFR"))
    parser.add_argument(
        "--product_name",
        default=_query.get("product_name"),
        help="Pin a specific scene by product name (optional; "
        "sensing-start timestamp is used with contains() filter)",
    )
    parser.add_argument(
        "--roi",
        default=_query.get("roi_polygon"),
        help="WKT POLYGON for spatial filtering (optional)",
    )

    args = parser.parse_args()

    def _resolve_cred(cli_val, env_name):
        val = cli_val or os.environ.get(env_name)
        if not val:
            raise ValueError(
                f"Required credential '{env_name}' missing. "
                "Provide via CLI or environment variable."
            )
        return val

    main(
        username=_resolve_cred(args.username, "DATA_API_USERNAME"),
        password=_resolve_cred(args.password, "DATA_API_PASSWORD"),
        output_dir=args.output_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        collection=args.collection,
        product_type=args.product_type,
        roi_polygon=args.roi,
        product_name=args.product_name,
    )
