from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "physionet-open"
PREFIX = "challenge-2019/"


def download(data_dir="data"):
    """Download the PhysioNet/CinC 2019 .psv files into data_dir (skips existing)."""
    s3 = boto3.client("s3", region_name="us-east-1", config=Config(signature_version=UNSIGNED))

    keys = [
        o["Key"]
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=PREFIX)
        for o in page.get("Contents", [])
        if o["Key"].endswith(".psv")
    ]
    print(f"{len(keys)} .psv files on S3")

    def get(key):
        dest = Path(data_dir) / key
        if dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(BUCKET, key, str(dest))
        print(f"downloaded {key}")

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, keys))
