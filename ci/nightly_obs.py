"""Upload FlashAttention Nightly wheels to the configured OBS bucket."""

import argparse
import base64
import hashlib
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from obs import ObsClient, PutObjectHeader


STAGING_PREFIX = "pypi/packages/ascend/repos/pypi/nightly/flash-attn-npu"
PUBLISH_PREFIX = "pypi/packages/ascend/repos/pypi/flash-attn-npu"
LATEST_PREFIX = f"{PUBLISH_PREFIX}/latest"
WHEEL_NAME = re.compile(
    r"flash_attn_npu-.*\+nightly(?P<timestamp>\d{14})n(?P<npu>910|950)"
    r"r(?P<run_id>\d+)a(?P<attempt>\d+)"
    r"[^-]*-.*-linux_(?P<arch>aarch64|x86_64)\.whl"
)


def check_response(response, key):
    status = getattr(response, "status", -1)
    if not 200 <= status < 300:
        raise RuntimeError(f"OBS request failed for {key}: {status}")


def upload_release_wheel(client, bucket, key, wheel):
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with wheel.open("rb") as data:
        for block in iter(lambda: data.read(1024 * 1024), b""):
            sha256.update(block)
            md5.update(block)
    size = wheel.stat().st_size
    headers = PutObjectHeader(
        md5=base64.b64encode(md5.digest()).decode("ascii"), contentLength=size
    )
    check_response(client.putFile(bucket, key, str(wheel), headers=headers), key)
    stored = client.getObjectMetadata(bucket, key)
    check_response(stored, key)
    etag = (stored.body.etag or "").strip('"').lower()
    if stored.body.contentLength != size or etag != md5.hexdigest():
        raise RuntimeError(f"Uploaded wheel does not match local file: {key}")
    return {"key": key, "sha256": sha256.hexdigest()}


def list_latest_keys(client, bucket):
    prefix = f"{LATEST_PREFIX}/"
    marker = None
    keys = []
    while True:
        kwargs = {"prefix": prefix, "max_keys": 1000}
        if marker:
            kwargs["marker"] = marker
        response = client.listObjects(bucket, **kwargs)
        check_response(response, prefix)
        body = response.body
        contents = list(getattr(body, "contents", None) or [])
        keys.extend(item.key for item in contents if getattr(item, "key", ""))
        truncated = getattr(body, "isTruncated", False)
        if isinstance(truncated, str):
            truncated = truncated.lower() == "true"
        if not truncated:
            return keys
        next_marker = getattr(body, "nextMarker", None) or (
            getattr(contents[-1], "key", None) if contents else None
        )
        if not next_marker or next_marker == marker:
            raise RuntimeError(f"OBS listing did not provide a valid marker for {prefix}")
        marker = next_marker


def publish_latest(client, bucket, wheels):
    npu = os.environ.get("OBS_NPU", "")
    if npu not in {"910", "950"}:
        raise ValueError("OBS_NPU must be 910 or 950")
    parsed = [WHEEL_NAME.fullmatch(wheel.name) for wheel in wheels]
    if len(parsed) != 1 or parsed[0] is None:
        raise ValueError("Expected one valid Nightly wheel")
    match = parsed[0]
    if match.group("npu") != npu:
        raise ValueError(f"Wheel NPU marker does not match OBS_NPU={npu}")
    run_id = parsed[0].group("run_id")
    attempt = parsed[0].group("attempt")
    if run_id != os.environ["GITHUB_RUN_ID"]:
        raise ValueError("Wheel must come from the same build attempt of this run; rerun the build")

    current = (
        match.group("timestamp"),
        int(match.group("run_id")),
        int(match.group("attempt")),
    )
    wheel = wheels[0]
    current_key = f"{LATEST_PREFIX}/{wheel.name}"
    for key in list_latest_keys(client, bucket):
        match = WHEEL_NAME.fullmatch(key.rsplit("/", 1)[-1])
        if match is None or match.group("npu") != npu:
            continue
        existing = (
            match.group("timestamp"),
            int(match.group("run_id")),
            int(match.group("attempt")),
        )
        if existing > current:
            print("A newer Nightly wheel is already published")
            return

    release_key = f"{PUBLISH_PREFIX}/releases/{run_id}-{attempt}/{wheel.name}"
    upload_release_wheel(client, bucket, release_key, wheel)
    upload_release_wheel(client, bucket, current_key, wheel)

    for key in list_latest_keys(client, bucket):
        match = WHEEL_NAME.fullmatch(key.rsplit("/", 1)[-1])
        if match is None or match.group("npu") != npu:
            continue
        if key == current_key:
            continue
        existing = (
            match.group("timestamp"),
            int(match.group("run_id")),
            int(match.group("attempt")),
        )
        if existing == current:
            raise RuntimeError(f"Conflicting Nightly wheel already exists in latest: {key}")
        if existing < current:
            check_response(client.deleteObject(bucket, key), key)
    print(f"Published obs://{bucket}/{LATEST_PREFIX}/<wheel>")


def upload(directory, publish):
    wheels = [directory] if directory.is_file() else sorted(directory.glob("*.whl"))
    expected = 1
    if len(wheels) != expected or any(not wheel.is_file() for wheel in wheels):
        raise ValueError(f"Expected {expected} wheel(s) in {directory}, found {len(wheels)}")
    bucket, endpoint = os.environ["OBS_BUCKET"], os.environ["OBS_ENDPOINT"]
    ak, sk = os.environ["OBS_AK"], os.environ["OBS_SK"]
    if not bucket or urlsplit(endpoint).scheme != "https" or not urlsplit(endpoint).hostname:
        raise ValueError("Configure the OBS bucket and HTTPS endpoint")
    if not ak or not sk:
        raise ValueError("Configure the OBS access key and secret key")

    client = ObsClient(access_key_id=ak, secret_access_key=sk, server=endpoint, ssl_verify=True)
    try:
        if publish:
            publish_latest(client, bucket, wheels)
        else:
            wheel = wheels[0]
            npu = os.environ.get("OBS_NPU", "")
            if npu not in {"910", "950"}:
                raise ValueError("OBS_NPU must be 910 or 950")
            key = f"{STAGING_PREFIX}/{wheel.name}"
            check_response(client.putFile(bucket, key, str(wheel)), key)
            print(f"Uploaded obs://{bucket}/{key}")
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    upload(args.directory, args.publish)
