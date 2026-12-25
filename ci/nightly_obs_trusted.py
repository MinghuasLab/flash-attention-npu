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
SYSTEM_CA_FILES = ("/etc/ssl/certs/ca-certificates.crt", "/etc/ssl/cert.pem")
WHEEL_NAME = re.compile(
    r"flash_attn_npu-(?P<version>[^-]+)\.dev(?P<date>\d{8})-"
    r"(?P<build>\d+)\.(?P<npu>910|950)-cp312-cp312-linux_(?P<arch>aarch64)\.whl"
)
BUILD_NUMBER_NAME = re.compile(
    r"flash_attn_npu-[^-]+\.dev(?P<date>\d{8})-(?P<build>\d+)"
    r"(?:\.(?:910|950))?-cp312-cp312-linux_aarch64\.whl"
)


def check_response(response, key):
    status = getattr(response, "status", -1)
    if not 200 <= status < 300:
        raise RuntimeError(f"OBS request failed for {key}: {status}")


def obs_ca_file():
    candidates = (
        os.environ.get("OBS_CA_FILE"),
        os.environ.get("SSL_CERT_FILE"),
        *SYSTEM_CA_FILES,
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    raise RuntimeError("Configure an OBS CA bundle in OBS_CA_FILE or SSL_CERT_FILE")


def create_client(endpoint, ak, sk):
    return ObsClient(
        access_key_id=ak,
        secret_access_key=sk,
        server=endpoint,
        ssl_verify=obs_ca_file(),
    )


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


def list_keys(client, bucket, prefix):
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


def next_build_number(client, bucket, date):
    maximum = 0
    for key in list_keys(client, bucket, f"{STAGING_PREFIX}/"):
        match = BUILD_NUMBER_NAME.fullmatch(key.rsplit("/", 1)[-1])
        if match is not None and match.group("date") == date:
            maximum = max(maximum, int(match.group("build")))
    return maximum + 1


def publish_latest(client, bucket, wheels):
    parsed = [WHEEL_NAME.fullmatch(wheel.name) for wheel in wheels]
    if len(parsed) != 2 or any(match is None for match in parsed):
        raise ValueError("Expected one valid Nightly wheel for each NPU")
    if {match.group("npu") for match in parsed} != {"910", "950"}:
        raise ValueError("Expected one 910 Nightly wheel and one 950 Nightly wheel")
    identity = {
        (match.group("version"), match.group("date"), int(match.group("build"))) for match in parsed
    }
    if len(identity) != 1:
        raise ValueError("910 and 950 wheels must come from the same daily build")
    match = parsed[0]
    current = (match.group("date"), int(match.group("build")))
    current_keys = {f"{LATEST_PREFIX}/{wheel.name}" for wheel in wheels}
    for key in list_keys(client, bucket, f"{LATEST_PREFIX}/"):
        match = WHEEL_NAME.fullmatch(key.rsplit("/", 1)[-1])
        if match is None:
            continue
        existing = (match.group("date"), int(match.group("build")))
        if existing > current:
            print("A newer Nightly wheel is already published")
            return

    release_prefix = (
        f"{PUBLISH_PREFIX}/releases/"
        f"{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    )
    for wheel in wheels:
        current_key = f"{LATEST_PREFIX}/{wheel.name}"
        release_key = f"{release_prefix}/{wheel.name}"
        upload_release_wheel(client, bucket, release_key, wheel)
        upload_release_wheel(client, bucket, current_key, wheel)

    for key in list_keys(client, bucket, f"{LATEST_PREFIX}/"):
        if key in current_keys or not key.lower().endswith(".whl"):
            continue
        check_response(client.deleteObject(bucket, key), key)
    print(f"Published obs://{bucket}/{LATEST_PREFIX}/<wheel>")


def upload(directory, publish):
    wheels = [directory] if directory.is_file() else sorted(directory.glob("*.whl"))
    expected = 2 if publish else 1
    if len(wheels) != expected or any(not wheel.is_file() for wheel in wheels):
        raise ValueError(f"Expected {expected} wheel(s) in {directory}, found {len(wheels)}")
    bucket, endpoint = os.environ["OBS_BUCKET"], os.environ["OBS_ENDPOINT"]
    ak, sk = os.environ["OBS_AK"], os.environ["OBS_SK"]
    if not bucket or urlsplit(endpoint).scheme != "https" or not urlsplit(endpoint).hostname:
        raise ValueError("Configure the OBS bucket and HTTPS endpoint")
    if not ak or not sk:
        raise ValueError("Configure the OBS access key and secret key")

    client = create_client(endpoint, ak, sk)
    try:
        if publish:
            publish_latest(client, bucket, wheels)
        else:
            wheel = wheels[0]
            key = f"{STAGING_PREFIX}/{wheel.name}"
            check_response(client.putFile(bucket, key, str(wheel)), key)
            print(f"Uploaded obs://{bucket}/{key}")
    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--next-build-number", metavar="YYYYMMDD")
    args = parser.parse_args()
    if args.next_build_number is not None:
        if args.directory is not None or args.publish:
            parser.error("--next-build-number cannot be combined with a directory or --publish")
        if re.fullmatch(r"\d{8}", args.next_build_number) is None:
            parser.error("--next-build-number must be YYYYMMDD")
        bucket = os.environ["OBS_BUCKET"]
        endpoint = os.environ["OBS_ENDPOINT"]
        ak, sk = os.environ["OBS_AK"], os.environ["OBS_SK"]
        if not bucket or urlsplit(endpoint).scheme != "https" or not urlsplit(endpoint).hostname:
            parser.error("Configure the OBS bucket and HTTPS endpoint")
        if not ak or not sk:
            parser.error("Configure the OBS access key and secret key")
        client = create_client(endpoint, ak, sk)
        try:
            print(next_build_number(client, bucket, args.next_build_number))
        finally:
            client.close()
    else:
        if args.directory is None:
            parser.error("a wheel directory is required")
        upload(args.directory, args.publish)
