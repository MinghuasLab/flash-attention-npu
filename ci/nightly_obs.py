"""Upload FlashAttention Nightly wheels to the configured OBS bucket."""

import argparse
import base64
import hashlib
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from obs import ObsClient, PutObjectHeader


STAGING_PREFIX = "pypi/packages/ascend/repos/pypi/nightly/flash-attention-npu"
PUBLISH_PREFIX = "pypi/packages/ascend/repos/pypi/flash-attn-npu"
LATEST = f"{PUBLISH_PREFIX}/latest/buildinfo.json"
WHEEL_NAME = re.compile(r"flash_attn_npu-.*\+nightly(\d+)a(\d+)-.*-linux_(aarch64|x86_64)\.whl")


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


def publish_latest(client, bucket, wheels):
    parsed = [WHEEL_NAME.fullmatch(wheel.name) for wheel in wheels]
    if any(match is None for match in parsed) or {match[3] for match in parsed} != {
        "aarch64",
        "x86_64",
    }:
        raise ValueError("Expected one aarch64 Nightly wheel and one x86_64 Nightly wheel")
    run_id, attempt = parsed[0][1], parsed[0][2]
    if run_id != os.environ["GITHUB_RUN_ID"] or any(
        match.group(1, 2) != (run_id, attempt) for match in parsed
    ):
        raise ValueError(
            "Wheels must come from the same build attempt of this run; rerun both builds"
        )

    run_number = int(os.environ["GITHUB_RUN_NUMBER"])
    current = client.getObject(bucket, LATEST, loadStreamInMemory=True)
    if getattr(current, "errorCode", None) != "NoSuchKey":
        check_response(current, LATEST)
        previous = json.loads(current.body.buffer)
        if (previous["run_number"], previous["build_attempt"]) > (run_number, int(attempt)):
            print("A newer Nightly batch is already published")
            return

    entries = {}
    for wheel, match in zip(wheels, parsed):
        key = f"{PUBLISH_PREFIX}/releases/{run_id}-{attempt}/{wheel.name}"
        entries[match[3]] = upload_release_wheel(client, bucket, key, wheel)

    # One object changes only after both wheels can be read back. Consumers use
    # its exact keys and must not choose the two architectures independently.
    manifest = {
        "run_id": int(run_id),
        "run_number": run_number,
        "build_attempt": int(attempt),
        "commit": os.environ["GITHUB_SHA"],
        "wheels": entries,
    }
    check_response(
        client.putContent(
            bucket,
            LATEST,
            content=json.dumps(manifest, indent=2) + "\n",
            headers=PutObjectHeader(contentType="application/json"),
            extensionHeaders={"Cache-Control": "no-cache"},
        ),
        LATEST,
    )
    print(f"Published obs://{bucket}/{LATEST}")


def upload(directory, publish):
    wheels = sorted(directory.glob("*.whl"))
    expected = 2 if publish else 1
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
