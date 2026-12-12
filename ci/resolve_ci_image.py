# Copyright (c) 2026, Minghua Shen.

"""Resolve a weekly CANN base and matched CPU PyTorch / TorchNPU wheels."""

import argparse
import datetime
import gzip
import hashlib
import json
import re
import sys
import time
from http.client import IncompleteRead
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import Request, urlopen

REGISTRY = "swr.cn-north-12.myhuaweicloud.com"
REPO = "atlas_inference/cann"
BASE = f"https://{REGISTRY}/v2/{REPO}"
CPU_INDEX = "https://download.pytorch.org/whl/cpu/torch/"
TARGETS = {"910b": ("aarch64", "arm64"), "950": ("x86_64", "amd64")}
INDEX_TYPES = (
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.index.v1+json",
)


def fetch(url, **headers):
    request = Request(url, headers={"Accept-Encoding": "gzip", **headers})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response:
                data = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                return data, response.headers
        except (OSError, IncompleteRead) as error:
            if attempt == 2:
                raise
            print(f"Retrying {request.host} after {error}", file=sys.stderr)
            time.sleep(2**attempt)


def version_key(version):
    return tuple(int(part) for part in version.replace(".post", ".").split("."))


def cann_key(tag):
    version, stamp = tag.split("-", 1)[0].split("_")
    return version_key(version), datetime.datetime.strptime(stamp, "%Y%m%d%H%M%S")


def latest_tag(tags, chip):
    # Follow dated CANN 9.x builds starting with 9.3. Keep OS and Python ABI fixed.
    pattern = re.compile(r"9\.\d+\.\d+_[0-9]{14}-" + chip + r"-openeuler24\.03-py3\.12")
    matches = []
    for tag in tags:
        if pattern.fullmatch(tag or ""):
            try:
                key = cann_key(tag)
            except ValueError:
                continue
            if key[0] >= (9, 3, 0):
                matches.append((key, tag))
    if not matches:
        raise ValueError(f"No matching CANN 9.x image for {chip}")
    return max(matches)[1]


def registry_tags(auth):
    first = BASE + "/tags/list"
    url = first
    seen = set()
    while url:
        if url.split("?")[0] != first or url in seen:
            raise ValueError("Invalid SWR pagination link")
        seen.add(url)
        data, headers = fetch(url, Authorization=auth)
        yield from json.loads(data)["tags"] or []
        link = re.search(r'<([^>]+)>;\s*rel="?next"?', headers.get("Link", ""))
        url = urljoin(url, link[1]) if link else None


def cann_image(chip, cpu):
    query = urlencode({"service": "dockyard", "scope": f"repository:{REPO}:pull"})
    data, _ = fetch(f"https://{REGISTRY}/swr/auth/v2/registry/auth/?{query}")
    auth = "Bearer " + json.loads(data)["token"]
    tag = latest_tag(registry_tags(auth), chip)
    data, headers = fetch(
        f"{BASE}/manifests/{tag}", Authorization=auth, Accept=", ".join(INDEX_TYPES)
    )
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    if headers.get("Docker-Content-Digest") != digest:
        raise ValueError(f"SWR manifest digest mismatch for {tag}")
    platforms = [item.get("platform", {}) for item in json.loads(data)["manifests"]]
    if not any(p.get("os") == "linux" and p.get("architecture") == cpu for p in platforms):
        raise ValueError(f"{tag} lacks linux/{cpu}")
    return {"tag": tag, "base": f"{REGISTRY}/{REPO}@{digest}"}


def wheel_pair(release, index, arch):
    # PyPI's default release excludes pre-releases when stable wheels exist.
    # Use its actual torch dependency, not the latest independent torch release.
    info = release["info"]
    npu = info["version"]
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:\.post\d+)?", npu) or info.get("yanked"):
        raise ValueError(f"Not a stable TorchNPU release: {npu}")
    versions = []
    for dep in info["requires_dist"]:
        match = re.fullmatch(r"torch\s*==\s*(\d+\.\d+\.\d+)(?:\.\*)?", dep)
        if match:
            versions.append(match[1])
    if len(versions) != 1:
        raise ValueError(f"Expected one pinned torch dependency for torch-npu {npu}")
    torch = versions[0]
    suffix = f"-cp312-cp312-manylinux_2_28_{arch}.whl"
    npu_name = f"torch_npu-{npu}{suffix}"
    for wheel in release["urls"]:
        if wheel["filename"] != npu_name or wheel["yanked"]:
            continue
        sha = wheel["digests"]["sha256"]
        url = wheel["url"]
        if (
            url.startswith("https://files.pythonhosted.org/packages/")
            and url.endswith("/" + npu_name)
            and re.fullmatch("[a-f0-9]{64}", sha)
        ):
            npu_url = f"{url}#sha256={sha}"
            break
    else:
        raise ValueError(f"No matching PyPI wheel: {npu_name}")

    name = f"torch-{torch}%2Bcpu{suffix}"
    for href in re.findall(r'href="([^"]+)"', index):
        url = urljoin(CPU_INDEX, href)
        parsed = urlsplit(url)
        if (
            parsed.scheme == "https"
            and parsed.netloc in ("download.pytorch.org", "download-r2.pytorch.org")
            and parsed.path == "/whl/cpu/" + name
            and re.fullmatch("sha256=[a-f0-9]{64}", parsed.fragment)
        ):
            return {"torch": torch, "torch_npu": npu, "torch_url": url, "npu_url": npu_url}
    raise ValueError(f"No matching CPU PyTorch wheel: {name}")


def resolve(chip):
    arch, cpu = TARGETS[chip]
    result = cann_image(chip, cpu)
    release, _ = fetch("https://pypi.org/pypi/torch-npu/json")
    index, _ = fetch(CPU_INDEX)
    result.update(wheel_pair(json.loads(release), index.decode(), arch))
    return result


def build_plan(candidate, labels):
    """Return tab-separated build inputs for update_ci_image.sh, or skip."""
    recipe = Path(__file__).with_name("Dockerfile.weekly").read_bytes()
    fingerprint = hashlib.sha256(
        json.dumps(candidate, sort_keys=True).encode() + recipe
    ).hexdigest()
    if labels.get("fa.ci.inputs") == fingerprint:
        return "skip"
    current_tag = labels.get("fa.ci.cann")
    if current_tag and cann_key(current_tag) > cann_key(candidate["tag"]):
        raise ValueError("Refusing to downgrade CANN automatically")
    for package in ("torch", "torch_npu"):
        current = labels.get("fa.ci." + package, "0")
        if version_key(current) > version_key(candidate[package]):
            raise ValueError(f"Refusing to downgrade {package} automatically")
    fields = ("base", "tag", "torch", "torch_npu", "torch_url", "npu_url")
    return "\t".join([fingerprint] + [candidate[field] for field in fields])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chip", choices=TARGETS)
    parser.add_argument(
        "--labels", help="Current Docker labels as JSON, for use by update_ci_image.sh"
    )
    args = parser.parse_args()
    candidate = resolve(args.chip)
    if args.labels is None:
        print(json.dumps(candidate, indent=2))
    else:
        print(build_plan(candidate, json.loads(args.labels) or {}))


if __name__ == "__main__":
    main()
