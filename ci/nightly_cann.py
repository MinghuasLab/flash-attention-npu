"""Resolve the toolkit and ops packages under the public OBS latest prefix."""

import re
import sys
import platform
import xml.etree.ElementTree as ET
from urllib.parse import urlencode
from urllib.request import urlopen


OBS_URL = "https://ascend-cann-open.obs.cn-north-4.myhuaweicloud.com"
TARGETS = {"910": "910b", "950": "950"}
CANN_PREFIXES = {
    "910": "version_combo_snapshot/9.3.0/latest/run",
    "950": "version_combo_snapshot/9.3.0/latest/run",
}
CPU_ARCHES = {"aarch64": "aarch64", "arm64": "aarch64", "x86_64": "x86_64", "amd64": "x86_64"}


def resolve(npu):
    chip = TARGETS[npu]
    cpu = CPU_ARCHES.get(platform.machine().lower())
    if cpu is None:
        raise ValueError(f"Unsupported runner CPU architecture: {platform.machine()}")
    prefix = f"{CANN_PREFIXES[npu]}/{cpu}-linux/"
    query = urlencode({"prefix": prefix, "delimiter": "/"})
    with urlopen(f"{OBS_URL}/?{query}", timeout=30) as response:
        listing = ET.fromstring(response.read())
    if listing.findtext("{*}IsTruncated") != "false":
        raise ValueError(f"Incomplete OBS listing for {prefix}")

    pattern = re.compile(
        rf"{re.escape(prefix)}Ascend-cann-(toolkit|{chip}-ops)_"
        rf"(\d+\.\d+\.\d+)_linux-{cpu}\.run"
    )
    packages = {}
    for item in listing.findall("{*}Contents"):
        key = item.findtext("{*}Key", "")
        match = pattern.fullmatch(key)
        if match:
            component, version = match.groups()
            etag = item.findtext("{*}ETag", "")
            if not re.fullmatch(r'"[a-f0-9]+(?:-\d+)?"', etag):
                raise ValueError(f"Missing or invalid ETag for {key}")
            packages.setdefault(version, {})[component] = (f"{OBS_URL}/{key}", etag)

    complete = [version for version, components in packages.items() if len(components) == 2]
    if not complete:
        raise ValueError(f"No matching toolkit and {chip}-ops packages under {prefix}")
    version = max(complete, key=lambda value: tuple(map(int, value.split("."))))
    return (*packages[version]["toolkit"], *packages[version][f"{chip}-ops"])


if __name__ == "__main__":
    print("\t".join(resolve(sys.argv[1])))
