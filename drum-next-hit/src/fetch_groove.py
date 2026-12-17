"""Fetch the Groove MIDI Dataset v1.0.0 (MIDI only, CC BY 4.0) into the vault.

Downloads the zip, records url / sha256 / md5 / bytes / time in SOURCES.json,
and unpacks it with zipfile after checking that every member path stays
inside the raw folder. Nothing from the download is executed.

Usage: python3 -B src/fetch_groove.py vault/raw <zip url>
  <zip url> = the download link of groove-v1.0.0-midionly.zip on the Groove MIDI
  Dataset page (Google Magenta). The md5 check below makes sure it is the same file.
"""

import base64
import datetime as dt
import hashlib
import json
import os
import sys
import urllib.request
import zipfile

ZIP_NAME = "groove-v1.0.0-midionly.zip"
# x-goog-hash md5 reported by the server (base64) on 2026-12-17.
SERVER_MD5_B64 = "C1m3X2BIpg9g8P/i4UENBw=="


def safe_extract(zip_path: str, dest: str) -> list:
    dest_real = os.path.realpath(dest)
    extracted = []
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith("/") or "\\" in name or ".." in name.split("/"):
                raise RuntimeError(f"unsafe member path: {name!r}")
            target = os.path.realpath(os.path.join(dest_real, name))
            if not (target == dest_real or target.startswith(dest_real + os.sep)):
                raise RuntimeError(f"member escapes destination: {name!r}")
            # Reject symlinks stored in the archive (unix mode in external_attr).
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise RuntimeError(f"symlink member rejected: {name!r}")
        for info in zf.infolist():
            zf.extract(info, dest_real)
            extracted.append(info.filename)
    return extracted


def main() -> None:
    raw_dir, url = sys.argv[1], sys.argv[2]
    os.makedirs(raw_dir, exist_ok=True)
    zip_path = os.path.join(raw_dir, ZIP_NAME)
    started = dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")
    req = urllib.request.Request(url, headers={"User-Agent": "research-data-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
        last_modified = resp.headers.get("Last-Modified")
        etag = resp.headers.get("ETag")
    with open(zip_path, "wb") as f:
        f.write(data)
    sha256 = hashlib.sha256(data).hexdigest()
    md5_b64 = base64.b64encode(hashlib.md5(data).digest()).decode()
    if md5_b64 != SERVER_MD5_B64:
        raise RuntimeError(f"md5 mismatch: {md5_b64} != {SERVER_MD5_B64}")
    members = safe_extract(zip_path, raw_dir)
    sources = {
        "dataset": "Groove MIDI Dataset v1.0.0 (MIDI only)",
        "publisher": "Google Magenta",
        "license": "CC BY 4.0",
        "url": url,
        "file": ZIP_NAME,
        "bytes": len(data),
        "sha256": sha256,
        "md5_base64": md5_b64,
        "md5_matches_server_x_goog_hash": True,
        "server_last_modified": last_modified,
        "server_etag": etag,
        "downloaded_at": started,
        "unpacked_members": len(members),
        "unpacked_with": "python zipfile, member paths checked to stay inside raw/",
    }
    with open(os.path.join(raw_dir, "SOURCES.json"), "w") as f:
        json.dump(sources, f, indent=2)
        f.write("\n")
    print(json.dumps({k: sources[k] for k in ("bytes", "sha256", "unpacked_members")}))


if __name__ == "__main__":
    main()
