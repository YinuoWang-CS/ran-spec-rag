"""Step 1: download 3GPP specifications (.docx) into data/raw/.

Usage:
    python download_specs.py                  # specs from config (38.300, 38.401)
    python download_specs.py 36.300           # any other spec, e.g. LTE overall description
    python download_specs.py --release 18     # newest version inside Release 18

3GPP publishes every version of a spec as a .zip file in a public folder, e.g.
https://www.3gpp.org/ftp/Specs/archive/38_series/38.300/38300-j40.zip
The 3 characters after the dash are the version: j40 = 19.4.0 (j = Release 19).
"""
import argparse
import io
import re
import ssl
import sys
import urllib.request
import zipfile

import config

ARCHIVE_URL = "https://www.3gpp.org/ftp/Specs/archive/{series}_series/{spec}/"
RELEASE_LETTER = {15: "f", 16: "g", 17: "h", 18: "i", 19: "j", 20: "k"}


def version_from_code(code: str) -> str:
    """'j40' -> '19.4.0'. Digits 0-9 mean 0-9, letters a-z mean 10-35."""
    def to_int(ch: str) -> int:
        return int(ch) if ch.isdigit() else ord(ch) - ord("a") + 10
    return ".".join(str(to_int(ch)) for ch in code)


def fetch(url: str) -> bytes:
    """Download a URL and return the raw bytes."""
    try:
        import certifi  # up-to-date SSL certificates (avoids errors on macOS)
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = ssl.create_default_context()
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ran-spec-rag)"})
    with urllib.request.urlopen(request, context=context, timeout=120) as response:
        return response.read()


def find_latest_zip(spec: str, release: int | None) -> tuple[str, str]:
    """Read the folder listing for one spec and return (url, file name) of the newest zip."""
    series = spec.split(".")[0]
    folder = ARCHIVE_URL.format(series=series, spec=spec)
    html = fetch(folder).decode("utf-8", errors="ignore")
    code = spec.replace(".", "")
    names = sorted(set(re.findall(rf"{code}-[0-9a-z]{{3}}\.zip", html)))
    if release is not None:
        letter = RELEASE_LETTER[release]
        names = [n for n in names if n.split("-")[1][0] == letter]
    if not names:
        raise RuntimeError(f"No zip files found for TS {spec} in {folder}")
    # Sorting as text works because 3GPP uses 0-9 then a-z, and '9' < 'a'.
    return folder + names[-1], names[-1]


def download_spec(spec: str, release: int | None) -> None:
    url, zip_name = find_latest_zip(spec, release)
    version = version_from_code(zip_name.split("-")[1][:3])
    stem = zip_name.removesuffix(".zip")
    if list(config.RAW_DIR.glob(f"{stem}*.docx")):
        print(f"✅ TS {spec} v{version} already downloaded, skipping")
        return

    print(f"⬇️  Downloading TS {spec} v{version} ...")
    data = fetch(url)
    print(f"   got {len(data) / 1_000_000:.1f} MB")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        docx_files = [n for n in archive.namelist() if n.lower().endswith(".docx")]
        if not docx_files:
            print(f"⚠️  The zip has no .docx file (only {archive.namelist()}). "
                  "Open it, convert the .doc to .docx in Word, and put it in data/raw/.")
            return
        for name in docx_files:
            target = config.RAW_DIR / name.split("/")[-1]
            target.write_bytes(archive.read(name))
            print(f"   saved {target.relative_to(config.BASE_DIR)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download 3GPP specs as .docx")
    parser.add_argument("specs", nargs="*", help="spec numbers like 38.300 (default: SPECS in .env)")
    parser.add_argument("--release", type=int, choices=sorted(RELEASE_LETTER), default=None,
                        help="pick the newest version inside this release (default: newest overall)")
    args = parser.parse_args()

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    failed = []
    for spec in args.specs or config.SPECS:
        try:
            download_spec(spec, args.release)
        except Exception as error:  # keep going with the other specs
            print(f"❌ TS {spec}: {error}")
            failed.append(spec)

    if failed:
        print("\nManual way: open https://www.3gpp.org/ftp/Specs/archive/38_series/ in a browser,"
              "\ndownload the newest .zip of each spec, and put the .zip files in data/raw/."
              "\ningest.py unzips them for you.")
        sys.exit(1)
    print("\nNext step: python ingest.py")


if __name__ == "__main__":
    main()
