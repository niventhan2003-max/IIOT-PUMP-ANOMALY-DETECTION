"""Download the SKAB dataset (v0.9) into data/.

Source: Katser and Kozitsin (2020), https://github.com/waico/SKAB (GPL-3.0)
Uses `git clone` if git is installed, otherwise downloads the zip archive.
"""
import io
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

REPO = "https://github.com/waico/SKAB.git"
ZIP = "https://github.com/waico/SKAB/archive/refs/heads/master.zip"
FOLDERS = ["anomaly-free", "valve1", "valve2", "other"]
DATA = Path(__file__).parent / "data"


def with_git():
    if shutil.which("git") is None:
        return False
    with tempfile.TemporaryDirectory() as tmp:
        if subprocess.run(["git", "clone", "--depth", "1", "-q", REPO, tmp]).returncode != 0:
            return False
        for folder in FOLDERS:
            shutil.copytree(Path(tmp) / "data" / folder, DATA / folder, dirs_exist_ok=True)
    return True


def with_zip():
    with urllib.request.urlopen(ZIP) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    for member in archive.namelist():
        parts = Path(member).parts            # SKAB-master/data/<folder>/<file>.csv
        if len(parts) == 4 and parts[1] == "data" and parts[2] in FOLDERS and member.endswith(".csv"):
            target = DATA / parts[2] / parts[3]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(member))


if all((DATA / f).exists() for f in FOLDERS):
    print("Data already downloaded in", DATA)
else:
    print("Downloading SKAB (about 30 MB) ...")
    DATA.mkdir(exist_ok=True)
    if not with_git():
        with_zip()
    print("Saved", len(list(DATA.rglob("*.csv"))), "CSV files to", DATA)
