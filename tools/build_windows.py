"""Build dist/headmorph-<version>.zip, the whole app for 64-bit Windows. Runs on macOS, Linux or Windows.

    uv run tools/build_windows.py                 # the zip; fetches Python and the packages in uv.lock
    uv run tools/build_windows.py --runtime DIR   # the zip, with Python and the packages from an earlier build's `app` folder
    uv run tools/build_windows.py --exe           # dist/headmorph.exe, one file that unpacks itself
    uv run tools/build_windows.py --exe --fast    # the same, larger, for testing

--exe needs NSIS (`brew install makensis`, or nsis.sourceforge.io on Windows).
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD, DIST = ROOT / "build", ROOT / "dist"
PYTHON = "cpython-3.12.16-windows-x86_64-none"
STAGE = BUILD / "stage"
SITE = STAGE / "Lib/site-packages"
OURS = ("headmorph", "data", "assets")
START = """headmorph {version}

1. Extract the whole zip first. Don't run it from inside the zip.
2. If an older headmorph is open, close its window.
3. Double-click headmorph.cmd, then press Start. It opens in your browser.

You need 64-bit Windows and Garry's Mod installed through Steam. Heads you have already saved are kept.
"""
# Not needed to run the app.
DROP = ["include", "libs", "Scripts", "BUILD", "Lib/test", "Lib/idlelib", "Lib/ensurepip", "Lib/turtledemo",
        "Lib/lib2to3", "Lib/site-packages/matplotlib/mpl_data/sample_data", "Lib/site-packages/bin",
        "Lib/site-packages/mediapipe/tasks/python/test"]


def run(*cmd):
    print("+", *(str(c) for c in cmd[:6]), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=ROOT)


def fetch_runtime():
    """Python and every package, downloaded and checked against uv.lock."""
    run("uv", "python", "install", PYTHON, "--install-dir", BUILD / "python", "--no-bin", "--no-registry")
    shutil.copytree(BUILD / "python" / PYTHON, STAGE, ignore=shutil.ignore_patterns("__pycache__", "pip", "pip-*", "python"))
    (STAGE / "Lib/EXTERNALLY-MANAGED").unlink(missing_ok=True)
    run("uv", "export", "-q", "--frozen", "--no-dev", "--no-emit-project", "-o", BUILD / "requirements.txt")
    run("uv", "pip", "install", "-q", "--python-platform", "x86_64-pc-windows-msvc", "--python-version", "3.12",
        "--only-binary", ":all:", "--require-hashes", "--link-mode", "copy", "--target", SITE, "-r", BUILD / "requirements.txt")


def copy_runtime(app: Path):
    if not (app / "python312.dll").is_file():
        raise SystemExit(f"{app} is not the app folder of an earlier build.")
    ours = [app / "Lib/site-packages" / d for d in (*OURS, "README.md", "THIRD_PARTY.md")]
    # Not the bytecode either: it can hold folder names from the computer that made it.
    shutil.copytree(app, STAGE, ignore=lambda d, names: [n for n in names if n == "__pycache__" or Path(d) / n in ours])


def write_zip(out: Path, files: list[Path], version: str):
    top = out.stem
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.writestr(f"{top}/START HERE.txt", START.format(version=version).replace("\n", "\r\n"))
        z.write(ROOT / "tools/windows/headmorph.cmd", f"{top}/headmorph.cmd")
        z.write(ROOT / "THIRD_PARTY.md", f"{top}/THIRD_PARTY.md")
        if (ROOT / "LICENSE").is_file():
            z.write(ROOT / "LICENSE", f"{top}/LICENSE.txt")
        for p in files:
            z.write(p, f"{top}/app/{p.relative_to(STAGE).as_posix()}")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--exe", action="store_true")
    a.add_argument("--fast", action="store_true")
    a.add_argument("--runtime", type=Path)
    a = a.parse_args()
    if a.exe and not shutil.which("makensis"):
        raise SystemExit("makensis not found. Install NSIS first.")
    if sys.version_info[:2] != (3, 12):
        raise SystemExit("Run this with Python 3.12 so the bytecode matches.")
    version = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]["version"]
    for _ in range(5):  # Finder can drop a .DS_Store in mid-delete
        shutil.rmtree(STAGE, ignore_errors=True)
    DIST.mkdir(exist_ok=True)
    BUILD.mkdir(exist_ok=True)
    copy_runtime(a.runtime.resolve()) if a.runtime else fetch_runtime()

    skip = shutil.ignore_patterns("__pycache__", ".DS_Store")
    for d in OURS:
        shutil.copytree(ROOT / d, SITE / d, ignore=skip)
    shutil.copy(ROOT / "THIRD_PARTY.md", STAGE)

    for d in DROP:
        shutil.rmtree(STAGE / d, ignore_errors=True)
        (STAGE / d).unlink(missing_ok=True) if (STAGE / d).is_file() else None
    for p in [p for p in SITE.rglob("tests") if p.is_dir()]:
        shutil.rmtree(p, ignore_errors=True)
    for p in [*STAGE.rglob("*.pyi"), *STAGE.rglob("*.pdb"), *SITE.glob("_sounddevice_data/portaudio-binaries/*")]:
        if p.is_file() and p.name != "libportaudio64bit.dll":
            p.unlink()

    # Bytecode compiled here, so the first start isn't slowed by compiling thousands of files.
    subprocess.run([sys.executable, "-m", "compileall", "-q", "-j0", "--invalidation-mode", "unchecked-hash",
                    "-s", str(STAGE), str(STAGE / "Lib")], check=False)

    files = sorted(p for p in STAGE.rglob("*") if p.is_file() and p.name != ".DS_Store")
    longest = max(len(str(p.relative_to(STAGE))) for p in files)
    if longest > 180:  # Windows stops at 260, and the user's profile path comes out of that
        raise SystemExit(f"A bundled path is {longest} characters long, too long for Windows.")
    if not a.exe:
        out = DIST / f"headmorph-{version}.zip"
        out.unlink(missing_ok=True)
        write_zip(out, files, version)
        print(f"{out}  {out.stat().st_size / 1e6:.0f} MB, {len(files)} files, longest path {longest}")
        return
    h = hashlib.sha256()
    for p in files:
        h.update(p.relative_to(STAGE).as_posix().encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    out = DIST / "headmorph.exe"
    out.unlink(missing_ok=True)
    fast = ["-DFAST"] if a.fast else []
    unpacked = sum(p.stat().st_size for p in files) / 1e6
    half = int(unpacked / 1.048576 * 1.05) + 50  # MiB, as Windows counts, with room for part-filled disk blocks
    run("makensis", "-V2", "-WX", *fast, f"-DHASH={h.hexdigest()[:10]}", f"-DVERSION={version}", f"-DOUT={out}", f"-DHALF_MB={half}", f"-DROOM_MB={2 * half}",
        f"-DSTAGE={STAGE}", f"-DSTAGE_ICON={ROOT / 'assets/icon.ico'}", ROOT / "tools/headmorph.nsi")
    print(f"{out}  {out.stat().st_size / 1e6:.0f} MB, {unpacked:.0f} MB unpacked, {len(files)} files, longest path {longest}")


if __name__ == "__main__":
    main()
