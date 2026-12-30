# Build with:  powershell -File packaging\build_exe.ps1
#
# Makes one folder, dist-exe/yt-digest, holding three programs that share
# their libraries:
#   YT Digest.exe      the desktop app
#   yt-digest.exe      the command line
#   yt-digest-mcp.exe  the MCP server
#
# A folder starts much faster than a single-file exe, which has to unpack
# itself to a temp folder on every launch.
import os
import site
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, copy_metadata

ROOT = Path(SPECPATH).parent
SRC = ROOT / "src"
ICON = str(SRC / "yt_digest" / "assets" / "icon.ico")
GPU = os.environ.get("YTD_GPU", "1") == "1"

datas = [
    (ICON, "yt_digest/assets"),
    (str(ROOT / ".env.example"), "."),
    *collect_data_files("customtkinter"),
    *collect_data_files("faster_whisper"),
    *collect_data_files("docx"),
    *collect_data_files("yt_dlp_ejs"),
    *collect_data_files("latex2mathml"),
    *copy_metadata("mcp"),
]

# CUDA 12 libraries, so the GPU works on PCs without a CUDA install.
binaries = []
if GPU:
    wanted = {"cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll"}
    for folder in site.getsitepackages():
        for dll in Path(folder).glob("nvidia/*/bin/*.dll"):
            if dll.name in wanted:
                binaries.append((str(dll), "ctranslate2"))
                wanted.discard(dll.name)
    if wanted:
        raise SystemExit(f"Missing CUDA files {wanted}. Set YTD_GPU=0 for a CPU-only build.")

providers = [
    f"yt_digest.providers.{n}_provider"
    for n in ("groq", "anthropic", "gemini", "openai_compat", "ollama")
]

# Large packages that may be in the build environment but are never used here.
excludes = [
    "torch", "torchvision", "torchaudio", "transformers", "tensorflow", "keras", "jax",
    "matplotlib", "scipy", "pandas", "sklearn", "skimage", "cv2", "sympy", "numba",
    "PyQt5", "PyQt6", "PySide2", "PySide6",
    "IPython", "ipykernel", "jupyter", "notebook", "pytest", "sphinx",
]


names = {
    "launch_gui": ("YT Digest", False),
    "launch_cli": ("yt-digest", True),
    "launch_mcp": ("yt-digest-mcp", True),
}

# One analysis covers all three programs; each then runs only its own script.
a = Analysis(
    [str(ROOT / "packaging" / f"{script}.py") for script in names],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=providers,
    excludes=excludes,
)
# PyInstaller also collects the CUDA files from their own package; one copy is enough.
a.binaries = [b for b in a.binaries if not b[0].replace("\\", "/").startswith("nvidia/")]
pyz = PYZ(a.pure)
programs = [
    EXE(
        pyz, [s for s in a.scripts if s[0] == script or s[0] not in names], [],
        exclude_binaries=True, name=name, console=console, icon=ICON, upx=False,
    )
    for script, (name, console) in names.items()
]
COLLECT(*programs, a.binaries, a.datas, name="yt-digest", upx=False)
