from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "manuscript" / "main.tex"
BBL = ROOT / "manuscript" / "main.bbl"
TARGET_DIR = ROOT / "overleaf_original_architectures"
TARGET = TARGET_DIR / "main.tex"

source_text = SOURCE.read_text(encoding="utf-8")
bbl_text = BBL.read_text(encoding="utf-8").strip()

needle = "\\bibliography{references}"
if source_text.count(needle) != 1:
    raise RuntimeError(f"Expected exactly one {needle!r} in {SOURCE}")

header = (
    "% Self-contained Overleaf version. The bibliography is embedded below,\n"
    "% so this file requires no references.bib or .bst file.\n"
)
target_text = header + source_text.replace(needle, bbl_text)

TARGET_DIR.mkdir(parents=True, exist_ok=True)
TARGET.write_text(target_text, encoding="utf-8")
print(TARGET)
