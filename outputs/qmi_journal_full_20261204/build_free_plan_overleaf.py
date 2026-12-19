from pathlib import Path
import re
import shutil


ROOT = Path(__file__).resolve().parent
SOURCE_DIR = ROOT / "overleaf_original_architectures"
SOURCE_MAIN = SOURCE_DIR / "main.tex"
SOURCE_IMAGES = ROOT / "manuscript" / "images"
TARGET = ROOT / "overleaf_free_plan"
TARGET_IMAGES = TARGET / "images"

text = SOURCE_MAIN.read_text(encoding="utf-8")

# Large appendix plots remain available as supplementary PDFs, but are not
# re-rendered during every Overleaf compile.
pattern = re.compile(
    r"\\appendix\s+.*?(?=\\bmhead\{Supplementary information\})",
    flags=re.DOTALL,
)
text, count = pattern.subn("", text)
if count != 1:
    raise RuntimeError(f"Expected one appendix block, removed {count}")

text = text.replace(
    "The submission package includes",
    "The separate supplementary package includes",
)

TARGET.mkdir(parents=True, exist_ok=True)
TARGET_IMAGES.mkdir(parents=True, exist_ok=True)
(TARGET / "main.tex").write_text(text, encoding="utf-8")
shutil.copy2(SOURCE_DIR / "sn-jnl.cls", TARGET / "sn-jnl.cls")

used_images = sorted(set(re.findall(r"\\includegraphics(?:\[[^]]*\])?\{images/([^}]+)\}", text)))
for name in used_images:
    source = SOURCE_IMAGES / name
    if not source.exists():
        raise FileNotFoundError(source)
    shutil.copy2(source, TARGET_IMAGES / name)

(TARGET / "FREE_PLAN_README.txt").write_text(
    "This compact Overleaf project contains the full main QMI manuscript and "
    "all main figures. The large learning-curve and per-functional-group "
    "appendices are supplied separately as supplementary PDFs to avoid the "
    "Overleaf Free compile-time limit.\n",
    encoding="utf-8",
)

print(f"Wrote {TARGET / 'main.tex'} with {len(used_images)} referenced images")
