import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root), str(root / "resources/gnm/source")]
from core.gnm_compare.infer import Runner
from core.gnm_compare.inputs import read

folder = Path(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else "photo"
dest = folder / "donors" / name
dest.mkdir()
Runner().run(name, read(folder / "photos" / name / "input.json"), dest)
