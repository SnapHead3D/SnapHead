import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root), str(root / "resources/gnm/source")]
from core.gnm_compare.infer import Runner
from core.gnm_compare.inputs import read

folder = Path(sys.argv[1])
dest = folder / "donors/photo"
dest.mkdir()
Runner().run("photo", read(folder / "photos/photo/input.json"), dest)
