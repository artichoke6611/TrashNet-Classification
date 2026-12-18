"""Freeze once, verify before each run. Python 3.8+, standard library."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("action", choices=["raw", "freeze", "check"],
                    help="raw 核对仓库原图，freeze 生成正式清单，check 核对正式版")
parser.add_argument("manifest", type=Path, nargs="?")
parser.add_argument("--data", type=Path)
args = parser.parse_args()
if args.action == "raw":
    if args.manifest is not None or args.data is not None:
        parser.error("raw 使用仓库自带清单，无需指定清单或目录")
    args.manifest = ROOT / "02_数据" / "清单" / "raw_v1.txt"
    args.data = ROOT / "02_数据" / "dataset-resized"
elif args.manifest is None:
    parser.error("请提供清单路径")
if args.action != "freeze" and not args.manifest.is_file():
    parser.error(f"未找到清单 {args.manifest}")
args.data = args.data or ROOT / "02_数据" / "正式版"
files = {}
seen = {}
for path in sorted(args.data.rglob("*")):
    if not path.is_file():
        continue
    name = path.relative_to(args.data).as_posix()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest in seen and args.action != "raw":
        raise SystemExit(f"内容重复 {seen[digest]} / {name}")
    seen[digest] = name
    files[name] = digest
if not files:
    raise SystemExit("未找到数据，请检查路径")
if args.action == "freeze":
    if args.data.resolve() in args.manifest.resolve().parents:
        raise SystemExit("清单须保存在数据目录外")
    if args.manifest.exists():
        parser.error("清单已经存在，请改用新版本名")
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.manifest.open("x", encoding="utf-8", newline="\n") as out:
        for name, digest in files.items():
            out.write(f"{digest}  {name}\n")
else:
    expected = {}
    for line in args.manifest.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        expected[name] = digest
    if expected != files:
        for name in sorted(expected.keys() | files.keys()):
            if expected.get(name) != files.get(name):
                issue = "缺少" if name not in files else "新增" if name not in expected else "内容变化"
                print(issue, name)
        raise SystemExit(1)
print(args.action, len(files), "OK", hashlib.sha256(args.manifest.read_bytes()).hexdigest())
