"""Split requirements.lock for a CPU-only Docker image (build helper, no third-party imports).

    python prepare_lock.py requirements.lock req.txt torch.txt

req.txt   the lock minus torch and its CUDA-only packages (nvidia-*, cuda-*, triton)
torch.txt the bare `torch==X` pin, installed from the CPU wheel index instead
Markers on other lines (e.g. `; sys_platform == 'win32'`) are kept; pip evaluates them.
"""
from __future__ import annotations

import re
import sys

_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def is_cuda_only(name: str) -> bool:
    n = _norm(name)
    return n == "triton" or n.startswith(("nvidia-", "cuda-"))


def split_lock(text: str) -> tuple[list[str], str]:
    keep, torch_pin = [], None
    for line in text.splitlines():
        m = _NAME.match(line)
        if line.lstrip().startswith(("#", "-")) or not m:
            keep.append(line)
            continue
        name = _norm(m.group(1))
        if name == "torch":
            torch_pin = line.split(";")[0].split("#")[0].strip()
        elif not is_cuda_only(name):
            keep.append(line)
    if not torch_pin or "==" not in torch_pin:
        raise SystemExit("prepare_lock: no pinned `torch==X` line in the lock")
    return keep, torch_pin


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        raise SystemExit(__doc__)
    keep, torch_pin = split_lock(open(argv[1], encoding="utf-8").read())
    open(argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(keep) + "\n")
    open(argv[3], "w", encoding="utf-8", newline="\n").write(torch_pin + "\n")
    print(f"prepare_lock: {len(keep)} lines kept, {torch_pin} from the CPU index")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))