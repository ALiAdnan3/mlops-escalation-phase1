"""Back up the MLflow tracking store and model registry (runs, versions, aliases, artifacts).

    python scripts/backup_mlflow.py              # -> backups/mlflow-<timestamp>/

What it copies:
  - the local store: mlflow.db (via SQLite's online backup API, safe while MLflow is running) + mlruns/
  - the compose MLflow server's volume (`mlflow-data`), as a tar made by a throwaway busybox container
Restore: stop MLflow, put mlflow.db / mlruns back (local), or untar into the volume:
  docker run --rm -v <project>_mlflow-data:/data -v $PWD/backups/<dir>:/b busybox tar xzf /b/mlflow-data.tgz -C /data
Losing the registry loses model history and the champion/previous aliases that rollback depends on,
so back up before risky changes; run it on a schedule (cron / Task Scheduler) for real use.
"""
from __future__ import annotations

import shutil
import sqlite3
import subprocess
import time
from pathlib import Path


def main() -> None:
    out = Path("backups") / f"mlflow-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True)
    if Path("mlflow.db").exists():
        with sqlite3.connect("mlflow.db") as src, sqlite3.connect(out / "mlflow.db") as dst:
            src.backup(dst)                      # consistent copy even with concurrent writers
        print("local registry -> mlflow.db")
    if Path("mlruns").exists():
        shutil.make_archive(str(out / "mlruns"), "gztar", "mlruns")
        print("local artifacts -> mlruns.tar.gz")
    try:
        volumes = subprocess.run(["docker", "volume", "ls", "-q"], capture_output=True, text=True).stdout.split()
    except FileNotFoundError:                    # no docker on this machine: local backup is all there is
        volumes = []
    volume = [v for v in volumes if v.endswith("_mlflow-data")]
    if volume:
        subprocess.run(["docker", "run", "--rm", "-v", f"{volume[0]}:/data:ro", "-v", f"{out.resolve()}:/b",
                        "busybox:1.37", "tar", "czf", "/b/mlflow-data.tgz", "-C", "/data", "."], check=True)
        print(f"compose volume {volume[0]} -> mlflow-data.tgz")
    print(f"backup written to {out}")


if __name__ == "__main__":
    main()
