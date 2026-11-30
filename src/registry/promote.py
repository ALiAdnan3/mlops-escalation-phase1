"""Champion / challenger policy and rollback for the registered `escalation-model`.

Aliases (MLflow deprecated stages in favour of these):
  champion    what the API serves
  previous    the champion before the last promotion -> one-command rollback target
  challenger  a registered version that did not (yet) win

Policy (`decide`): the challenger must not be worse than the champion on the fixed clean test set
(no metric drops more than `tolerance`) and, when both were scored on a shifted/drift set, it must be
strictly better there. That second rule is what makes retraining after drift worth promoting.

Each version carries its metrics as tags (test_f1, ..., shifted_f1), so the decision needs no re-scoring.

CLI:  python -m src.registry.promote status | rollback | promote <version>
"""
from __future__ import annotations

import sys

CHAMPION, PREVIOUS, CHALLENGER = "champion", "previous", "challenger"
COMPARED = ("f1", "pr_auc", "intent_hit_at_1")


def decide(challenger: dict, champion: dict | None, tolerance: float) -> tuple[bool, list[str]]:
    """challenger/champion: {"test": {...}, "shifted": {...} optional}. Returns (promote?, reasons)."""
    if champion is None:
        return True, ["no current champion"]
    reasons, ok = [], True
    for m in COMPARED:
        new, old = challenger["test"][m], champion["test"][m]
        passed = new >= old - tolerance
        ok &= passed
        reasons.append(f"{'ok' if passed else 'FAIL'} test {m}: {new:.4f} vs champion {old:.4f}")
    if challenger.get("shifted") and champion.get("shifted"):
        new, old = challenger["shifted"]["f1"], champion["shifted"]["f1"]
        passed = new > old
        ok &= passed
        reasons.append(f"{'ok' if passed else 'FAIL'} shifted f1: {new:.4f} vs champion {old:.4f}")
    return ok, reasons


def metrics_to_tags(metrics: dict) -> dict[str, str]:
    return {f"{split}_{k}": f"{v:.6f}" for split in ("test", "shifted") for k, v in metrics.get(split, {}).items()}


def tags_to_metrics(tags: dict) -> dict:
    out: dict = {}
    for key, value in tags.items():
        split, _, metric = key.partition("_")
        if split not in ("test", "shifted") or not metric:
            continue
        try:
            out.setdefault(split, {})[metric] = float(value)
        except ValueError:      # non-metric tag that happens to share the prefix
            continue
    return out


def get_alias(client, name: str, alias: str):
    try:
        return client.get_model_version_by_alias(name, alias)
    except Exception:            # alias not set (or registry without alias support)
        return None


def set_alias(client, name: str, alias: str, version: str) -> None:
    try:
        client.set_registered_model_alias(name, alias, version)
    except Exception as e:       # e.g. a hosted registry without alias APIs: fall back to a tag
        print(f"promote: alias API failed ({e}); tagging version {version} with alias={alias}", file=sys.stderr)
        client.set_model_version_tag(name, version, "alias", alias)


def version_metrics(client, name: str, version: str) -> dict:
    return tags_to_metrics(client.get_model_version(name, version).tags)


def promote(client, name: str, version: str) -> None:
    current = get_alias(client, name, CHAMPION)
    if current is not None and current.version != str(version):
        set_alias(client, name, PREVIOUS, current.version)
    set_alias(client, name, CHAMPION, str(version))
    challenger = get_alias(client, name, CHALLENGER)
    if challenger is not None and challenger.version == str(version):
        client.delete_registered_model_alias(name, CHALLENGER)


def rollback(client, name: str) -> str:
    """Swap champion and previous. Returns the version now serving."""
    prev, cur = get_alias(client, name, PREVIOUS), get_alias(client, name, CHAMPION)
    if prev is None:
        raise SystemExit("rollback: no 'previous' version to roll back to")
    set_alias(client, name, CHAMPION, prev.version)
    if cur is not None:
        set_alias(client, name, PREVIOUS, cur.version)
    return prev.version


def consider(client, name: str, version: str, metrics: dict, tolerance: float) -> tuple[bool, list[str]]:
    """Tag the new version with its metrics, then promote it or park it as challenger."""
    for k, v in metrics_to_tags(metrics).items():
        client.set_model_version_tag(name, version, k, v)
    current = get_alias(client, name, CHAMPION)
    champ = version_metrics(client, name, current.version) if current is not None else None
    ok, reasons = decide(metrics, champ, tolerance)
    if ok:
        promote(client, name, version)
    else:
        set_alias(client, name, CHALLENGER, version)
    client.set_model_version_tag(name, version, "promotion", "promoted" if ok else "rejected")
    return ok, reasons


def status(client, name: str) -> dict:
    return {a: (v.version if (v := get_alias(client, name, a)) else None) for a in (CHAMPION, PREVIOUS, CHALLENGER)}


def main(argv: list[str]) -> int:
    import mlflow
    import yaml

    from src.common.tracking import setup_mlflow

    params = yaml.safe_load(open("params.yaml", encoding="utf-8"))["mlflow"]
    setup_mlflow(params["tracking_uri"], params["experiment"])
    client, name = mlflow.MlflowClient(), params["registered_model"]
    cmd = argv[0] if argv else "status"
    if cmd == "rollback":
        print(f"rollback: champion is now v{rollback(client, name)}")
    elif cmd == "promote" and len(argv) == 2:
        promote(client, name, argv[1])
        print(f"promote: champion is now v{argv[1]}")
    elif cmd != "status":
        print(__doc__)
        return 2
    print(status(client, name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
