"""Discover papers and fetch authors' source code without copying it into our work."""
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_manifest():
    return json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))


def lookup(paper_id):
    for paper in load_manifest()["papers"]:
        if paper["id"] == paper_id:
            return paper
    raise SystemExit(f"Unknown paper id: {paper_id}")


def run():
    parser = argparse.ArgumentParser(description="Sentiment Analysis Papers Registry")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    info = sub.add_parser("info")
    info.add_argument("paper_id")
    fetch = sub.add_parser("fetch")
    fetch.add_argument("paper_id")
    args = parser.parse_args()
    if args.command == "list":
        for p in load_manifest()["papers"]:
            state = "AUTHOR CODE" if p["official_code"] else "NOT VERIFIED"
            print(f"{p['id']:<19} {p['year']} {p['short']:<30} {state}")
    elif args.command == "info":
        print(json.dumps(lookup(args.paper_id), indent=2, ensure_ascii=False))
    elif args.command == "fetch":
        p = lookup(args.paper_id)
        if not p["official_code"]:
            raise SystemExit("No verified author repository recorded. Do not substitute unrelated code.")
        target = ROOT / "third_party" / p["id"]
        if target.exists():
            raise SystemExit(f"Destination exists: {target}\nReview it manually; not overwritten.")
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Cloning author source: {p['official_code']}", flush=True)
        subprocess.run(["git", "clone", p["official_code"] + ".git", str(target)], check=True)
        commit = subprocess.check_output(["git", "-C", str(target), "rev-parse", "HEAD"], text=True).strip()
        meta = {"paper_id": p["id"], "author_repo": p["official_code"], "commit": commit,
                "warning": "Follow original authors' README and licenses; no training executed by this fetch."}
        (target.parent / f"{p['id']}_source.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Fetched commit {commit}. Read {target}/README.md for original dependency/data instructions.")


if __name__ == "__main__":
    run()
