"""List or remove registered faces in app_data/smartattend.db (close the app first).

Usage:
    python scripts/manage_faces.py list               # everyone, with the model their templates belong to
    python scripts/manage_faces.py delete EMP001      # remove one person
    python scripts/manage_faces.py delete-stale       # remove people registered with another model

Templates only work with the recognition model that made them: after switching
use_dummy_models or the recognition weights, register people again (or delete-stale).
"""

from __future__ import annotations

import argparse

from smartattend.app.face_gallery import FaceGallery
from smartattend.common.config import DEFAULT_CONFIG, load_config, resolve


def current_model_tag(cfg: dict) -> str:
    # Same loader as the app, so the tag matches what the app would use (including dummy fallbacks)
    from smartattend.app.models_loader import load_models

    return load_models(cfg).recognition_tag


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    delete = sub.add_parser("delete")
    delete.add_argument("employee_id")
    sub.add_parser("delete-stale")
    args = parser.parse_args()

    cfg = load_config(args.config)
    db_path = resolve(cfg["paths"]["database"])
    tag = "" if args.command == "delete" else current_model_tag(cfg)
    gallery = FaceGallery(db_path, model_tag=tag)
    try:
        if args.command == "list":
            people = gallery.list_registrations()
            print(f"{db_path}: {len(people)} people; current recognition model: {tag}")
            for p in people:
                state = "ok" if tag in p.model_tags else "STALE (register again)"
                print(f"  {p.employee_id:<10} {p.name:<24} {p.n_samples:>2} samples  {','.join(p.model_tags) or '-'}"
                      f"  {state}")
        elif args.command == "delete":
            found = gallery.delete(args.employee_id)
            print(f"Deleted {args.employee_id}" if found else f"{args.employee_id} is not registered")
        else:
            removed = gallery.delete_stale()
            print(f"Deleted {len(removed)} stale registrations: {', '.join(removed) or '-'}")
    finally:
        gallery.close()


if __name__ == "__main__":
    main()
