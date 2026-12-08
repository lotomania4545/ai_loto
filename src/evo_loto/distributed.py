"""Evaluate independent chronological folds and merge them on one writer."""
import argparse
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from .nested_validation import NESTED_STRATEGIES, evaluate_fold, prepare_nested, save_nested
from .storage import canonical, connect, digest

FOLDS = 2


def worker(db, fold, **options):
    draws, settings, identifier, _ = prepare_nested(db, folds=FOLDS, **options)
    if fold not in range(FOLDS):
        raise ValueError("invalid worker fold")
    saved = db.execute("SELECT payload FROM research_experiments WHERE id=?", (identifier,)).fetchone()
    split = json.loads(saved[0])["splits"][fold] if saved else evaluate_fold(draws, settings, fold)
    return {"experiment": identifier, "split": split, "checksum": digest([identifier, split])}


def merge(db, packets, **options):
    draws, settings, identifier, version = prepare_nested(db, folds=FOLDS, **options)
    splits: dict[int, dict] = {}
    length = settings["outer_rounds"]
    for packet in packets:
        split = packet["split"]
        fold = split["fold"]
        if (type(fold) is not int or not 1 <= fold <= FOLDS or packet["experiment"] != identifier
                or digest([identifier, split]) != packet["checksum"]):
            raise ValueError("worker identity or checksum mismatch")
        start = len(draws) - (FOLDS - fold + 1) * length
        outer = split["outer"]
        if (outer["start_round"] != draws[start][0] or outer["end_round"] != draws[start+length-1][0]
                or split["selection_start_round"] != draws[start-settings["inner_rounds"]][0]
                or split["selection_end_round"] != draws[start-1][0] or outer["draws"] != length
                or len(outer["distribution"]) != 7 or sum(outer["distribution"]) != length
                or fold in splits and splits[fold] != split):
            raise ValueError("inconsistent worker result")
        splits[fold] = split
    if len(splits) != FOLDS:
        raise ValueError("missing worker results")
    ordered = [splits[i] for i in range(1, FOLDS+1)]
    saved = db.execute("SELECT payload FROM research_experiments WHERE id=?", (identifier,)).fetchone()
    if saved and json.loads(saved[0])["splits"] != ordered:
        raise ValueError("conflict with saved experiment")
    return save_nested(db, settings, identifier, version, ordered)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("worker").add_argument("fold", type=int, choices=range(FOLDS))
    commands.add_parser("merge").add_argument("packets", type=Path, nargs="+")
    parser.add_argument("--strategy", choices=NESTED_STRATEGIES,
                        default=os.getenv("EVO_NESTED_STRATEGY", "grid"))
    parser.add_argument("--train-window", type=int, default=os.getenv("EVO_NESTED_TRAIN_WINDOW") or None)
    parser.add_argument("--end-round", type=int, default=os.getenv("EVO_NESTED_END_ROUND") or None)
    args = parser.parse_args()
    options = {"strategy": args.strategy, "train_window": args.train_window,
               "end_round": args.end_round}
    if args.command == "worker":
        uri = args.db.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            result = worker(db, args.fold, **options)
    else:
        packets = []
        for path in args.packets:
            if path.stat().st_size > 65536:
                parser.error("worker packet exceeds 64 KiB")
            packets.append(json.loads(path.read_text()))
        with closing(connect(args.db)) as db:
            result = merge(db, packets, **options)
    print(canonical(result))


if __name__ == "__main__":
    main()
