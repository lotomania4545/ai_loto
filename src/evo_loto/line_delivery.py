"""Send persisted forecasts and draw results through LINE Messaging API."""
import argparse
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError
from uuid import NAMESPACE_URL, uuid5

from .prediction import line_notify


def deliver(forecast):
    if datetime.fromisoformat(forecast["deadline"]) <= datetime.now(timezone.utc):
        return False
    identity = f"evo-loto:{forecast['round']}:{forecast['created_at']}"
    message = f"ロト6 第{forecast['round']}回\n{forecast['tickets']}\n{forecast['verification']}"
    return send(message, identity)


def deliver_result(database):
    uri = database.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = db.execute(
            "SELECT d.round, d.numbers, d.bonus, o.evaluated_at, o.payload "
            "FROM draws d JOIN outcomes o USING(round) "
            "WHERE d.round = (SELECT MAX(round) FROM draws)").fetchone()
    if row is None:
        return False
    draw, numbers, bonus, evaluated_at, payload = row
    age = datetime.now(timezone.utc) - datetime.fromisoformat(evaluated_at)
    if not timedelta(0) <= age < timedelta(hours=24):
        return False
    outcome = json.loads(payload)
    main_numbers = " ".join(map(str, json.loads(numbers)))
    hits = "、".join(map(str, outcome["hits"]))
    message = f"ロト6 第{draw}回の結果\n本数字 {main_numbers}\nボーナス {bonus}\n各口の一致数 {hits}"
    return send(message, f"evo-loto-result:{draw}:{evaluated_at}")


def deliver_research(path, identity, failed=False):
    batches = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    if not batches and not failed:
        return False
    processed = sum(batch["processed"] for batch in batches)
    labels = {"resource_budget": "実行時間・月間計算時間・保存容量のいずれかの上限に到達",
              "candidate_budget": "指定候補数に到達", "space_exhausted": "探索範囲を完了",
              "interrupted": "中断"}
    reason = "実行失敗。GitHub Actionsのログを確認" if failed else labels[batches[-1]["stop"]]
    message = f"EVO-Loto 研究実行\n保存済み処理件数 {processed}件\n{reason}"
    return send(message, f"evo-loto-research:{identity}")


def send(message, identity):
    retry_key = str(uuid5(NAMESPACE_URL, identity))
    try:
        return line_notify(message, enabled=True, retry_key=retry_key)
    except HTTPError as error:
        if error.code == 409 and error.headers.get("x-line-accepted-request-id"):
            return True
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast", type=Path)
    parser.add_argument("--result", action="store_true", help="Read the latest settled result from SQLite")
    parser.add_argument("--research", metavar="RUN_ATTEMPT")
    parser.add_argument("--failed", action="store_true")
    args = parser.parse_args()
    try:
        if args.research:
            sent = deliver_research(args.forecast, args.research, args.failed)
        elif args.result:
            sent = deliver_result(args.forecast)
        else:
            sent = deliver(json.loads(args.forecast.read_text()))
    except (OSError, ValueError, KeyError, sqlite3.Error):
        print('{"line_delivery":"failed"}')
        return 1
    print(json.dumps({"line_delivery": "accepted" if sent else "skipped"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
