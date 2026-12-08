"""Send a persisted forecast through LINE Messaging API."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from uuid import NAMESPACE_URL, uuid5

from .prediction import line_notify


def deliver(forecast):
    if datetime.fromisoformat(forecast["deadline"]) <= datetime.now(timezone.utc):
        return False
    identity = f"evo-loto:{forecast['round']}:{forecast['created_at']}"
    retry_key = str(uuid5(NAMESPACE_URL, identity))
    message = f"ロト6 第{forecast['round']}回\n{forecast['tickets']}\n{forecast['verification']}"
    try:
        return line_notify(message, enabled=True, retry_key=retry_key)
    except HTTPError as error:
        if error.code == 409 and error.headers.get("x-line-accepted-request-id"):
            return True
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("forecast", type=Path)
    args = parser.parse_args()
    try:
        sent = deliver(json.loads(args.forecast.read_text()))
    except (OSError, ValueError, KeyError):
        print('{"line_delivery":"failed"}')
        return 1
    print(json.dumps({"line_delivery": "accepted" if sent else "skipped"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
