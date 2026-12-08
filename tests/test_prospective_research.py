import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from random import Random
from zoneinfo import ZoneInfo

import pytest

from src.evo_loto import champion
from src.evo_loto.experiments import negative_control
from src.evo_loto.models import Model, generate
from src.evo_loto.prediction import predict, settle
from src.evo_loto.research import run
from src.evo_loto.storage import canonical, connect, now


def load_draws(db, last_day, count=64):
    rng = Random(43)
    for number in range(1, count + 1):
        day = last_day - timedelta(days=count - number)
        *numbers, bonus = rng.sample(range(1, 44), 7)
        db.execute("INSERT INTO draws VALUES (?,?,?,?,?,?,?,?)",
                   (number, day.isoformat(), canonical(sorted(numbers)), bonus, "{}", "fixture", "", now()))
    db.commit()


def test_prediction_preregisters_frozen_models_and_control():
    tokyo = ZoneInfo("Asia/Tokyo")
    cutoff = datetime.now(tokyo).replace(hour=23, minute=59, second=59, microsecond=999999)
    with closing(connect(":memory:")) as db:
        load_draws(db, cutoff.date() - timedelta(days=1))
        run(db, budget=4)
        predict(db, cutoff.isoformat(), dry_run=True)
        assert champion.status(db)["competitions"] == []
        forecast = predict(db, cutoff.isoformat(), commit="test")
        assert len(forecast["control_tickets"]) == 5
        assert sum(forecast["marginals"]["main_number_probabilities"]) == pytest.approx(6)
        entry = champion.status(db)["competitions"][0]
        assert (entry["start_round"], entry["end_round"]) == (65, 128)
        assert predict(db, cutoff.isoformat(), seed=999) == forecast
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("UPDATE competitions SET end_round=130")
        db.rollback()
        db.execute("INSERT INTO draws VALUES (?,?,?,?,?,?,?,?)",
                   (65, cutoff.date().isoformat(), canonical([1, 2, 3, 4, 5, 6]),
                    7, "{}", "fixture", "", now()))
        db.commit()
        assert settle(db) == 1
        outcome = json.loads(db.execute("SELECT payload FROM outcomes WHERE round=65").fetchone()[0])
        assert outcome["probability_metrics"]["draws"] == 1
        assert outcome["competition"]["id"] == entry["id"]
        assert outcome["competition"]["baseline"] == outcome["baseline"]["hits"][0]
        assert champion.current(db) is None


def test_promotion_requires_closed_cohort_evidence_and_records_incumbent():
    candidate = Model(generate(9, 0)).serialize()
    replacement = Model(generate(9, 1)).serialize()
    with closing(connect(":memory:")) as db:
        first = champion.active(db, 1, [(candidate, {}, 0.)], False)
        assert first[1] == candidate
        for number in range(1, 65):
            result = {"competition": {"id": first[0], "candidate": 2, "baseline": 0}}
            db.execute("INSERT INTO outcomes VALUES (?,?,?)", (number, now(), canonical(result)))
        champion.close_finished(db, 63)
        assert champion.current(db) is None
        champion.close_finished(db, 64)
        assert canonical(champion.current(db)) == canonical(candidate)
        second = champion.active(db, 65, [(replacement, {}, 0.)], False)
        assert canonical(second[2]) == canonical(candidate)
        for number in range(65, 129):
            result = {"competition": {"id": second[0], "candidate": 1, "baseline": 0, "incumbent": 2}}
            db.execute("INSERT INTO outcomes VALUES (?,?,?)", (number, now(), canonical(result)))
        champion.close_finished(db, 128)
        assert canonical(champion.current(db)) == canonical(candidate)
        assert champion.status(db)["competitions"][0]["decision"]["status"] == "not_promoted"


def test_negative_control_is_reproducible_and_isolated():
    with closing(connect(":memory:")) as db:
        load_draws(db, datetime.now().date())
        result = negative_control(db, budget=3, replicates=3, seed=42, evolve=True)
        assert result == negative_control(db, budget=3, replicates=3, seed=42, evolve=True)
        assert len(result["null_max_fitness"]) == 3
        assert 0.25 <= result["p_mc"] <= 1
        assert db.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM research_experiments").fetchone()[0] == 1
    with closing(connect(":memory:")) as db:
        load_draws(db, datetime.now().date())
        assert result == negative_control(db, budget=3, replicates=3, seed=42, evolve=True)


def test_line_delivery_uses_stable_retry_key_and_skips_expired(monkeypatch):
    from datetime import timezone
    from urllib.error import HTTPError

    from src.evo_loto import line_delivery

    current = datetime.now(timezone.utc)
    forecast = {"round": 65, "created_at": current.isoformat(),
                "deadline": (current + timedelta(days=1)).isoformat(),
                "tickets": [[1, 2, 3, 4, 5, 6]], "verification": "research"}
    sent = []

    def send(message, *, enabled, retry_key):
        assert enabled
        sent.append((message, retry_key))
        if len(sent) == 2:
            raise HTTPError("https://api.line.me", 409, "Conflict",
                            {"x-line-accepted-request-id": "accepted"}, None)
        return True

    monkeypatch.setattr(line_delivery, "line_notify", send)
    assert line_delivery.deliver(forecast)
    assert line_delivery.deliver(forecast)
    assert sent[0] == sent[1]
    forecast["deadline"] = current.isoformat()
    assert not line_delivery.deliver(forecast)
    assert len(sent) == 2


def test_line_result_sends_only_recent_settled_latest_draw(monkeypatch, tmp_path):
    from datetime import date, timezone

    from src.evo_loto import line_delivery
    from src.evo_loto.storage import canonical

    database = tmp_path / "state.sqlite3"
    messages = []
    def send(*args):
        messages.append(args)
        return True

    monkeypatch.setattr(line_delivery, "send", send)
    with closing(connect(database)) as db:
        load_draws(db, date(2026, 1, 1))
        assert not line_delivery.deliver_result(database)
        current = datetime.now(timezone.utc)
        db.execute("INSERT INTO outcomes VALUES (?,?,?)",
                   (64, (current - timedelta(days=2)).isoformat(), canonical({"hits": [2, 3]})))
        db.commit()
        assert not line_delivery.deliver_result(database)
        db.execute("UPDATE outcomes SET evaluated_at=?", (current.isoformat(),))
        db.commit()
        assert line_delivery.deliver_result(database)
        assert line_delivery.deliver_result(database)
    assert messages[0] == messages[1]
    assert "第64回" in messages[0][0]
    assert "各口の一致数 2、3" in messages[0][0]


def test_line_research_reports_saved_batches_and_failures(monkeypatch, tmp_path):
    from src.evo_loto import line_delivery

    monkeypatch.setattr(line_delivery, "send", lambda message, identity: (message, identity))
    path = tmp_path / "batches.jsonl"
    assert not line_delivery.deliver_research(path, "run:1")
    message, _ = line_delivery.deliver_research(path, "run:1", failed=True)
    assert "実行失敗" in message
    assert "0件" in message
    path.write_text('{"processed":24,"stop":"candidate_budget"}\n'
                    '{"processed":3,"stop":"resource_budget"}\n')
    message, identity = line_delivery.deliver_research(path, "run:2")
    assert "27件" in message
    assert "上限に到達" in message
    assert identity == "evo-loto-research:run:2"


def test_champion_line_notification_uses_recent_promoted_decision(monkeypatch, tmp_path):
    from src.evo_loto import line_delivery

    database = tmp_path / "state.sqlite3"
    monkeypatch.setattr(line_delivery, "send", lambda message, identity: (message, identity))
    candidate = canonical({"hypothesis_id": "model-a"})
    better = champion.decide(2, [{"candidate": 2, "baseline": 0} for _ in range(64)], False)
    worse = champion.decide(3, [{"candidate": 0, "baseline": 2} for _ in range(64)], False)
    with closing(connect(database)) as db:
        assert not line_delivery.deliver_champion(database)
        old = (datetime.fromisoformat(now()) - timedelta(days=2)).isoformat()
        db.execute("INSERT INTO competitions VALUES (?,?,?,?,?,?,?,?)",
                   (1, 1, 64, old, candidate, None, canonical(better), old))
        db.commit()
        assert not line_delivery.deliver_champion(database)
        for identifier, first, decision in ((2, 65, better), (3, 129, worse)):
            timestamp = now()
            db.execute("INSERT INTO competitions VALUES (?,?,?,?,?,?,?,?)",
                       (identifier, first, first + 63, timestamp,
                        candidate, None, canonical(decision), timestamp))
        db.commit()
    message, identity = line_delivery.deliver_champion(database)
    assert "第65〜128回、評価 64件" in message
    assert "無作為対照との差 +2.000個／口" in message
    assert identity.startswith("evo-loto-champion:2:")
    assert line_delivery.deliver_champion(database) == (message, identity)


def test_line_workflow_failure_links_to_the_failed_attempt(monkeypatch):
    from src.evo_loto import line_delivery

    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/evo-loto")
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setattr(line_delivery, "send", lambda message, identity: (message, identity))
    message, identity = line_delivery.deliver_workflow_failure("maintenance")
    assert "メンテナンスのワークフローが失敗" in message
    assert "https://github.com/example/evo-loto/actions/runs/123/attempts/2" in message
    assert identity == "evo-loto-failure:maintenance:example/evo-loto:123:2"
