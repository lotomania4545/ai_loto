"""EVO-Loto operator entry point."""
import argparse
import json
import os
import signal
import sqlite3
import sys
from contextlib import closing, contextmanager
from html import escape
from pathlib import Path

from . import champion, research
from .experiments import CONTROL_PROTOCOL, negative_control
from .halving import ALLOCATIONS
from .ensemble import ENSEMBLE_MODES, TICKET_POLICIES
from .evaluation import null_distribution
from .mathematics import DOMAINS
from .multiobjective import select as pareto_select
from .nested_validation import NESTED_PROTOCOL, NESTED_STRATEGIES, nested_validation
from .parquet_export import MAX_ROWS, export_evaluations
from .preregistered import comparisons, register, resolve, resolve_ready
from .prediction import line_notify, predict, settle
from .search_spaces import STRATEGIES, space_size
from .storage import audit_draws, backup, connect, history, ingest, validate_history, version


@contextmanager
def research_signals():
    interrupted = False

    def stop(_signum, _frame):
        nonlocal interrupted
        interrupted = True

    def requested():
        return interrupted

    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.signal(sig, stop) for sig in signals}
    try:
        yield requested
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def parser():
    root = argparse.ArgumentParser(prog="evo-loto")
    root.add_argument("--db", default=os.environ.get("EVO_DB", "evo-loto.sqlite3"))
    commands = root.add_subparsers(dest="group", required=True)
    commands.add_parser("init")

    def add(group, actions):
        nested = commands.add_parser(group).add_subparsers(dest="action", required=True)
        return {action: nested.add_parser(action) for action in actions}

    data = add("data", ("update", "validate", "audit"))
    data["update"].add_argument(
        "--source", default=os.getenv("EVO_DATA_SOURCE") or os.getenv("EVO_CSV_SOURCE") or "lotto-data-hub",
        help="data source (default: lotto-data-hub). Accepts a local or HTTPS CSV.",
    )
    data["update"].add_argument("--verify", default=os.getenv("EVO_VERIFY_SOURCE"))
    data["audit"].add_argument("--reference", default="lotto-data-hub",
                               help="Verification source (default: lotto-data-hub), or a local or HTTPS CSV")
    data["audit"].add_argument("--require-latest", action="store_true",
                               help="Require the reference to contain the latest stored draw")
    methods = add("research", ("plan", "run", "resume", "status", "benchmark"))
    methods["benchmark"].add_argument("--seed", type=int, default=0)
    methods["plan"].add_argument("--domain", choices=("all", *DOMAINS), default="all")
    methods["plan"].add_argument("--strategy", choices=STRATEGIES, default="coverage")
    methods["plan"].add_argument("--allocation", choices=ALLOCATIONS, default="fixed")
    methods.update({"evolve": add("evolve", ("run",))["run"]})
    for method in ("run", "resume", "evolve"):
        command = methods[method]
        command.add_argument("--domain", choices=("all", *DOMAINS), default="all")
        command.add_argument("--seed", type=int, default=0)
        command.add_argument("--budget", type=int, default=24)
        command.add_argument("--minutes", type=int, default=5)
        command.add_argument("--workers", type=int, default=1)
        command.add_argument("--monthly-minutes", type=int, default=60)
        command.add_argument("--storage-mb", type=int, default=64)
        command.add_argument("--dry-run", action="store_true")
        command.add_argument("--allocation", choices=ALLOCATIONS, default="fixed")
        if method != "evolve":
            command.add_argument("--strategy", choices=STRATEGIES, default="coverage")
    evaluation = add("evaluate", ("run", "holdout", "nested", "register-comparison", "resolve-comparison"))
    holdout = evaluation["holdout"]
    holdout.add_argument("--train-window", type=int)
    registration = evaluation["register-comparison"]
    registration.add_argument("--first-round", required=True, type=int)
    registration.add_argument("--strategy", required=True, choices=NESTED_STRATEGIES)
    registration.add_argument("--comparator", required=True, choices=NESTED_STRATEGIES)
    evaluation["resolve-comparison"].add_argument("plan_id")
    nested = evaluation["nested"]
    nested.add_argument("--seed", type=int, default=0)
    nested.add_argument("--domain", choices=("all", *DOMAINS), default="all")
    nested.add_argument("--strategy", choices=NESTED_STRATEGIES, default="grid")
    nested.add_argument("--candidates", type=int, default=8)
    nested.add_argument("--folds", type=int, default=4)
    nested.add_argument("--inner-rounds", type=int, default=16)
    nested.add_argument("--outer-rounds", type=int, default=8)
    nested.add_argument("--train-window", type=int)
    nested.add_argument("--end-round", type=int, help="Last outer evaluation round")
    holdout.add_argument("--seed", type=int, default=0)
    holdout.add_argument("--ensemble-members", type=int, default=0)
    holdout.add_argument("--ensemble-mode", choices=ENSEMBLE_MODES, default="rank")
    holdout.add_argument("--ticket-policy", choices=TICKET_POLICIES, default="rank")
    control = add("experiment", ("negative-control",))["negative-control"]
    control.add_argument("--budget", type=int, default=12)
    control.add_argument("--replicates", type=int, default=19)
    control.add_argument("--seed", type=int, default=0)
    control.add_argument("--evolve", action="store_true")
    control.add_argument("--strategy", choices=STRATEGIES, default="coverage")
    control.add_argument("--allocation", choices=ALLOCATIONS, default="fixed")
    add("models", ("rank", "champion", "pareto"))
    forecast = commands.add_parser("predict")
    forecast.add_argument("--deadline", default=os.getenv("EVO_PREDICTION_DEADLINE"))
    forecast.add_argument("--tickets", type=int, default=5)
    forecast.add_argument("--seed", type=int, default=0)
    forecast.add_argument("--ensemble-members", type=int, default=os.getenv("EVO_ENSEMBLE_MEMBERS") or "0")
    forecast.add_argument("--ensemble-mode", choices=ENSEMBLE_MODES,
                          default=os.getenv("EVO_ENSEMBLE_MODE") or "rank")
    forecast.add_argument("--ticket-policy", choices=TICKET_POLICIES,
                          default=os.getenv("EVO_TICKET_POLICY") or "rank")
    forecast.add_argument("--commit", default=os.getenv("GITHUB_SHA"))
    forecast.add_argument("--dry-run", action="store_true")
    forecast.add_argument("--notify", action="store_true")
    for command in add("report", ("daily", "weekly")).values():
        command.add_argument("--output", type=Path, required=True)
    add("system", ("doctor", "backup"))["backup"].add_argument("--output", type=Path, required=True)
    parquet = add("export", ("parquet",))["parquet"]
    parquet.add_argument("--output", type=Path, required=True)
    parquet.add_argument("--data-version")
    parquet.add_argument("--max-rows", type=int, default=MAX_ROWS)
    return root


def report(db, output):
    summary = research.status(db)
    ranked = research.ranking(db, version(db))
    rows = ["# EVO-Loto 研究報告", "",

            f"- 生成 {summary['generated']}件", f"- ユニーク {summary['unique']}件",
            f"- 実評価 {summary['evaluated']}件", f"- ウォークフォワード {summary['walk_forward']}件",
            f"- 研究計算時間 {summary['worker_seconds']:.2f}秒",
            "- 理論候補数は未算定"]
    latest_import = db.execute(
        "SELECT inserted, rejected, rounds FROM imports "
        "LEFT JOIN import_feed_omissions ON imports.id=import_feed_omissions.import_id "
        "ORDER BY imports.id DESC LIMIT 1").fetchone()
    gaps = validate_history(history(db))
    if latest_import or gaps:
        quality = ["", "## 抽選データ品質", ""]
        if latest_import:
            inserted, rejected, omitted = latest_import
            quality.append(f"- 最新の取り込み。追加 {inserted}件、拒否 {rejected}件。")
            if omitted:
                rounds = json.loads(omitted)
                example = "、".join(f"第{number}回" for number in rounds[:10])
                quality.append(f"- 配信元に見つからない保存済みの抽選 {len(rounds)}件（{example}）。")
        quality.append(f"- 回番号または日付の連続性異常 {len(gaps)}件。")
        if gaps:
            quality.extend(f"- 第{previous}回 → 第{following}回。" for previous, following in gaps[:10])
        rows.extend(quality)
    rows.extend(["", "## 数学分野別の評価件数", ""])
    rows.extend(f"- {domain} {count}件" for domain, count in summary["domains"].items())
    rows.extend(["", "## 探索方式別の候補件数", ""])
    for strategy, counts in summary["strategies"].items():
        rows.append(f"- {strategy} 生成 {counts['generated']}件、評価 {counts['evaluated']}件")
    if summary["halving_rungs"]:
        rungs = summary["halving_rungs"]
        rows.append(f"- Successive Halving の追加評価。12回評価 {rungs.get(1, 0)}件、"
                    f"最終評価 {rungs.get(2, 0)}件")
    rows.extend(["", "## 探索期間のモデル成績", "",
                 "| ID | 数学分野 | モデル方式 | 評価回 | 平均一致 | 3+ | 4+ | 5+ | 6 | 回収率 |",
                 "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for spec, metrics, _ in ranked:
        rates = " | ".join(f"{metrics['rates'][str(k)]:.2%}" for k in range(3, 7))
        roi = metrics["return_ratio"]
        ratio = "欠損" if roi is None else f"{roi:.2%}"
        rows.append(f"| {spec['hypothesis_id'][:12]} | {spec['mathematical_domain']} | "
                    f"{spec['prediction_method']} | {metrics['start_round']}–{metrics['end_round']} | {metrics['mean']:.3f} | "
                    f"{rates} | {ratio} |")
    calibrated = [(spec, metrics["probability_metrics"]) for spec, metrics, _ in ranked
                  if metrics.get("probability_metrics")]
    if calibrated:
        rows.extend(["", "## 本数字ごとの確率評価（探索期間）", "",
                     "| モデル | Brier | 一様 Brier | Log Loss | 一様 Log Loss | 校正誤差 |",
                     "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for spec, metrics in calibrated:
            values = " | ".join(f"{metrics[key]:.4f}" for key in
                                ("brier", "uniform_brier", "log_loss", "uniform_log_loss", "ece"))
            rows.append(f"| {spec['hypothesis_id'][:12]} | {values} |")
    rows.extend(["", f"1口の無作為予測の理論平均一致数は {36 / 43:.3f} です。",
                 "", "## 確定予測と前向き評価", ""])
    for draw, payload, outcome in db.execute(
        "SELECT f.round, f.payload, o.payload FROM forecasts f LEFT JOIN outcomes o USING(round) "
        "ORDER BY f.round DESC LIMIT 10"
    ):
        forecast = json.loads(payload)
        rows.append(f"- 第{draw}回 {forecast['created_at']} " +
                    " / ".join("-".join(map(str, t)) for t in forecast["tickets"]))
        if outcome:
            result = json.loads(outcome)
            rows.append(f"  - 一致数 {result['hits']}。無作為対照 {result['baseline']['hits']}。")
            metrics = result.get("probability_metrics")
            if metrics:
                rows.append(f"  - 本数字の Brier {metrics['brier']:.4f}、"
                            f"一様基準 {metrics['uniform_brier']:.4f}。"
                            f"Log Loss {metrics['log_loss']:.4f}、"
                            f"一様基準 {metrics['uniform_log_loss']:.4f}。")
    selection = champion.status(db)
    rows.extend(["", "## Champion / Challenger", "",
                 f"- Champion {selection['champion'] or '未昇格'}"])
    for entry in selection["competitions"][:10]:
        status = entry["decision"]["status"] if entry["decision"] else "前向き評価中"
        rows.append(f"- 第{entry['start_round']}〜{entry['end_round']}回 "
                    f"{entry['challenger'][:12]} {status}")
    latest_holdout = db.execute(
        "SELECT metrics FROM holdouts WHERE json_type(metrics,'$.ensemble_definition') IS NOT NULL "
        "ORDER BY end_round DESC LIMIT 1").fetchone()
    if latest_holdout:
        holdout = json.loads(latest_holdout[0])
        definition = holdout["ensemble_definition"]
        single = holdout["single_model"]["metrics"]
        rows.extend(["", "## アンサンブルのホールドアウト評価", "",
                     f"- 選定は第{holdout['selection_end_round']}回まで、"
                     f"評価は第{holdout['start_round']}〜{holdout['end_round']}回。",
                     f"- {len(definition['members'])}モデル ({definition['prediction_method']} / "
                     f"{definition.get('ticket_policy', 'rank')}) の平均一致数 {holdout['mean']:.3f}、"
                     f"単体 {single['mean']:.3f}、一様予測の理論平均 {holdout['null_mean']:.3f}。"])
        if "rank_ensemble" in holdout:
            rows.append(f"- 順位アンサンブル {holdout['rank_ensemble']['mean']:.3f}。")
        if "same_mode_rank_tickets" in holdout:
            rows.append(f"- 確率合成・順位方式 {holdout['same_mode_rank_tickets']['mean']:.3f}。")
        for policy, label in (("pair", "ペア"), ("triple", "3数字共起"), ("shape", "格子図形")):
            comparison = holdout.get(f"same_mode_{policy}_tickets")
            if comparison:
                rows.append(f"- 同じ合成方式・{label} {comparison['mean']:.3f}。")
    latest_nested = db.execute("SELECT payload FROM research_experiments WHERE protocol=? "
                               "ORDER BY created_at DESC LIMIT 1", (NESTED_PROTOCOL,)).fetchone()
    if latest_nested:
        nested = json.loads(latest_nested[0])
        window = nested["settings"]["train_window"]
        rows.extend(["", "## ネストした時系列評価", "",
                     f"- 外側評価 {nested['outer_draws']}回、学習窓 {str(window) + '回' if window else '拡張'}。",
                     f"- 平均一致 {nested['mean']:.3f}、無作為対照 {nested['baseline_mean']:.3f}。"])
    for index, (_, plan, result, block) in enumerate(comparisons(db)):
        if index == 0:
            rows.extend(["", "## 事前登録した探索方式の比較", ""])
        first, end = plan["first_round"], plan["end_round"]
        left, right = plan["strategies"]
        label = f"- 第{first}〜{end}回、{left} / {right}"
        if result:
            first_eval, second_eval = result["evaluations"]
            rows.append(f"{label}。平均一致 {first_eval['mean']:.3f} / {second_eval['mean']:.3f}、"
                        f"差 {result['mean_difference']:+.3f}。")
        elif block:
            reason = escape(" ".join(block["reason"].split()), quote=False)
            rows.append(f"{label}。評価保留。直近の理由「{reason}」。")
        else:
            rows.append(f"{label}。未確定。評価開始可能回は第{end + 16}回。")
    experiments = db.execute("SELECT payload FROM research_experiments WHERE protocol=? "
                             "ORDER BY created_at DESC LIMIT 1", (CONTROL_PROTOCOL,))
    latest = experiments.fetchone()
    if latest:
        control = json.loads(latest[0])
        rows.extend(["", "## 探索の負の対照", "",
                     f"- {control.get('strategy', 'coverage')} / {control.get('allocation', 'fixed')}、模擬履歴 {control['simulated_searches']}件、"
                     f"各{control['candidates_per_search']}候補、Monte Carlo p={control['p_mc']:.3f}"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return {"report": str(output)}


def dispatch(db, args):
    group, action = args.group, getattr(args, "action", "")
    match (group, action):
        case ("init", _):
            return {"initialized": True}
        case ("data", "update"):
            result = ingest(db, args.source, args.verify)
            result["discontinuities"] = validate_history(history(db))
            result["settled"] = 0
            result["comparisons"] = []
            if not (result["rejected"] or result["discontinuities"] or result.get("missing_from_reference")):
                result["settled"] = settle(db)
                result["comparisons"] = resolve_ready(db)
            return result
        case ("data", "validate"):
            draws = history(db)
            return {"draws": len(draws), "discontinuities": validate_history(draws),
                    "version": version(db)}
        case ("research", "status"):
            return research.status(db)
        case ("research", "plan"):
            return {"domains": research.status(db)["domains"], "requested": args.domain,
                    "layouts": 14, "widths": list(range(2, 23)), "strategy": args.strategy,
                    "allocation": args.allocation,
                    "theoretical_candidates": space_size(args.strategy, args.domain)}
        case ("research", "benchmark"):
            from .models import generate

            draws = research.eligible_history(db, history(db))[:-16]
            if len(draws) < 32 or validate_history(draws):
                raise ValueError("benchmark requires continuous historical data")
            metrics, seconds = research.evaluate_candidate(generate(args.seed, 0), draws, args.seed)
            return {"metrics": metrics, "seconds": seconds, "null": null_distribution()}
        case ("research" | "evolve", "run" | "resume"):
            strategy = getattr(args, "strategy", "coverage")
            if args.dry_run:
                return {"dry_run": True, "domain": args.domain, "budget": args.budget,
                        "strategy": strategy, "allocation": args.allocation}
            with research_signals() as stop_requested:
                return research.run(db, args.seed, args.domain, args.budget, args.minutes, args.workers,
                                    group == "evolve", args.monthly_minutes, args.storage_mb,
                                    stop_requested, strategy, args.allocation)
        case ("models", "champion"):
            return champion.status(db)
        case ("experiment", "negative-control"):
            return negative_control(db, args.budget, args.replicates, args.seed, args.evolve, args.strategy,
                                    args.allocation)
        case ("models", "pareto"):
            shortlist = research.ranking(db, version(db), 128)
            return {"shortlist_size": len(shortlist),
                    "front": pareto_select(shortlist, len(shortlist), first_front_only=True)}
        case ("models", "rank"):
            return {"ranking": research.ranking(db, version(db))}
        case ("evaluate", "register-comparison"):
            return register(db, args.first_round, args.strategy, args.comparator)
        case ("evaluate", "resolve-comparison"):
            return resolve(db, args.plan_id)
        case ("evaluate", "nested"):
            return nested_validation(db, seed=args.seed, domain=args.domain, strategy=args.strategy,
                                     candidates=args.candidates, folds=args.folds, inner_rounds=args.inner_rounds,
                                     outer_rounds=args.outer_rounds, train_window=args.train_window, end_round=args.end_round)
        case ("evaluate", "holdout"):
            return research.evaluate_holdout(db, args.seed, args.ensemble_members,
                                             args.ensemble_mode, args.ticket_policy, args.train_window)
        case ("evaluate", "run"):
            return {"settled": settle(db)}
        case ("predict", _):
            if not args.deadline:
                raise ValueError("prediction deadline required")
            result = predict(db, args.deadline, args.tickets, args.seed, args.dry_run, args.commit,
                             args.ensemble_members, args.ensemble_mode, args.ticket_policy)
            if args.notify and not args.dry_run:
                result["line_sent"] = line_notify(
                    f"ロト6 第{result['round']}回\n{result['tickets']}\n{result['verification']}",
                    enabled=True)
            return result
        case ("report", _):
            return report(db, args.output)
        case ("system", "backup"):
            return backup(db, args.output)
        case ("system", "doctor"):
            integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
            return {"integrity": integrity, "discontinuities": validate_history(history(db))}
    raise ValueError("unknown command")


def main():
    args = parser().parse_args()
    try:
        if (args.group == "system" and args.action == "backup"
                and not Path(args.db).is_file()):
            raise ValueError("backup requires an existing on-disk SQLite database")
        if args.group == "data" and args.action == "audit":
            uri = Path(args.db).resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                result = audit_draws(db, args.reference, require_latest=args.require_latest)
        elif args.group == "export":
            result = export_evaluations(Path(args.db), args.output,
                                        data_version=args.data_version, max_rows=args.max_rows)
        else:
            with closing(connect(args.db)) as db:
                result = dispatch(db, args)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return int(bool(result.get("discontinuities") or result.get("rejected")
                        or result.get("missing_from_reference") or result.get("integrity", "ok") != "ok"))
    except (ValueError, OSError, sqlite3.Error) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
