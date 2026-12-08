# ai_loto - AI Lottery Prediction System

Complete automated AI-powered lottery prediction system with:
- Automatic data acquisition
- Data validation & preprocessing
- Feature engineering
- Multiple ML models
- Backtesting with Walk Forward validation
- Ensemble predictions
- Automated retraining & prediction
- GitHub Actions orchestration

## Project Status

🚧 **Under Development** - Phase 1: Requirements Definition

---

## Architecture Overview

```
Data Acquisition
    ↓
Validation & Preprocessing
    ↓
Feature Engineering
    ↓
Model Training (Multiple models)
    ↓
Backtesting & Evaluation
    ↓
Ensemble & Prediction
    ↓
Notification
    ↓
Actual Result Comparison
    ↓
Retrain Loop
```

## Directory Structure

```
ai_loto/
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── acquisition.py
│   │   └── validation.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── processor.py
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   └── engineering.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── baseline.py
│   │   ├── frequency.py
│   │   ├── gap.py
│   │   ├── ensemble.py
│   │   └── ml/
│   │       ├── __init__.py
│   │       ├── model1.py
│   │       └── model2.py
│   │
│   ├── backtest/
│   │   ├── __init__.py
│   │   └── engine.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py
│   │
│   ├── prediction/
│   │   ├── __init__.py
│   │   └── predictor.py
│   │
│   ├── notification/
│   │   ├── __init__.py
│   │   └── notifier.py
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logging.py
│       └── helpers.py
│
├── tests/
│   ├── __init__.py
│   ├── test_data.py
│   ├── test_validation.py
│   ├── test_features.py
│   ├── test_models.py
│   ├── test_backtest.py
│   └── test_prediction.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   ├── predictions/
│   └── results/
│
├── configs/
│   ├── config.yaml
│   └── model_config.yaml
│
├── .github/
│   └── workflows/
│       ├── data_update.yml
│       ├── train_predict.yml
│       ├── evaluate.yml
│       └── result_compare.yml
│
└── notebooks/
    └── (exploratory notebooks - optional)
```

---

## Setup & Installation

```bash
# Clone repository
git clone https://github.com/lotomania4545/ai_loto.git
cd ai_loto

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install in development mode
pip install -e .
```

---

## Configuration

See `configs/config.yaml` for:
- Target lottery (Loto 6, Loto 7, Mini Loto, etc.)
- Data source URLs
- Feature parameters
- Model configurations
- Backtest settings
- Ensemble weights
- Notification settings

---

## GitHub Actions Workflows

### 1. data_update.yml
- Scheduled data acquisition
- Data validation
- Update historical data

### 2. train_predict.yml
- Feature engineering
- Model training on new data
- Backtesting
- Model evaluation
- Model comparison
- Ensemble weight determination
- Generate next prediction
- Send notification

### 3. evaluate.yml
- Compare prediction with actual result
- Update model performance history
- Model version tracking

### 4. result_compare.yml
- Fetch actual lottery result
- Compare with predictions
- Calculate hit count
- Update model metrics

---

## Development

### Phase Checklist

- [ ] Phase 1: Requirements Definition
- [ ] Phase 2: Architecture Design
- [ ] Phase 3: Directory Structure
- [ ] Phase 4: Dependencies
- [ ] Phase 5-8: Data Acquisition & Storage
- [ ] Phase 9-21: Data Analysis & Features
- [ ] Phase 22-30: Models & Baselines
- [ ] Phase 31-38: Backtesting & Evaluation
- [ ] Phase 39-44: Ensemble & Generation
- [ ] Phase 45-49: Prediction & Retraining
- [ ] Phase 50-67: Automation & Testing
- [ ] Phase 68: Final Report

---

## Running Locally

### Update data
```bash
python -m src.data.acquisition
```

### Validate data
```bash
python -m src.data.validation
```

### Generate features
```bash
python -m src.features.engineering
```

### Train models & generate prediction
```bash
python -m src.models.train_predict
```

### Backtest
```bash
python -m src.backtest.engine
```

### Run tests
```bash
pytest tests/
```

---

## Testing

All components have unit tests:
- Data acquisition & validation
- Feature engineering
- Models
- Backtesting
- Ensemble
- Prediction
- Notification

---

## Data Format

All data files are in consistent format (details in config.yaml).

Data flow:
```
data/raw/ (Original data)
    ↓
data/processed/ (Validated & normalized)
    ↓
data/features/ (Generated features)
    ↓
data/predictions/ (Model predictions)
    ↓
data/results/ (Comparison results)
```

---

## Monitoring & Logs

All operations produce logs for troubleshooting:
- Data updates
- Validation failures
- Training progress
- Model performance
- Prediction generation
- Notification delivery

---

## Security

- No secrets in source code
- GitHub Secrets for sensitive info
- Secure notification channels
- Data validation at every step

---

## License

(To be determined)

---

## Author

lotomania4545

---

*Last updated: 2026-08-11*

## EVO-Loto 研究 CLI

Python 3.12 のリポジトリルートから標準ライブラリだけで実行できます。

    python -m src.evo_loto.cli init
    python -m src.evo_loto.cli data update
    python -m src.evo_loto.cli data validate
    python -m src.evo_loto.cli research run --budget 24 --workers 2
    python -m src.evo_loto.cli research resume --budget 24 --workers 2
    python -m src.evo_loto.cli report weekly --output reports/evo-loto.md

CSV の必須ヘッダーは **round,date,n1,n2,n3,n4,n5,n6,bonus** です。日付は ISO 形式です。winners1〜winners5、prize1〜prize5、carryover は整数または空欄です。本数字は集合として保存します。ローカルファイルとリダイレクトなしの HTTPS CSV が使用できます。LAT とみずほ銀行の利用条件・形式は未確認です。公式照合には公式情報から整形した CSV が必要です。

### 代替データ源

**lotto-data-hub** は GitHub で公開しているロト6の履歴 JSON を取得します。回号、抽選日、本数字とボーナス数字を取り込み、欠番・重複回・形式異常がある配信は取り込み前に拒否します。賞金・当選口数・キャリーオーバーは配信に含まれず、既存の賞金情報は保持されます。取り込み時に既存記録と当選結果が異なる場合は隔離します。 [公開データとライセンス](https://github.com/tk030-lotto/lotto-data-hub)

配信リポジトリは MIT ライセンスを掲載しています。元データ提供元の再配布条件とみずほ銀行による公式照合は未確認です。公開状態ブランチへの履歴の再掲載は、運用前にデータの利用条件を確認してください。既存の CSV 取り込みと照合も使えます。

    python -m src.evo_loto.cli data update --source ./loto6.csv --verify ./official-normalized.csv

### GitHub からの操作

既定ブランチに反映されると、データ取得は月・火・木・金曜日の22:17（日本時間）に自動実行されます。状態保存とデータ取得以外の定期ジョブは初期状態で無効です。状態保存を有効にするまでは取得と検証結果が Actions ログに残り、SQLite はランナー内の一時ファイルになります。Actions 無料枠とデータ公開条件を確認してから、Actions Variables の **ENABLE_EVO_STATE_WRITES** を true にしてください。既定ブランチの Actions → **EVO-Loto manual control** → **Run workflow** から操作できます。研究・予測・保守などの定期実行は **ENABLE_EVO_SCHEDULES**、定期研究・進化はさらに **ENABLE_SCHEDULED_RESEARCH** を使用します。

状態と REPORT.md は **evo-state** ブランチに保存します。研究の再開には同じデータ版、シード、分野を使用します。ローカルでは最後にコミットしたバッチから、Actions では最大24候補ごとに状態を push し、キャンセル後は最後に push が成功した状態から再開します。ローカルで SIGTERM または Ctrl+C を受けるとバッチ境界で停止します。強制終了からは最後の SQLite コミットを使用します。

データ更新の既定は **lotto-data-hub** です。**EVO_DATA_SOURCE** または **EVO_CSV_SOURCE** で上書きでき、CLI の **--source** が最優先です。照合用 **EVO_VERIFY_SOURCE** には確認済み CSV を指定できます。予測には対象回の当日（日本時間）の ISO 8601 締切、または定期実行用の **EVO_CUTOFF**（日本時間 HH:MM:SS）が必要です。休日変更、直前回の取り込み、実際の発表日程を確認して運用してください。

実装別の状態と次回開始地点は [進捗](docs/PROGRESS.md) と [引き継ぎ](docs/HANDOVER.md) に記載しています。

### 前向き評価と負の対照

確定予測の生成時に、候補モデルと比較用の買い目を SQLite に事前登録します。1期は連続64抽選回です。終了時に48回以上を評価でき、比較用の最初の1口で無作為対照と現行 Champion の双方に対する基準を満たしたモデルを昇格させます。初回は無作為対照と比較します。昇格状況は週報と次の CLI で確認できます。

    python -m src.evo_loto.cli models champion
    python -m src.evo_loto.cli experiment negative-control --budget 12 --replicates 19 --evolve

負の対照は、観測履歴と同じ長さの公平な模擬抽選を生成し、候補生成・スクリーニング・選抜を同じ条件で再実行します。指定した規模の探索に対する検証です。昇格の判定には前向き評価だけを使います。

一度評価したホールドアウトより前の履歴は、以後の探索の特徴量と評価対象から除外します。探索を再開するには、その後に48回以上の連続データが必要です。旧版の評価は SQLite に残り、現在の順位表は walk-v5 の評価から作成します。進化探索の親は同一設定で完了済みの候補から8候補ごとの境界で選びます。ワーカー数や1回の実行予算を変えても候補列は維持されます。


### 本数字の確率評価と SQLite バックアップ

モデルのスコア順位を、直前最大64回の観測と一様事前分布で校正します。本数字1〜43の周辺確率の合計は6になり、各6数字セットの当選確率とは区別します。Brier、Log Loss、校正誤差を週報に表示し、Brier と Log Loss は一様基準（各数字6/43）と比較します。前向きの確率評価は、抽選前に保存した値だけを使います。

ローカルのデータベースは次のコマンドでバックアップできます。出力先の親ディレクトリは先に用意してください。既存ファイルは上書きしません。バックアップを開いて、元のファイルを変えずに整合性を確認できます。

    python -m src.evo_loto.cli --db evo-loto.sqlite3 system backup --output evo-loto-backup.sqlite3
    python -m src.evo_loto.cli --db evo-loto-backup.sqlite3 system doctor


### 探索方式

既定の coverage に加え、grid、random、beam を選択できます。再開時は同じ方式・シード・分野を指定します。研究の手動ワークフローでは **search_strategy** で選択できます。

    python -m src.evo_loto.cli research plan --strategy grid
    python -m src.evo_loto.cli research run --strategy grid --domain lattice --budget 24
    python -m src.evo_loto.cli research resume --strategy grid --domain lattice --budget 24
    python -m src.evo_loto.cli experiment negative-control --strategy beam --budget 12 --replicates 19

grid は定義済みの有限グリッドを順番に調べます。全分野では26,694候補で、位置を扱う特徴量は2〜22列と14配置を対象に含めます。random はシードとカーソルから候補を抽出し、beam は直前の8候補のうち評価上位の最大4候補から近傍を探索します。週報は探索方式別の生成・評価件数を表示します。候補総数は数学的探索空間全体を表すものではありません。

### 評価予算の段階配分

Successive Halving は各8候補を直近8回で評価し、上位半分を12回で再評価します。さらに上位半分に最大64回のウォークフォワード評価と確率校正を割り当てます。通過判定は平均一致数で、同点時はモデルID順です。途中の評価は SQLite に保存され、次回は同じ配分条件で再開できます。

    python -m src.evo_loto.cli research run --strategy grid --allocation halving --budget 16
    python -m src.evo_loto.cli research resume --strategy grid --allocation halving --budget 16
    python -m src.evo_loto.cli experiment negative-control --strategy grid --allocation halving --budget 16

手動 Actions では **search_strategy** から **grid-halving** などを選択します。負の対照で Halving を使う場合は、候補予算を8の倍数にします。通常の研究では途中の候補数も指定でき、未完の8候補グループは次回に引き継ぎます。

### ベイズ最適化と機械学習モデル

    python -m src.evo_loto.cli research run --strategy bayesian --budget 24
    python -m src.evo_loto.cli research run --strategy ml --budget 2
    python -m src.evo_loto.cli experiment negative-control --strategy bayesian --budget 16

ベイズ探索では、同じ探索設定で完了した直近最大24候補の評価をガウス過程に与え、未評価のグリッド候補から期待成績と不確実性を考慮して次の候補を選びます。最初の評価前はシードで候補を決めます。同じ設定での再開と段階配分に対応します。

機械学習探索は、ロジスティック回帰、ガウス・ナイーブベイズ、ランダムフォレスト、勾配ブースティングの各9設定を標準ライブラリだけで評価します。各予測時点より前の最大32回から頻度、出現間隔、直近出現を使って学習し、通常のウォークフォワードで評価します。探索時点の結果は独立した前向き成績と区別します。


木ベースだけを探索するには **tree** を選びます。ランダムフォレストは抽選回を単位として再標本化し、深さ最大2の木4本を平均します。勾配ブースティングは二値の対数損失の勾配を深さ1の木6本で近似します。木によるスコアも既存の校正・前向き評価を通じて検証します。

    python -m src.evo_loto.cli research run --strategy tree --budget 2
    python -m src.evo_loto.cli experiment negative-control --strategy tree --budget 8

### 評価済みモデルのアンサンブル

    python -m src.evo_loto.cli evaluate holdout --ensemble-members 3

評価済みの上位2〜5モデルの数字順位を、モデル順位の逆数で重み付けして組み合わせます。同点には平均順位を使います。ホールドアウトでは、選定済みアンサンブルと1位の単体モデルを同じ16回と同じ無作為対照で比較します。実行すると、その16回は使用済みのホールドアウトになります。

CLI の予測では **--ensemble-members**、GitHub Actions の予測では **EVO_ENSEMBLE_MEMBERS** で有効にできます。昇格済み Champion は優先されます。必要数の評価済みモデルがない場合は既存の予測方式で継続します。アンサンブルを使った確定予測には、構成モデルと重みを保存します。

### 確率合成と6数字の組合せ評価

    python -m src.evo_loto.cli evaluate holdout --ensemble-members 3 --ensemble-mode probability --ticket-policy pair

**probability** は、予測時点より前の最大64回を使って構成モデルのスコアをそれぞれ校正し、本数字ごとの周辺確率を重み付き平均します。全43数字の周辺確率の合計は6です。

**pair** は、上位14数字から作れるすべての6数字集合（3,003通り）を採点します。個々の数字のスコアと直近64回のペア共起を使い、複数口では既出の買い目との重複も抑えます。集合のスコアは当選確率とは区別します。

ホールドアウトでは、指定方式・既存の順位アンサンブル・単体を同じ期間で比較します。probability と pair を併用する場合は、確率合成のみの結果も並べます。CLI の予測には同じ引数を使えます。Actions では **EVO_ENSEMBLE_MEMBERS** と、必要に応じて **EVO_ENSEMBLE_MODE=probability** および **EVO_TICKET_POLICY=pair** を指定します。

### 移動窓とネストした時系列評価

    python -m src.evo_loto.cli evaluate nested --strategy grid --candidates 12 --folds 4 --inner-rounds 16 --outer-rounds 8
    python -m src.evo_loto.cli evaluate nested --strategy grid --candidates 12 --folds 4 --inner-rounds 16 --outer-rounds 8 --train-window 32

**--train-window** を指定すると、各予測でモデルに渡す履歴を直前の指定回数に制限します。指定しない場合は過去の全履歴を使う拡張窓です。移動窓はホールドアウト評価にも指定できます。校正のために過去の予測を作り直す際にも、各予測時点に同じ窓を適用します。

ネスト評価では、各外側区間の直前の内側区間だけで候補を比較し、選んだモデルを外側区間でウォークフォワード評価します。最新16回は探索と同様に除外します。結果は通常のランキングと独立して保存し、週報にも表示します。

### 3数字共起と格子図形による集合評価

    python -m src.evo_loto.cli evaluate holdout --ensemble-members 3 --ensemble-mode probability --ticket-policy triple

**triple** はペア評価に加え、3数字の共起がペア頻度と単独頻度から期待される値をどの程度上回るかを評価します。**shape** はペア評価に加え、7列格子上の凸包面積と一直線に並ぶ3点の組数を使います。どちらも直近64回を使い、上位14数字の3,003集合を採点します。

ホールドアウトでは、同じモデル・期間で triple、shape、pair を比較します。CLI の予測と Actions の **EVO_TICKET_POLICY** でも選択できます。

### 焼きなまし法と離散差分進化

    python -m src.evo_loto.cli research run --strategy anneal --domain lattice --budget 24
    python -m src.evo_loto.cli research resume --strategy anneal --domain lattice --budget 24
    python -m src.evo_loto.cli research run --strategy differential --domain lattice --allocation halving --budget 24

**anneal** は各候補の近傍を探し、温度に応じて短期評価が下がる移動も受け入れます。**differential** は3候補の設定差から新しい候補を提案し、元の候補と比較します。両方式とも有限グリッド上で動き、同じ候補の再提案を避けます。8候補ごとの状態は SQLite に保存されます。手動 Actions では **search_strategy** で方式を選べます。負の対照でも同じ方式を再実行できます。

### 粒子群最適化と多腕バンディット

    python -m src.evo_loto.cli research run --strategy particle --budget 24
    python -m src.evo_loto.cli research run --strategy bandit --budget 24
    python -m src.evo_loto.cli experiment negative-control --strategy bandit --budget 16

**particle** は各粒子の速度と自己最良点、群全体の最良点から有限グリッド上の次の位置を提案します。**bandit** は数学分野を腕とし、初期評価の平均一致数と評価回数を使って上側信頼限界を計算します。未評価の分野を試しながら有望な分野に候補を配分します。複数分野への配分を比較するには **--domain all** を使います。

両方式は8候補ごとに状態を保存し、同じ設定で再開できます。手動 Actions では **search_strategy** から選択できます。

### モンテカルロ木探索と多目的選抜

    python -m src.evo_loto.cli research run --strategy mcts --budget 24
    python -m src.evo_loto.cli research run --strategy pareto --budget 24
    python -m src.evo_loto.cli models pareto

**mcts** は数学分野、格子配置、パラメータの順に分岐する木を探索します。未訪問の枝から候補を抽出し、評価結果を祖先へ戻して次の候補選択に使います。**pareto** は平均一致数、5個以上の一致率、期間別の安定性、複雑度、推定コストを別々に比較します。互いに優劣が決まらない候補の中から、評価指標の分布が広がるように次世代の親を選びます。

どちらも手動 Actions の **search_strategy** で選択できます。**models pareto** は現データ版の通常順位上位128件までを対象に、パレート前線を表示します。

### 詳細評価の Parquet 出力

    python -m pip install pyarrow==23.0.1
    python -m src.evo_loto.cli --db evo-loto.sqlite3 export parquet --output evaluations.parquet

候補評価と Successive Halving の各追加評価を同じ表に出力します。評価回、平均一致数、適応度、作業時間は型付き列で、仮説と詳細指標は JSON 列で保存します。候補の識別子はデータ版・探索設定・カーソル・段階の組です。**--data-version** で対象を絞れます。ログで件数とファイルサイズを確認できます。上限は10万行、64 MiBです。

GitHub での出力は、既定ブランチで **ENABLE_EVO_ARTIFACTS=true** を設定した場合に **EVO-Loto export evaluations** から手動実行できます。既存の **evo-state** が必要です。成果物の保存期間は7日です。通常の予測・研究CLIに PyArrow は不要です。
