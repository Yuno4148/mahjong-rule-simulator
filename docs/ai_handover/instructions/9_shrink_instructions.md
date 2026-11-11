# 実装担当への指示：対局AIのソースとテストを小さくする（4段）

あなたは実装担当です。仕事は、重複と要らないものを**消して、まとめて、小さくする**ことだけです。

最初に、監査役の判断を全文読んでください。消すもの・まとめるものは、ファイルと行の番号で、そこに書いてあります。

/tmp/claude-0/-home-user-mahjong-rule-simulator/da9af2ec-6919-5e4b-badd-1dc46bb0d10d/scratchpad/audit_codesize_redo_report.md

## 守ること

- **土台**：作業の前に `git checkout --detach 7d949f6` を実行する。worktree は最初のコミット e511154 から始まるため。
  - 本体は `uv sync --extra ai` の後に `uv run --extra ai maturin develop --uv --release` で作る（最後のテストのときだけ要る）。
- **足さない**：新しい機能・設定・記録の項目は足さない。
  - 新しいファイルは、テストの共通の準備を置く tests/conftest.py の1つだけ（3段目）。
  - 新しい関数は、2段目の入口2つ（保存を読んで打ち手を用意する関数、世代を選んで読む関数）だけ。
- **古いものは消して置き換える。** 横に足して古いものを残さない。
- **1段＝1コミット。** 各段の前後で、次の合計の行数を控える。減っていない段があれば、理由を書いて止まる。
  ```
  wc -l src/riichienv/ai/*.py tests/test_ai_*.py tests/conftest.py
  ```
- **テストは途中で走らせない。** 4段目の最後に1回だけ走らせる。
- **変えないもの**：
  - log.jsonl・eval.jsonl の項目の名前
  - 監査の判断で「今回は手を付けない」とされたもの（`game_mode`、`GenerationPool` の使い回し、前の名前の記録の読み方、runner の `fresh`、記録の読み書きの寄せ集め、局の集計の型、train.py の分け直し、控えの JSON）
- **ソースのコメントは、今の姿だけを書く。** 取り消し線や日付の印は書かない（利用者の決定）。
- Colab と Google ドライブには触れない。push はしない。
- コミット：`git -c user.name=Claude -c user.email=noreply@anthropic.com commit`。メッセージは日本語。末尾に次の2行を付ける。
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_0127gtSxUBVyTZWPa8MowvZL
  ```
- 4段すべてが終わるまで、報告を出さない。待つ間にターンを終えない（止まる条件に当たったときを除く）。

## 4段（中身は、監査の報告の3章・4章・6章のとおり）

### 1段目：要らないものを消す（ソースと、そのテスト）
- 監査の報告の3章「消すもの」のうち、説明の文を除く全部を消す。
  - report.py：詳しい表、それにしか使われない関数、警報 !S、`build_report`、`--last` など
  - runner.py：使われていない引数と仕組み
  - evaluate.py：使われていない関数と引数
  - game.py：テストしか読まない欄と、GameResult の写しの4欄
  - train.py：`LINE_WIDTH`
  - check_device.py：使わない `AiModels`
- 監査の報告の4章「消すもの」のテストを消し、消した引数に頼るテストを直す。
- 手順書（docs/ai_runbook.md）に `--last` と !S の自動の判定の記述があれば、消す。手順書は設計の文書なので、取り消し線と「（2026-11-11 改訂）」で直す。
- 目安：ソース約180行減、テスト約170行減。

### 2段目：ソースの重複をまとめる
- report.py：`_notes` と `trend_alerts` を1つの関数にする。
- runner.py：`pump` と `_pump_learn` を1本にする。`fresh` は触らない。
- checkpoint.py：保存を読んで打ち手を用意する関数を1つ作り、同じ手順の5か所を置き換える。
- generations.py：世代を選んで読む関数を1つ作り、train.py と outcome.py を置き換える。
- 小さな重複3つを1か所ずつにする。
  - 押し度の端の目安：ppo.py だけに置く
  - 山の始まりの式：config.py `seed_ranges` だけに置く
  - 端末の名前：lock.py `hostname()` だけにする
- 目安：ソース約100行減。

### 3段目：テストの重複をまとめる
- 準備の写しを、tests/conftest.py の1か所にまとめる。対象は、小さい設定・`cfg_of`・`prepare`・`read_log`・`small_models`・`NORM`。各ファイルの写しは消す。設定の値がファイルごとに違う所は、引数で渡す。
- 「局の結果の合計＝実際の最終的なポイント−最初の予測」を確かめるテスト3つを、test_ai_selfplay.py の1つにする。
- 同じファイルの中で、同じ設定の学習を回して値を1つずつ見ているテストは、1つのテストにまとめる。ファイルをまたぐ移動はしない。
- 目安：テスト約320〜370行減。

### 4段目：説明の文を今の姿だけにして、最後に確かめる
- ソースの取り消し線と日付の印を消す。
- 席の混ぜ方の決まりは seating.py だけに残し、ほかは1行で指す。
- RUN のファイルの一覧と止まり方は、train.py の冒頭と __init__.py から消す（手順書にある）。
- 目安：ソース約100行減。
- 最後に1回、`uv run --extra ai pytest tests/test_ai_* -q` と ruff を走らせる。
  - 落ちたテストは、原因になった段の直しだけを行う。
  - 2段目の「輪を1本に」が原因なら、その部分だけを元に戻す。

## 報告（次の3つだけ）

1. 段ごとの行数の前後（ソース・テスト）と、コミットの番号。
2. 消したテストの名前。
3. 最後のテストと ruff の結果（件数）。元に戻したものがあれば、その中身。

報告は日本語で、最初に一行で主題を書く。
