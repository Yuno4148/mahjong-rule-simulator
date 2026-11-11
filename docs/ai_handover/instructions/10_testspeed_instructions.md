# 実装担当への指示：テストを速くする（対局AI）

あなたは実装担当です。テストが毎回遅いのを直します。監査役の判断を、最初に全文読んでください。どのテストをどう直すかは、テストの名前の表と直し方で、そこに書いてあります。

/tmp/claude-0/-home-user-mahjong-rule-simulator/da9af2ec-6919-5e4b-badd-1dc46bb0d10d/scratchpad/audit_testspeed_report.md

## 作業場所（これから使い続ける）

- 作業場所：/home/user/mahjong-rule-simulator/.claude/worktrees/agent-ace7adc99abf9757d
  - 今の HEAD は cfb3333（作業用のブランチ claude/ai-phase1-wip の最新）。
  - この場所で作業し、コミットする。新しい作業ツリーは作らない。
- **本体（Rust）は作り直さない。** `uv sync` も `maturin develop` も打たない。.venv と本体はすでにある。
  - Rust 側（riichienv-core・riichienv-python・Cargo.*・uv.lock・pyproject.toml の依存）は変えない。
  - pyproject.toml の `[tool.pytest]` の設定を足すのはよい。依存を変えるのではないので、作り直しは要らない。
  - コマンドは `uv run --extra ai --no-sync ...` で打つ。
- push はしない。Colab と Google ドライブには触れない。

## テストの走らせ方（この作業の中でも守る）

- 直すたびに走らせるのは、直したテストだけにする（`pytest tests/test_ai_xxx.py -k 名前`）。
- 対局AIのテストすべてを走らせるのは、最後に1回だけ。遅い印のものも含めて、`--durations=20` を付ける。
- テストを測るためだけに、走らせることはしない。

## やること（1つ＝1コミット）

### 1. 遅いテストの印の設定
- pyproject.toml の `[tool.pytest]` に、次の2つを足す。
  - `markers = ["slow: 学習をまるごと回すなど、時間がかかるテスト"]`
  - `addopts = ["-m", "not slow"]`
- 後から `-m` を指定して、遅い印のものも走らせられることを、1回だけ確かめる（`-m "slow or not slow"`）。

### 2. 消えた確かめを戻す
- 監査の判断の3章のとおり、`test_segment_reward_is_the_prediction_difference_seen_from_that_seat` の `segments = runner.pump()` を、区切って回すループ（約6行）に置き換える。
- `pumps > 2` が成り立たなければ、`learn_decisions` を小さくする。

### 3. 学習を回すテストを減らす
- 監査の判断の2章の表のとおりにする。
- 「回さずにできる」とした約21本は、学習を回さない形に直す。方法は次の4つで、監査の判断にあるとおり。
  - `max_updates=0` で回す
  - `update_once` を偽物に差し替える
  - 部品を直接呼ぶ
  - 1回の学習の記録を使い回す
- 本当に学習を回すものは、次の4本にまとめ、`@pytest.mark.slow` を付ける。
  - (A) 段階1の通し
  - (B) 止めて再開しても同じ重み
  - (C) 段階2（東風戦）の通し
  - (D) メモリが溜まらないこと
- train() は呼ばないが対局を多く打つもの（監査の判断の2章の後半のリスト）も、`@pytest.mark.slow` を付ける。
- テストの行数は増やさない。確かめていた中身は落とさない。落とすものがあれば、名前と理由を報告に書く。
- この段は大きいので、テストのファイルごとに1コミットにしてよい。

### 4. 手順書（docs/ai_runbook.md）の足りない所を足す
- 3章の頭に「RUN の中のファイル」の表を足す（約10行。train.py から消した一覧と同じ中身）。
- 3.1 に `--max-updates` を1行足す。
- train.py の冒頭の行を「docs/ai_runbook.md の3章」に直す。
- **手順書の取り消し線は消さない**（手順書は設計の文書で、取り消し線と日付の印で履歴を残す。利用者の決まり。監査の判断の「取り消し線を消す」には従わない）。足す所には「（2026-11-11 追加）」の印を付ける。
- 手順書に、テストの走らせ方を3行で足す。直すたびは直した所だけ、コミットの前は対局AIの速いテスト、節目は全体（遅い印も含めて）。

## コミット

- `git -c user.name=Claude -c user.email=noreply@anthropic.com commit`。メッセージは日本語。
- 末尾に次の2行を付ける。
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_0127gtSxUBVyTZWPa8MowvZL
  ```

## 報告（すべて終わってから1回だけ。待つ間にターンを終えない）

日本語で、最初に一行で主題を書く。そのあと、次のものを書く。
1. コミットの番号と、それぞれの中身（1行）。
2. テストの行数の前後（tests/test_ai_* と conftest.py）。ソースの行数が変わっていないこと。
3. 最後の1回の結果。
   - 遅い印を除いた速い組：件数と秒数
   - 遅い印のもの：件数と秒数
   - `--durations=20` の上位10件
4. 落とした確かめがあれば、その名前と理由。
