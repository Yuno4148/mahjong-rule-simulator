# 実装担当への指示：対局AIのソースの整理（段階0〜4）

あなたは実装担当です。監査役の判断（/tmp/claude-0/-home-user-mahjong-rule-simulator/da9af2ec-6919-5e4b-badd-1dc46bb0d10d/scratchpad/audit_codesize_report.md）に従い、ソースとテストを**小さくする**整理をします。最初に、その報告の「1. 重複」「2. 要らないもの」「5. テストの肥大化」「7. 直し方」を読んでください。

## 0. 必ず守ること

- **目的は、行数を減らし、重複をなくすこと。** 新しい機能・新しい設定・新しい記録の項目は足さない。指示に書かれていないファイルは作らない。
- **古いものは消して置き換える。** 新しいものを横に足して、古いものを残すことはしない。
- **1段階＝1コミット。** 各段階の前後で、次のコマンドの合計の行数を控える。
  ```
  wc -l src/riichienv/ai/*.py tests/test_ai_*.py tests/ai_helpers.py
  ```
- **行数の上限**：各段階で、ソースとテストを合わせた合計が、段階の前より増えたら、その段階はやり直す。減らない段階は、理由を書いて止まる。先へ進まない。
- **確かめ**：各段階の後に、Python のテストすべてと ruff を走らせる。テストは1つ1〜2分以内の大きさのものだけ。
  - 学習の走行、速さやメモリの測定はしない（利用者の指示。学習を回すものは Colab で行う）。
  - 控えのテスト（tests/test_ai_selfplay.py の、直す前と同じ結果を確かめるテスト。77〜107行あたり）は消さず、毎段階で通す。
- log.jsonl・eval.jsonl の項目の名前は変えない。
- 説明の文は、今の姿だけを書く。この整理で、ソースに取り消し線や日付の印を新しく書かない。
- Colab と Google ドライブには触れない。
- リポジトリ：/home/user/mahjong-rule-simulator。あなたは git worktree の中にいる。worktree は最初のコミット e511154 から始まるので、作業の前に必ず `git checkout --detach 3aa2941` を実行する。
  - 3aa2941 は、前の実装担当が途中で止めたものの控え。自分と打つ学習と表示の直しで、未完成。
  - 本体は `uv sync --extra ai` の後に `uv run --extra ai maturin develop --uv --release` で作る。
- コミット：`git -c user.name=Claude -c user.email=noreply@anthropic.com commit`。メッセージは日本語。push はしない。末尾に次の2行を付ける。
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_0127gtSxUBVyTZWPa8MowvZL
  ```
- **すべての段階が終わるまで、報告を出さない。** 待つ間にターンを終えない。ただし、上の「減らない段階は止まる」に当たったときは、そこで報告する。

## 1. 段階（監査の報告の7章の段階0〜4。行の番号は 3aa2941 のもの）

### 段階0：今の状態を控える（コードは変えない）
- テストすべてと ruff を走らせる。次のものを控える。
  - 件数（合格・失敗・スキップ）
  - 失敗の名前
  - かかった時間
  - 行数
- 失敗があれば、直さずに報告して止まる（3aa2941 は未完成なので、失敗はありうる。その場合、司令役が判断する）。

### 段階1：テストの準備を1か所に（ソースは変えない）
- tests/ai_helpers.py を作り、次のものを置く。
  - 小さい設定
  - `cfg_of`・`prepare`・`read_log`・`small_models`
  - 対局を回す補助1つ
- 7つのテストのファイルにある写しを消し、これを使う。
- 確かめ：テストの数が段階0と同じで、すべて通る。目安 −120行。

### 段階2：使われていないものを消す
- runner.py：`finished_target`、`decisions_target`、`keep_ended`、`ended`。テストは `total=` と `on_game` に直す。
- evaluate.py：`summarize`、`run_evaluations` の `log` 引数。`run_evaluation` を `run_evaluations` に畳む。
- game.py：`Game.rewards`、`final_scores`。テストは `Segment.reward` で確かめる。
- report.py：`build_report`。
- train.py：`LINE_WIDTH` はテストの側へ移す。
- テスト：test_ai_boundary.py 180〜195 の2つ（古い振る舞いのテスト）を消す。
- 目安：ソース −50行、テスト −40行。

### 段階3：対局を回す輪を1本に（runner.py）
- `pump(learn_decisions=None)` の1本にする。`_pump_learn` を畳む。
- 枠の `fresh` を消し、`_park` は `KyokuReq` だけで判断する。
- 確かめ：test_ai_boundary の次の4つと、控えのテストが通ること。
  - 混ざらない
  - 打ちかけが残らない
  - n_envs によらない
  - 再開しても同じ重み
- `fresh` を消してテストが落ちたら、消すのをやめて報告する（監査役の読み違いの可能性）。
- 目安 −40行。

### 段階4：記録の読み書きを1か所に
- src/riichienv/ai/records.py を作る（PyTorch を読み込まない）。入れるもの：
  - `append`、`read_jsonl`、`truncate_jsonl`
  - 「一時ファイルに書いて置き換える」関数1つ
  - memory.py 97〜113 の3つ（記録からメモリの値を読む部分）
  - monitor.py の `summarize_segments`
- monitor.py は消す。
- 次の所の中身を、records.py の関数に置き換える。
  - train.py `_append`・`truncate_jsonl`
  - report.py `read_jsonl`・`memory_total`・`write_report_file`
  - goal.py 106〜107
  - lock.py `_write`
  - checkpoint.py `save_cpu` の置き換えの部分
- **司令役の判断**：前の名前の記録（`mps_allocated_gb`・`mps_driver_gb` など、docs/ai_handover/logs/ の試し回しの記録）を読む分かれ道は、なくしてよい。まだ本番の学習はしておらず、古い保存からの再開にも対応していないのと同じ扱いにする。そのテストも消す。
- 目安 −30行（前の名前の分かれ道をなくす分を含めると、それ以上）。

## 2. この指示に入っていないもの（やらない）

- 監査の段階5〜10（report.py を1組にする、用意の入口を1つにする、局の集計を1つの形にする、train.py の責任を分ける、説明の文、テストを部品ごとに分け直す）は、利用者の判断を待つ点があるので、次の指示で渡す。
- 手順書（docs/ai_runbook.md）は触らない。

## 3. 報告のしかた

日本語で、次の順に書く。誰が何をどうして、結果どうなったのか、どうしたいのか。
1. 最初に、主題と前提を書く。
2. 段階0の控え（件数・失敗・時間・行数）を書く。
3. 段階1〜4ごとに、次のものを書く。
   - 消したもの・まとめたもの（ファイル:行）
   - 前後の行数（ソース・テスト）
   - テストの件数と結果
   - コミットの番号
4. 止まった段階があれば、その理由を書く。
5. 監査役の読みと違った所（例：消すと落ちたもの）を書く。
