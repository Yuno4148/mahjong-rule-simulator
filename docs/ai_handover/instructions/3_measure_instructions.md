# 実装担当への指示：学習のメモリなどの測定（対局AI 第1段階）

あなたは実装担当です。今回の仕事は**測定だけ**です。決められた測定を最後まで行い、結果を表にまとめて報告します。

- 原因の判断や、直し方の提案はしません。それは、あなたの結果を受け取った監査役が行います。
- リポジトリのコードは直しません。測るための小さな道具は、scratchpad に作ってかまいません。
- 測定の途中でコードの不具合のために動かないときは、直さずに、そのことと出た誤りを記録して、次の測定に進みます。

## 0. 作業のしかた（必ず守ること）

- **すべての測定が終わるまで、報告を出さない。**
  - 測定を `run_in_background` で走らせたら、Bash の until の待ち（`until ! kill -0 PID; do sleep 5; done` を `run_in_background` で走らせ、終わりの知らせを受ける）か、Monitor で、終わるまで待つ。
  - 待っている間に、ターンを終えたり、途中の報告を出したりしない。前の実装担当は、ここで止まって作業が進まなかった。
- 同時に走らせる測定は、2つまでにする（CPU 4コア）。2つを同時に走らせるときは、どちらも `--torch-threads 2` を付ける。1つだけのときも `--torch-threads 2` にそろえる（条件をそろえるため）。測定ごとに、始めと終わりの時刻と、同時に走っていた測定を記録する。
- リポジトリ：/home/user/mahjong-rule-simulator。あなたは git worktree の中にいる。worktree は最初のコミット e511154 から始まるので、作業の前に必ず `git checkout --detach 99472d1` を実行する（実装担当が作った最新）。
- 本体の作り方：`uv sync --extra ai` の後に `uv run --extra ai maturin develop --uv --release`。作られた .so の時刻を記録する。
  - 測定のコマンドは `uv run --extra ai --no-sync python -m …` で走らせる（勝手に作り直されないように）。
  - 測定 M9 だけは、作り直しの挙動そのものを見る。
- 置き場所：結果はすべて scratchpad の中の measure/ に置く。
  - scratchpad は /tmp/claude-0/-home-user-mahjong-rule-simulator/da9af2ec-6919-5e4b-badd-1dc46bb0d10d/scratchpad。
  - 測定ごとに measure/M1/ のようなフォルダを作る。
  - 道具は measure/tools/ に置く。
- 正規化の値：学習を新しく始める測定は、`--normalization` に scratchpad/run_s1/normalization.json を渡す。
- 外からの見張り：学習などを走らせるときは、毎回、外からメモリを測る道具も一緒に走らせる。
  - 5秒ごとに、時刻・RSS・スレッド数を CSV に書く。psutil を使い、子のプロセスも含める。
  - これで、評価や対局の途中の一番高いところも取る。
  - 道具は measure/tools/sampler.py として作る。
- scratchpad の中にある、前の担当の道具は使わない。memtrain.py は更新ごとに malloc_trim を呼び、memprobe.py は中が未確認のため。必要なら、自分で新しく作る。
- 報告と、表の中の言葉は日本語で書く。

## 1. 測定の一覧

どの測定も、学習の設定は既定（AiConfig の既定値）で、`--torch-threads 2` だけ変える。更新ごとの RSS は、log.jsonl の `rss_gb`（更新の後、評価の前に測る）を使う。

| 名前 | 中身 | 更新の回数 |
| --- | --- | --- |
| M1 | 段階1、評価あり（既定の10回ごと）、普通の学習のコマンドのまま | 120 |
| M2 | 段階1、評価なし（`--eval-every 0`） | 60 |
| M3 | 段階1、評価あり、内訳を測る道具つき（下の説明） | 60 |
| M4 | 段階1、評価あり、環境変数 `MALLOC_ARENA_MAX=2` | 60 |
| M5 | 段階1、評価あり、更新ごとに `malloc_trim(0)` を呼ぶ道具つき | 60 |
| M6 | 段階1、評価あり、tracemalloc つき | 30 |
| M7 | 段階2（長さを混ぜた学習）、評価あり | 60 |
| M8 | 目標の判定、200局と400局 | — |
| M9 | `uv run` の作り直しが最適化ありかどうか | — |
| M10 | check_device を CPU で | — |
| M11 | Python のテストすべて | — |
| M12 | 画面のテスト | — |

### M1〜M2：普通の学習
- `uv run --extra ai --no-sync python -m riichienv.ai.train --out measure/M1/run --normalization …/run_s1/normalization.json --max-updates 120 --torch-threads 2`
- M2 は `--max-updates 60 --eval-every 0`。

### M3：内訳を測る道具つき
学習を Python から呼び、更新ごと（`Trainer.update_once` の後）に次を記録する。
- 更新ごと：
  - RSS
  - glibc の `mallinfo2()`（ctypes で呼ぶ）の arena・ordblks・hblks・hblkhd・uordblks・fordblks・keepcost
  - スレッド数
- 10回ごと（`gc.collect()` の後）：
  - `gc.get_objects()` の型ごとの数の上位30
  - Turn・Game・Segment の数
  - 生きている torch.Tensor の数と合計のバイト数
  - 最適化の状態のテンソルの合計のバイト数

道具が記録を取ることで変わるのは、`gc.collect()` だけにする（malloc_trim は呼ばない）。

### M4：malloc の設定を変える
- M1 と同じコマンドに、環境変数 `MALLOC_ARENA_MAX=2` を付け、`--max-updates 60`。

### M5：更新ごとに malloc_trim
- 更新ごとに `malloc_trim(0)` を呼び、呼ぶ前と後の RSS を記録する。
- ほかは M1 と同じで、更新60回。

### M6：tracemalloc
- 学習の前に `tracemalloc.start(10)` を呼ぶ。
- 更新5・15・30 で snapshot を取り、次を保存する。
  - 更新5と30の差：'lineno' の上位30と、'traceback' の上位5
  - 更新15と30の差：'lineno' の上位30
- 更新ごとに `tracemalloc.get_traced_memory()` と RSS を記録する。
- tracemalloc で遅くなるのは、かまわない（遅さも記録する）。

### M7：段階2
1. scratchpad/run_s1 を、まるごと measure/M7/run に写す（更新39回の保存がある。元のフォルダは書き換えない）。
2. `uv run --extra ai --no-sync python -m riichienv.ai.outcome --run measure/M7/run --games 1000` を走らせる。かかった秒数と、RSS の一番高いところを記録する。
3. `… -m riichienv.ai.train --out measure/M7/run --resume --mix-single 0.5 --mix-east 0.25 --mix-half 0.25 --max-updates 60 --torch-threads 2` を走らせる。

### M8：目標の判定
- 写した measure/M7/run の保存を使う。M7 の学習の前に写しておくか、M7 の後の保存を使う。どちらを使ったかを記録する。
- `… -m riichienv.ai.goal --run <フォルダ> --games 200`、次に `--games 400` を走らせる。
- それぞれ、かかった秒数、外からの見張りの RSS の一番高いところ、終わりの RSS を記録する。

### M9：`uv run` の作り直し
1. 最適化ありで作った直後に、normalize の秒数を測る（`… -m riichienv.ai.normalize --out measure/M9/a`）。
2. `uv run` が作り直す状況を作る。
   - 例えば、pyproject.toml に一時的に空行かコメントを足してから `uv run --extra ai python -c "import riichienv"` を走らせ、作り直されたかを見る。
   - 作り直されたら、normalize の秒数をもう一度測る。
3. 同じように、`uv sync --extra ai` だけで作り直したときの秒数も測る。
4. 最後に、pyproject.toml を元に戻し、最適化ありで作り直す。`git status` が空であることを確かめる。
5. どの操作で作り直しが起きたか、それぞれの秒数を記録する（最適化なしなら約10倍遅いはず）。

### M10：check_device
- `… -m riichienv.ai.check_device --run measure/M7/run --seconds 60` を走らせる。
- MPS の部分が飛ばされることと、出力の全文を保存する。

### M11：Python のテスト
- `uv run --extra ai --no-sync pytest tests -q` を走らせ、件数（合格・失敗・スキップ）を記録する。

### M12：画面のテスト
- riichienv-ui で `npm ci` の後に `npx vitest run` を走らせ、件数を記録する。

### 順番の目安
同時に2つまで。例えば、次の2列で進める。
- 列A：M1 → M6 → M7 → M8
- 列B：M2 → M3 → M4 → M5
- M9〜M12 は、M1〜M8 が走っていない時間に行う。M9 は本体を作り直すので、ほかの測定が走っている間は行わない。

## 2. まとめるもの

measure/results.md に、次の表を書く。

1. 測定ごとの要約：
   - 始めと終わりの時刻、同時に走っていた測定、更新の回数
   - 更新1・10・20・…・最後の RSS
   - 外からの見張りの RSS の一番高いところ
   - 前半と後半それぞれの RSS の増え方（後半の始めと終わりの差）
     - M1：更新1〜60 と 61〜120
     - 60回の測定：1〜30 と 31〜60
   - 更新1回あたりの秒数、評価1回の秒数
2. M3：
   - 更新ごとの RSS と mallinfo2 の値の表（10回ごとに抜き出したもので可）
   - 10回ごとの、型ごとの数の上位の変化
   - Turn・Game・Segment・Tensor の数の変化
3. M5：更新ごとの、trim の前と後の RSS（10回ごとに抜き出したもので可）。
4. M6：保存した差の上位（'lineno' の上位10を表に。全文はファイルに）。
5. M7・M8：上の1と同じ形と、M8 の 200局と400局の比較。
6. M9〜M12：それぞれの結果。

更新ごとの全部の値は、測定ごとのフォルダに CSV で置く。表には、測った値だけを書く。

## 3. 報告のしかた

日本語で、次の順に書く。誰が何をどうして、結果どうなったのか、どうしたいのか。
1. 最初に、主題と前提を書く。
2. 測定ごとに、行ったことと結果の要点を書く。数字は results.md と同じもの。
3. 指示どおりにできなかった測定と、その理由を書く（出た誤りの全文の場所も）。
4. results.md と各フォルダの場所を書く。

原因の判断はしないこと。見えた事実（例：「後半の増え方は 0.05GB だった」）だけを書く。

## 追記（2026-11-11、司令役）：コードの版と読み替え

- 測定に使うコードは **dbd4d3d**（作業用のブランチ claude/ai-phase1-wip の最新）に変える。0 の「`git checkout --detach 99472d1`」は「`git checkout --detach dbd4d3d`」に読み替える。
- dbd4d3d では、メモリの記録の名前が変わった（`gpu`・`gpu_allocated_gb`・`gpu_reserved_gb`）。このクラウドには GPU がないので、RSS（`rss_gb`）を使う点は同じ。
- 再開（`--resume`）のとき、作業場所の設定（device・rollout_device・torch_threads・n_envs）は保存から引き継がれない。M7 の再開でも `--torch-threads 2` を毎回付ける。
- 学習のフォルダに使用中の印（lock.json）が置かれる。測定ごとに別のフォルダを使うので、ふつうは気にしなくてよい。M7・M8 で同じフォルダを使うときは、学習が終わってから次を走らせる。
- 手順書は docs/ai_runbook.md に変わった。
- M10（check_device）は、このクラウドでは GPU の部分が飛ばされる。それでよい。GPU の確かめは、Colab で別に行う。
- 前に途中で止めた測定の出力は、scratchpad/measure_stopped_20261110/ に移した。使わない。新しく scratchpad/measure/ に作る。
