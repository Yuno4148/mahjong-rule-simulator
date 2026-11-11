# 実装担当への指示：GPU の決め打ちをなくすことと、作業場所としての Colab の準備（対局AI 第1段階）

あなたは実装担当です。設計メモ（Claude Docs、版156）の「作業場所（2026-11-11 追加）」に従って作業します。

## 設計メモの「作業場所」の要点
- Google Colab も、作業場所の1つとして使う。最初の確かめに使ったクラウドの作業環境より、計算の領域が多いため。
- 作業場所は特別扱いしない。コードとコマンドは、どこでも同じものを使う。作業場所ごとに違うのは、準備（本体を作ること、保存の先）だけにする。
- 計算する場所の確かめ（3つ）とメモリの記録は、GPU を MPS に決め打ちしない。その計算機にある GPU（Mac なら MPS、Colab なら CUDA）で、同じように行う。
- 手順書は1つにし、作業場所ごとの準備の節を足す。

**Colab のためだけの仕組みは作らない。** 既存のコマンド（normalize・train の `--resume` と `--time-limit`・evaluate・outcome・goal・check_device・report）を、そのまま使う。

## 0. 作業のしかた
- リポジトリ：/home/user/mahjong-rule-simulator。あなたは git worktree の中にいる。worktree は最初のコミット e511154 から始まるので、作業の前に必ず `git checkout --detach e02bc7d` を実行する（作業用のブランチ claude/ai-phase1-wip の最新）。
- 本体：`uv sync --extra ai` の後に `uv run --extra ai maturin develop --uv --release`。作られた .so の時刻を確かめる。
- **すべての作業が終わるまで、報告を出さない。** 裏で走らせたものは、終わるまで待つ（until の待ちを run_in_background で走らせて終わりの知らせを受けるか、Monitor）。待っている間にターンを終えない。
- コミット：`git -c user.name=Claude -c user.email=noreply@anthropic.com commit`。メッセージは日本語。push はしない。末尾に次の2行を付ける。
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_0127gtSxUBVyTZWPa8MowvZL
  ```
- コメント・文書・記録の文言は日本語。文書の古い記述は上書きせず、取り消し線（`~~…~~`）と日付の印「（2026-11-11 改訂）」で直す。

## 1. GPU の決め打ちをなくす（既存のコードの直し）

1. **GPU を選ぶところを1か所にする**：その計算機で使える GPU の種類を返す小さな関数を作る。CUDA があれば "cuda"、なければ MPS があれば "mps"、どちらもなければ None。置き場所は memory.py か checkpoint.py の `resolve_device` の近く。
2. **check_device.py**：「mps」と決め打ちしている所（`COMBOS`、(2) の比べ、(3) の組み合わせ、表示、説明の文）を、1の関数が返す GPU に直す。
   - GPU がない計算機では、今と同じく GPU の部分を飛ばす。
   - 結果のファイル（check_device.json）にも、どの GPU を使ったかを書く。
3. **memory.py と、それを使う所（train.py・report.py・check_device.py）**：
   - 記録の名前を、GPU の種類によらない名前にする。例：`gpu`（"mps"・"cuda"）、`gpu_allocated_gb`、`gpu_reserved_gb`。
   - MPS は今の `current_allocated_memory`・`driver_allocated_memory` を記録する。CUDA は `memory_allocated`・`memory_reserved` を記録する。
   - report.py は、前の名前（`mps_allocated_gb`・`mps_driver_gb`）の記録も読めるようにする。前の記録（docs/ai_handover/logs/）が読めなくならないように。
   - メモリの上限（`max_memory_gb`）と比べる量：
     - MPS：メモリを OS と分け合うので、今と同じく RSS に GPU の確保量を足す。
     - CUDA：GPU のメモリは別にあるので、RSS だけと比べる。GPU のメモリは記録だけする。
   - 更新のたびの空き領域の返却（MPS の `empty_cache`）は、CUDA でも同じように `torch.cuda.empty_cache()` を呼ぶ。
4. **テスト**：このクラウドには GPU がない。`torch.cuda.is_available`・`torch.backends.mps.is_available` を差し替える形で、次を確かめるテストを足す。
   - GPU を選ぶ関数
   - check_device の組み合わせ
   - メモリの記録の名前と、上限と比べる量
   - 前の名前の記録を report が読めること
5. 説明の文（各ファイルの冒頭、`__init__.py`）の「MPS」を、GPU の種類によらない言い方に直す。

## 2. 手順書を1つにする

1. `docs/ai_runbook_mac.md` を `git mv` で `docs/ai_runbook.md` に変える。
2. 参照している所（`src/riichienv/ai/__init__.py`、docs/ai_handover/README.md、ほかに grep で見つかる所）を直す。docs/ai_handover/ の文書は、取り消し線と日付の印で直す。
3. 手順書の中で、作業場所によらない部分と、作業場所ごとの準備を分ける。
   - 作業場所によらない部分：コマンドの順番、止め方と再開、記録の見方、止めて報告する目安、段階2の手順。
   - 作業場所ごとの準備：Mac、Google Colab、Linux（クラウドの作業環境）の3つの節。
4. Colab の準備の節には、次を書く。
   - ノートブック（下の 3）の開き方、GPU の選び方、「すべてのセルを実行」、ドライブの許可
   - 切れたときは、もう一度すべてを実行すればよいこと
   - 保存の先が Google ドライブであること
5. Mac に特有の注意は、Mac の準備の節かメモリの節に残す。例：`caffeinate -i`、アクティビティモニタ、メモリを OS と分け合うこと。

## 3. 作業場所としての Colab の準備（ノートブックは薄く）

1. **準備のスクリプト `colab/setup.sh`**：Colab で本体を使えるようにする。
   - Rust（rustup、minimal）と maturin を入れる。
   - `maturin build --release` で wheel を作り、`pip install` する。
   - Colab にある GPU 版の PyTorch は入れ直さない。pyproject の Linux 向けの設定は CPU 版の PyTorch を入れるので、uv sync は使わない。
   - psutil など、ほかに要るものは入れる。
   - 済んでいれば飛ばしてよい。
   - 最後に、`import riichienv.ai.train` ができること、GPU の種類、PyTorch の版を表示する。
2. **ノートブック `colab/ai_colab.ipynb`**：中身は次の5つだけにする。
   - (1) 説明（Markdown、日本語）：利用者が押すもの（GPU を選ぶ、すべてのセルを実行、ドライブの許可）と、切れたときはもう一度すべてを実行すればよいこと。
   - (2) Google ドライブをつなぐ。置き場所は `マイドライブ/mahjong_ai/`（下の「ドライブの形」）。Colab でないとき（google.colab がないとき）は、環境変数で決めたローカルのフォルダを使う。このクラウドで確かめるため。
   - (3) ドライブの code/ にある一番新しい `code_*.tar.gz` を /content/repo（Colab でないときは、そのローカルのフォルダの下）に展開する。同じものが展開済みなら飛ばす。
   - (4) `bash colab/setup.sh` を走らせる。
   - (5) ドライブの `job.sh` を走らせる。出力は画面と、ドライブの `status/run_<日時>.log` の両方に出す。終わりの状態（終了コード）も記録に書く。
3. ノートブックに、学習のやり方の判断（続きから始めるかなど）を書かない。何を走らせるかは、司令役が `job.sh` に、手順書と同じコマンドで書く。続きからの再開は、train の `--resume` を使う。
4. **ドライブの形**（司令役がこの形で置く）：
   - `mahjong_ai/code/code_<コミット>.tar.gz`：`git archive` で作ったコード一式
   - `mahjong_ai/job.sh`：走らせるコマンド
   - `mahjong_ai/runs/`：学習のフォルダ
   - `mahjong_ai/status/`：記録
   - job.sh の中では、環境変数でフォルダの場所を受け取れるようにする。例：`MJ_BASE`（mahjong_ai）、`MJ_REPO`（展開した場所）。ノートブックが渡す。

## 4. 確かめること

1. Python のテストすべて（`uv run --extra ai --no-sync pytest tests -q`）と ruff を通す。件数を報告する。
2. Colab に近い環境で、ノートブックを最初から最後まで実行する。
   - 環境は、例えば Python 3.12 の新しい venv に CPU 版の PyTorch を先に入れておく（Colab の「最初から PyTorch がある」まね）。
   - ドライブの代わりに、ローカルのフォルダを使う。
   - 実行は `jupyter nbconvert --execute` など。
   - job.sh は、確かめ用の短いもの（例：`check_device --seconds 10`、train を更新1回、report）にする。
   - 次の4つを確かめる。
     - setup.sh が動くこと
     - job.sh の出力が status/ の記録に残ること
     - 2回目の実行で、展開と準備が飛ばされること
     - train の `--resume` で続くこと
3. 確かめに使った道具や仮のフォルダは scratchpad に置き、コミットしない。
4. 作業をコミットし、番号を報告する。

## 5. 報告のしかた

日本語で、次の順に書く。誰が何をどうして、結果どうなったのか、どうしたいのか。
1. 最初に主題と前提を書く。
2. 1〜3 ごとに、直したことと場所（ファイル:行）、テストを書く。
3. 確かめた結果を書く（4 の1〜2。かかった時間も）。
4. Colab で確かめられていないこと（GPU の部分など）と、起きそうな問題を書く。
5. 司令役が job.sh を書くときに守るべきこと（環境変数の名前など）を書く。
6. コミットの番号を書く。
