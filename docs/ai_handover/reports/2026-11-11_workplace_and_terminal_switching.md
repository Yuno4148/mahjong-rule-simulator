## 報告：GPU 決め打ちの解消、手順書の統合、Colab の準備、端末の切り替え

### 1. 主題と前提
作業は worktree で行いました。最初に `git checkout --detach e02bc7d` を実行しました。本体は `uv sync --extra ai` と `maturin develop --uv --release` で作りました。.so の時刻（00:12:05）は作った時刻と一致しました。設計メモ版156の「作業場所」と版157の「端末の切り替え」に従い、前の指示（1〜4）と追加分（K1〜K6）を同じコミットの流れで行いました。結果は、すべて終わりました。

### 2. 直したことと場所

**1. GPU の決め打ちをなくす**
- `memory.py` の `gpu_kind()` が、cuda があれば "cuda"、なければ mps、どちらもなければ None を返します。`checkpoint.py` の `resolve_device("auto")` も、これを使います。
- `memory.py` の記録の名前は `gpu`・`gpu_allocated_gb`・`gpu_reserved_gb` にしました。
  - MPS は `current_allocated_memory` と `driver_allocated_memory` を記録します。
  - CUDA は `memory_allocated` と `memory_reserved` を記録します。
  - 上限と比べる量は、MPS が RSS+GPU の確保量、CUDA が RSS だけです（`total_gb`）。
  - `empty_cache` は MPS と CUDA の両方で呼びます（`empty_gpu_cache`、`train.py`）。
- `report.py` の `memory_total` は、前の名前（`mps_driver_gb`）の記録も同じ意味で読みます。
- `check_device.py` は、`combos(gpu)` で組み合わせを決めます。GPU がなければ GPU の部分を飛ばします。`check_device.json` に `gpu` と `gpu_available` を書きます。
- `train.py`・`report.py`・`config.py`・`__init__.py` の説明の文も、GPU の種類によらない言い方に直しました。
- テストは `tests/test_ai_stability.py` に追加しました。確かめたのは次の4つです。
  - GPU を選ぶ関数
  - check_device の組み合わせ
  - 記録の名前と、上限と比べる量
  - 前の名前の記録を report が読めること

**2. 手順書**
- `docs/ai_runbook_mac.md` を `git mv` で `docs/ai_runbook.md` に変えました。
- 作業場所によらない部分と、準備の節（1.2 Mac、1.3 Colab、1.4 Linux）を分けました。
- 参照は直しました。`__init__.py`・`report.py` は書き換えました。`docs/design.md` と `docs/ai_handover/` の4つの文書は、取り消し線と「（2026-11-11 改訂）」の印で直しました。
- 章の番号は、前と同じです（7 段階2、8 速さ）。9章に「端末の切り替え」を足しました。

**3. Colab**
- `colab/setup.sh` は、次のことをします。
  - Rust（rustup、minimal）と maturin を入れます。
  - `maturin build --release` で wheel を作り、`pip install` します。
  - 入っている PyTorch は入れ直さず、uv sync は使いません。
  - 印のファイル `.mj_setup_done` があれば飛ばします。
  - 最後に、import・GPU の種類・PyTorch の版を表示します。
- `colab/ai_colab.ipynb` は5つだけです（説明、ドライブ、展開、setup.sh、job.sh）。
  - 学習のやり方の判断は、何も書いていません。
  - 出力は画面と `status/run_<日時>.log` の両方に出ます。終了コードも記録に書きます。
  - Colab でないときは、環境変数 `MJ_LOCAL_DIR` のフォルダをドライブの代わりに使います。
- ドライブの形と `job.sh` の書き方は、手順書の 1.3 に書きました。

**K1. 作業場所の設定の分離**
- 項目は、`config.py` の `WORKPLACE_FIELDS` の1か所で決めます。中身は device・rollout_device・torch_threads・n_envs・lock_timeout_min です。
- `without_workplace()` で、保存の値を捨てて既定値に戻します。`train --resume`・evaluate・goal・outcome・check_device が、これを使います。
- 始めるたびに `log.jsonl` へ1行 `event: start` を書きます。中身は、端末の名前、pid、作業場所の設定、実際の device、gpu、commit です（`train.py` の `_record_start`）。
- report は `start` を注意の欄に出しません。

**K2. どの端末でも読める保存**
- `checkpoint.py` の `to_cpu` と `save_cpu` を、次の保存に使います。checkpoint.pt、番号つきの写し、past.pt（`train.py`）、outcome.pt（`outcome.py`）です。
- 読むときは CPU に読み、`load_state_dict` で今の端末の場所に写します。

**K3. 使用中の印**
- `lock.py` が `RUN/lock.json` を扱います。中身は host・pid・started・updated です。
- `train` と `outcome` が始めるときに印を確かめます。
  - 別の端末の印で、最後の更新が `lock_timeout_min`（既定 15 分）以内なら、始めずに止まります。終了コードは 4 です。
  - 古い印は置き換えて始めます。同じ端末で、プロセスがもう生きていない印も、置き換えます。
  - `--take-over` で、印があっても外して始めます。
- 更新のたびに時刻を新しくします。終わったときは、エラーの場合も印を外します。
- evaluate・goal・report・check_device は、印を見ません。

**K4. コードの版の照らし合わせ**
- 方式は `.gitattributes` の export-subst にしました。`src/riichienv/ai/_commit.txt`（`$Format:%H$`）に、`git archive` で番号が入ります。
- `code_commit()` は、git を使えないとき `archived_commit()` で `_commit.txt` を読みます。この方式を選んだのは、どの作業場所でも同じ仕組みで動くからです。
- 再開のとき、保存の番号と今の番号が違えば、警告を端末と `log.jsonl`（`event: commit_mismatch`）に出します。止めません。
- report の注意の欄に `!V` を足しました。

**K5. 手順書**
- 手順書の9章に「端末の切り替え」を足しました。
  - ドライブへの置き方（Mac と Colab）
  - 切り替えの3手順
  - 印で止まったときの見方と `--take-over` を使ってよい場合
  - 2か所で同時に回さないこと
  - `checkpoint (1).pt` のような重複ファイルの見方

**テスト（新規 `tests/test_ai_workplace.py`、17件）**
- 作業場所の設定を保存から引き継がないこと
- 再開で device などを変えても続けられること
- 保存のテンソルがすべて CPU にあること（`to_cpu` が呼ばれることも確かめた）
- 印の動き、すなわち止まる・古ければ始められる・`--take-over`・終わると外れる・outcome は印を見る・evaluate と report は見ない
- コードの版の警告、`export-subst`（実際に `git archive` で確かめた）、git がないときの読み込み

### 3. 確かめた結果
- **テスト**：Python のテスト全体は 656 件が通り、2 件が skip でした（約 64 秒）。ruff の check と format も通りました。
- **ノートブックの実行**
  - 環境は、Python 3.12 の新しい venv に CPU 版 PyTorch 2.15 を先に入れたものです。
  - ドライブはローカルのフォルダで代用し、`jupyter nbconvert --execute` で実行しました。
  - 1回目と2回目を「別の端末」に見立て、3回目はコードの版が違う場合にしました。job.sh は確かめ用の短いものです。
  - 1回目（143 秒。setup.sh の本体作りは約 33 秒）：
    - setup.sh が動き、`import riichienv.ai.train` ができました。
    - job.sh の出力が status の記録に残りました。内容は normalize、check_device（`--seconds 10`）、train 1回、report です。
    - git のない展開先でも、保存のコミット番号は `_commit.txt` の番号になりました（"unknown" にならなかった）。
  - 2回目（15 秒）：
    - 展開と setup.sh が飛ばされました。
    - 別の端末の新しい印では、終了コード 4 で始めずに止まりました（印はそのまま）。
    - 30 分前の印では、置き換えて始めました。
    - n_envs 4・torch_threads 1・rollout cpu に変えて `--resume` し、更新 1→2 と続きました。終わると印が外れました。
    - `--take-over` でも、更新 2→3 と続きました。
  - 3回目（45 秒）：別の番号のコード一式に変えました。展開と setup.sh がやり直されました。
    - `--resume` で更新 3→4 と続きました。
    - 版の警告が端末と記録に出ました。

### 4. 確かめられていないことと、起きそうな問題
- **GPU の本物の動き**は、確かめていません。cuda・mps の API は、テストで `torch.cuda.is_available` などを差し替えて確かめただけです。
  - 初めての Colab の実機では、`torch.cuda.memory_reserved` の値の見え方と、GPU での推論と更新の速さを確かめてください。
  - check_device の (2) は、`device='cuda'` で評価するときの、CPU との結果の差を見ます。
- **Colab の実機の準備**は、確かめていません。
  - 実機での rustup の新規導入の分岐は、確かめていません。このクラウドには cargo がありました。
  - 実機での Rust の本体作りの時間も、見ていません。
  - Colab の Python は 3.12 ほどのはずですが、wheel の作成にはその版が要ります。
  - ドライブへの書き込みの反映の遅れを、確かめていません。大きな `checkpoint.pt` が、同期の前に別の端末で読まれると壊れる可能性があります。手順書では、同期を待つこととしました。
  - 保存は一時ファイルに書いて置き換えるので、書きかけは残りません。ただし、ドライブ上で `(1)` の重複が出る可能性があります（手順書の 9.4）。
- `lock.json` の時刻は端末の時計に頼ります（UTC。数分のずれは、既定の 15 分の範囲に入ります）。ドライブの同期が遅れると、別の端末の印が古い版のまま見えることがあります。
- 印は、更新のたびに新しくします。更新より長い評価（`eval_every` のとき）の間は更新されません。重い設定では、`lock_timeout_min` を延ばしてください。
- Colab の「セッションが切れた」直後は印が残ります。15 分待つか、`--take-over` を使います（手順書に書いてあります）。
- `Co-Authored-By` の行は、指示書の「Claude Opus 5.5」ではなく、システムの指示どおり「Claude Sonnet 5.5」で付けました。

### 5. 司令役が job.sh を書くときに守るべきこと
- 環境変数は `MJ_BASE`（`mahjong_ai` のフォルダ）と `MJ_REPO`（展開したコード一式）です。ノートブックが渡します。作業のフォルダは `MJ_REPO` です。
- `python` は、ノートブックの Python（PATH の先頭）なので、`python -m riichienv.ai.…` と書いてください。
- 学習のフォルダは `"$MJ_BASE/runs/<名前>"` にします。`--resume` の有無は job.sh が決めます。
- 作業場所の設定（`--device`・`--rollout-device`・`--torch-threads`・`--n-envs`）は、再開でも保存から引き継がれません。毎回 job.sh に書くか、既定値に任せてください。既定は、device が auto（その端末の GPU）、rollout_device が same です。
- `--time-limit` は、Colab の切れる時間より短くしてください。止めるときは保存されます。
- 終了コードは、2 が損失の発散、3 がメモリの上限、4 が使用中の印です。job.sh を `set -e` で書くと、ノートブックの最後のセルが例外で止まります。
- コード一式は `git archive --format=tar.gz` で作り、ファイル名は `code/code_<コミット>.tar.gz` にします。`_commit.txt` に番号が入るのは、この方法のときだけです（`.gitattributes` が要ります）。
- ノートブックは、ドライブにも `mahjong_ai/ai_colab.ipynb` として置いてください（リポジトリの `colab/ai_colab.ipynb` の写し）。

### 6. コミット
- `181ec14`：本体のコミット（1〜3、K1〜K6 の内容すべて）
- `dbd4d3d`：ノートブックの ruff の指摘（raise from）の修正
- push はしていません。確かめに使った venv・仮のドライブ・ノートブックの出力・生成スクリプトは scratchpad（`/tmp/claude-0/-home-user-mahjong-rule-simulator/da9af2ec-6919-5e4b-badd-1dc46bb0d10d/scratchpad/`）にあり、コミットしていません。

主なファイル（worktree `/home/user/mahjong-rule-simulator/.claude/worktrees/agent-a3135caac71007d39` の下）：`docs/ai_runbook.md`、`colab/setup.sh`、`colab/ai_colab.ipynb`、`src/riichienv/ai/{memory,lock,checkpoint,config,train,check_device,report,outcome}.py`、`.gitattributes`、`src/riichienv/ai/_commit.txt`、`tests/test_ai_workplace.py`
