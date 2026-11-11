# 実装担当への指示：Colab で、コードと job.sh を git から取る形にする

## 目的（利用者の指摘）
- 今は、コード一式（tar.gz）と job.sh を、司令役が Google ドライブに置いている。置くたびに利用者の許可が要り、古いファイルの扱いも要る。これをなくす。
- これからは、ノートブックが実行のたびに、作業用のブランチ claude/ai-phase1-wip の最新を git で取る。司令役は push するだけにする。
- 結果（runs/・status/）は、今までどおりドライブに書く。

## 作業場所と決まり
- 作業場所：/home/user/mahjong-rule-simulator/.claude/worktrees/agent-ace7adc99abf9757d（作業用のブランチの最新 ecab7d9）。新しい作業ツリーは作らない。
- 本体（Rust）は作り直さない。`uv sync`・`maturin develop` は打たない。
- 学習やテストの全体は走らせない。確かめは、下の「確かめ」だけ。
- 新しい機能を足さない。置き換えるものは置き換え、古いもの（tar.gz を展開するセル、ドライブの job.sh を読むこと）は消す。
- コミット：`git -c user.name=Claude -c user.email=noreply@anthropic.com commit`。メッセージは日本語。push はしない（司令役がする）。末尾に次の2行を付ける。
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_0127gtSxUBVyTZWPa8MowvZL
  ```

## やること（1つのコミット）

1. **colab/ai_colab.ipynb の「(3) コードを置く」セル**を、git で取るセルに置き換える。
   - リポジトリは非公開。鍵は、Colab のシークレット `GITHUB_TOKEN` から読む（`google.colab.userdata.get("GITHUB_TOKEN")`）。読めないときは、分かる言葉で止める（シークレットの名前と、ノートブックからのアクセスを ON にすること）。
   - 取り方：/content/repo が無ければ、`https://x-access-token:<鍵>@github.com/Yuno4148/mahjong-rule-simulator.git` を、ブランチ claude/ai-phase1-wip だけ浅く（`--depth 1 --branch claude/ai-phase1-wip`）clone する。あれば `git fetch --depth 1 origin claude/ai-phase1-wip` と `git reset --hard FETCH_HEAD` で最新にする。
   - 鍵が、画面・記録・`.git/config` に残らないようにする。例えば、clone の後に `git remote set-url origin` で鍵を外し、fetch のたびに鍵つきの URL を引数で渡す。
   - 取ったコミットの番号を表示する。
   - `src/riichienv/ai/_commit.txt` は git の作業ツリーなので要らない（code_commit() は git から番号を取れる）。そのことを確かめる。
2. **「(4) 準備」**（colab/setup.sh）は、Rust 側が変わったときだけ作り直すようにする。
   - 印のファイル `.mj_setup_done` に、Rust 側（riichienv-core・riichienv-python・Cargo.toml・Cargo.lock）の中身を表す番号を書く。例：`git rev-parse HEAD:riichienv-core` などを組み合わせる。
   - 同じなら飛ばす。今は「新しく展開すると印が消える」作りなので、git の形では、毎回作り直しにならないように直す。
3. **「(5) job.sh を走らせる」**は、ドライブの job.sh ではなく、リポジトリの `colab/job.sh` を走らせる。
   - 環境変数 `MJ_BASE`・`MJ_REPO` は今までどおり渡す。出力も今までどおり、画面と `status/run_<日時>.log` に出す。
   - **停止ボタンで、裏の学習も止まるようにする**：セルが止められた（KeyboardInterrupt）ら、走らせている bash とその子に SIGINT を送り、終わるのを待つ（学習は SIGINT で保存して止まる作り）。待っても終わらなければ、もう一度 SIGINT を送る。そのために、子は新しいプロセスグループで起動し、グループに送る。
4. **colab/job.sh を新しく置く**（中身は、司令役の下書きをそのまま使う）：/tmp/claude-0/-home-user-mahjong-rule-simulator/da9af2ec-6919-5e4b-badd-1dc46bb0d10d/scratchpad/drive_upload/job.sh。ただし、ドライブの job.sh のことを書いた説明の行は、リポジトリの colab/job.sh の説明に直す。
5. **ノートブックの説明（Markdown のセル）と、手順書 docs/ai_runbook.md の Colab の節**を、この形に直す。
   - 最初に一度だけ、GitHub の読み取りだけの鍵を作り、Colab のシークレット `GITHUB_TOKEN` に入れる。
   - 何を走らせるかは、ブランチの colab/job.sh に、司令役が書く。
   - ドライブに置くのは、ノートブックだけ。結果は runs/ と status/ に書く。
   - 手順書は設計の文書なので、古い記述は取り消し線と「（2026-11-11 改訂）」で直す。ノートブックとソースのコメントは、今の姿だけを書く。

## 確かめ（これだけ）
- ローカルの bare リポジトリを `file://` の URL で使って、ノートブックの (2)〜(5) を、Colab でないとき（`MJ_LOCAL_DIR`）の分かれ道で1回動かす。
  - 鍵の部分は、Colab でないときは鍵なしで取る分かれ道にする。
  - 確かめること：clone、2回目の fetch、setup.sh が2回目は飛ばされること、colab/job.sh が走ること。
  - job.sh は、確かめ用に、学習の代わりに `echo` だけの短いものを環境変数で差し替えられるようにする（`MJ_JOB` に別のファイルの道筋を入れたら、それを走らせる）。
- 停止ボタンの動きは、`sleep` だけの子を起動し、KeyboardInterrupt を起こして、子に SIGINT が届くことを確かめる（小さなテスト1つ、または手で1回）。
- ruff を通す。

## 報告（短く、すべて終わってから1回だけ。待つ間にターンを終えない）
- コミットの番号
- 直したこと（ノートブックのセルごとに1行）
- 確かめの結果
- 利用者がシークレットに入れる鍵の名前と、鍵に要る権限
