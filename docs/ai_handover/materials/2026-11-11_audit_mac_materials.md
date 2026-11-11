# 監査役への参考材料：Mac でも学習を回せるようにする設計の案

作成：司令役。2026-11-11。

## 1. 主題と前提

- **主題**：学習を、Mac でも Colab でも、それぞれ好きな時に回せるようにする。その設計の案が、利用者の要件と保守性に合っているかを判断してほしい。
- **利用者の言葉**（この順に出た。司令役が2度、要件を取り違えた）：
  - 「同じ作業をMacでも行いたいから、必要なファイルを整理せよ」
  - 「なんでちょっと編集しただけでこんなに準備物が必要なんだ。Colab向けが変わった時点ですぐ使えるようでないとおかしいだろ。保守性を考えろ」
  - 「（--take-over を）外さないといけないのが根本おかしいだろ。好きな時に好きなほうで回せないとおかしいだろ」
  - 「それぞれを動かしたいと言っているだろ」
  - 「なんで2本比べに限定するんだ。学習を回したいと言っているだろ」
- **司令役の要件のまとめ**：
  - 学習を、Mac と Colab で、それぞれ独立に、好きな時に回せる。
  - 何を回すかは job.sh の1か所に書き、変えればどちらにもすぐ効く。
  - いまの job.sh の中身（2本の比べ）に限らない。
- **変えない決定**（設計メモ・引き継ぎの資料）：
  - 作業場所は特別扱いしない。コードは作業場所ごとに書き換えない。作業場所ごとに違うのは、準備（本体を作る、保存の先）と作業場所の設定（device・rollout_device・torch_threads・n_envs・lock_timeout_min。再開のときに引き継がず、その端末で指定する）だけ。
  - 端末は、出先は Colab、自宅は Mac（M1 の Mac mini、8GB、MPS）。すぐに切り替えられるようにする。
  - 肥大化させない。重複したソースを作らない。
- **監査役の決まり**：読んで判断するだけ。コードは書かず、テストも学習も走らせない。作業ツリーは書き換えない。
- **見るコード**：作業ツリー /home/user/mahjong-rule-simulator/.claude/worktrees/agent-ace7adc99abf9757d（作業用のブランチ claude/ai-phase1-wip の最新 924c74a）。
- **いま Colab で回っているもの**：colab/job.sh の2本目（runs/explore_e03）。止めない。

## 2. 今の作り（読む場所）

- **colab/ai_colab.ipynb**（ドライブに ai_colab_git.ipynb として置いた。直すとドライブに置き直しが要り、そのたびに利用者の許可が要る）
  - (2) ドライブをつなぐ。MJ_BASE＝マイドライブ/mahjong_ai。
  - (3) 鍵（Colab のシークレット）で、作業用のブランチの最新を git で取る。
  - (4) colab/setup.sh を走らせる。子は新しいプロセスグループで起動し、停止ボタンでグループに SIGINT を送る。
  - (5) リポジトリの colab/job.sh を、環境変数 MJ_BASE・MJ_REPO を渡して走らせる。出力は画面と MJ_BASE/status/run_<日時>.log。
- **colab/setup.sh**：pip で部品を入れ、maturin build --release で本体を作る（Colab の GPU 版の PyTorch を入れ直さないため uv を使わない）。Rust 側の中身の番号を .mj_setup_done に書き、同じなら飛ばす。
- **colab/job.sh**：何を回すかの1か所。今の中身は2本の比べ。
  - `RUN="$MJ_BASE/runs/$1"`
  - 保存があれば `--resume --take-over --n-envs 128 --ent-coef … --max-updates 残り`、なければ `--normalization … --n-envs 128 …`。
  - `python` をそのまま呼ぶ。
  - 終わると `MJ_BASE/status/report_<名前>.txt` に report を書く。
- **使用中の印**：src/riichienv/ai/lock.py。
  - 同じ端末の印で、そのプロセスが死んでいれば置き換える。
  - 別の端末の印で、15分以内に更新されていれば、始めずに止まる（終了コード4）。古ければ置き換える。
  - `--take-over` は、印を無視して始める。
  - --take-over は、Colab が切れた直後（Colab の VM は毎回、端末の名前が変わる）に押し直せるように、司令役が job.sh に入れた。
- **手順書 docs/ai_runbook.md**
  - 1.2 Mac の準備：Xcode のコマンドラインツール、rustup、uv、git clone、`git checkout claude/ai-phase1`（本線。古い）、`uv sync --extra ai`、`uv run --extra ai maturin develop --uv --release`、`source .venv/bin/activate`、caffeinate -i、tmux。
  - 9章 端末の切り替え：RUN を Google ドライブに置き、Mac はパソコン版の Google ドライブ（~/Library/CloudStorage/GoogleDrive-<メールアドレス>/マイドライブ/…）。止めてから、同期を待ち、次の端末で --resume。9.3 で、--take-over は相手が止まっていると分かっているときだけ。9.4 で、同じ RUN を2か所で同時に回さない。
- **作業場所の設定**：src/riichienv/ai/config.py の WORKPLACE_FIELDS。device は既定 auto（CUDA → MPS → CPU）。
- **メモリ**：上限 max_memory_gb 5.0。MPS は、プロセスのメモリ＋GPU の確保量で比べる。Colab の 128局で約2.1GB（プロセスだけ）。Mac での値は測っていない。

## 3. 司令役の案

- **Mac の入口のスクリプトを1つ足す**（例：mac/run.sh、20行前後）
  1. リポジトリへ移り、`git fetch origin claude/ai-phase1-wip` と `git reset --hard FETCH_HEAD` で最新にする（Mac の git の GitHub への認証は、利用者の Mac の設定に任せる）。
  2. `uv sync --extra ai`。Rust 側の中身の番号が前と違うときだけ、`uv run --extra ai maturin develop --uv --release` で本体を作り直し、番号を書く（setup.sh と同じ考え）。
  3. MJ_BASE を Mac 用の置き場所（パソコン版の Google ドライブの マイドライブ/mahjong_ai/mac）に、MJ_REPO をリポジトリにして、venv の python を道筋に入れる。
  4. `caffeinate -i bash colab/job.sh` を走らせ、出力を画面と MJ_BASE/status/run_<日時>.log に出す。Ctrl-C で止める（前面のプロセスグループに SIGINT が届き、学習は保存して止まる）。
- **結果の置き場所を、端末ごとに分ける**：Colab は mahjong_ai/runs/、Mac は mahjong_ai/mac/runs/。同時に動かしても、互いの学習に触れない。
- **変えないもの**：job.sh・学習のコード・ノートブック。

## 4. 司令役の懸念（判断してほしい）

1. **置き場所を分けることと、端末の切り替えの要件**：分けると、Colab で回していた学習を、Mac で続きから回すことが、そのままではできない。利用者は「すぐに切り替えられるように」とも言っている。両方を満たすには、どうするのがよいか。
2. **同じ job.sh を両方で走らせると、同じ学習の一覧を、それぞれが最初から回す**（例：explore_e10 を Mac でももう一度回す）。要件の「それぞれを動かしたい」「学習を回したい」と合っているか。要件は変えない前提で、問題があれば指摘してほしい。
3. **job.sh の --take-over**：置き場所を分ければ、端末をまたぐ事故は起きない。それでも残してよいか。
4. **job.sh の --n-envs 128**：Colab で測って決めた値で、作業場所の設定なのに job.sh に決め打ちしてある。Mac（8GB）でこのまま回してよいか。端末ごとの値の渡し方はどうするのがよいか。
5. **ノートブックと Mac の入口の重複**：「最新を取る → 本体を作る → job.sh を走らせる」が、ノートブック（Python）と Mac の入口（bash）に2つできる。保守性として許せるか。まとめるなら、どうまとめるか（ノートブックを直すとドライブに置き直しが要る）。
6. **パソコン版の Google ドライブに学習のフォルダを置くこと**：保存（checkpoint.pt）を、回している間ずっと書き込む。同期と速さの問題はないか。道筋にメールアドレスと言語（マイドライブ / My Drive）が入る点の扱い。
7. **ほかに足りないもの**。ただし、肥大化させないこと、要件を変えないことを優先する。

## 5. 判断してほしいこと

- 案が、要件と保守性に合っているか。合っていないなら、最小の直し。
- 上の懸念1〜7への判断。
- 直す行数の見込み（ソース・スクリプト・手順書）と、触るファイル。

## 6. 報告のしかた

- 日本語で、次の順に書く。誰が何をどうして、結果どうなったのか、どうしたいのか。最初に主題と前提、続けて結論を短く書く。
- 番号だけで端折らず、中身を書く。確かめたもの（読んだ）と推測を分ける。
- 直し方は、実装担当にそのまま渡せる形で、短く書く。
- 時間をかけすぎない。
