# 会社の M4 の Mac で、本番のモデルの学習を回すための準備の手順（2026-11-15）

読む人：会社の M4 の Mac（メモリ 16GB か 24GB）に、対局AI の本番のモデルの学習を回す準備をする人。
この手順は、手順書（docs/ai_runbook.md）の 1.2「Mac」と 7.2「本番のモデルの学習の循環」と 9章「端末の切り替え」を、
M4 の Mac で本番のモデルを回す場合に絞って、順番に並べたものである。

## 0. 先に知っておくこと

- **本番のモデルは、まだ Mac で回したことがない**。Colab（T4 の GPU）でしか回していない。M4 の Mac で、
  メモリに収まるか、どれくらいの速さで回るかは、測っていない。CUDA で保存した重みを MPS で読み込むことも、
  読める作り（重みは CPU の形で保存し、読むときに場所を移す）だが、実機では確かめていない。
  だから、手順は「準備 → 短く回して測る → 本番を回すか決める」の順にしてある。
- この学習は、CPU と GPU の両方を使う。
  - 対局を打つあいだは、CPU が、判断の場面ごとの材料（向聴数、受け入れ、点数など）を数える。CPU の数だけ
    並べて進む作りなので、CPU のコアが多いほど、ここが短くなる。
  - 学習の計算は、GPU（Mac では MPS）がする。
  - Colab での実際の値は、4章の表にある（出どころ：ドライブの runs/trial5 と runs/redesign1 の cycle_log.jsonl）。
- **macOS 15 以降が要る**（このリポジトリが使う PyTorch 2.15 の MPS の条件。docs/ai_mps_memory_notes.md 1章）。
- Mac は、メモリを OS と GPU で分け合う。学習は、**更新が1回終わるたびに**メモリを測り、上限を超えていたら
  保存して自分から止まる。上限は `--max-memory-gb` で渡す。**渡さないと 5GB で止まる**（既定値。Mac mini の
  8GB に合わせた値）。Colab では、CPU 側 約3.5〜4GB と GPU 約3GB を使っていたので、Mac では 5GB を超える
  見込みが高い（推測。測っていない）。
- 読みのデータを作り直すとき（更新50回ごと）、新しい対局を、CPU の数だけのプロセスに分けてたどる。プロセス
  1つあたり約240MB（Linux で測った値）を使い、このメモリは `--max-memory-gb` の測る量に入らない。M4 の
  CPU が10個なら、約2.4GB が上乗せになる。減らすときは `--reads-workers 4` のように渡す（取り出すデータは変わらない）。
- 会社の Mac に、個人の GitHub の認証を入れることになる（リポジトリが非公開のため）。会社の決まりで
  問題がないかは、先に確かめておく。鍵やトークンは、チャットに貼らない。

## 1. 道具を入れる

ターミナルを開いて、上から順に打つ。

```bash
xcode-select --install
```

（git とコンパイラが入る。画面の案内に従う。すでに入っていれば、その旨が出る。）

Homebrew（Mac の道具を入れる道具）を入れる。すでに入っていれば（`brew --version` が通れば）飛ばす。

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

（最後に表示される「Next steps」の2行（`eval "$(/opt/homebrew/bin/brew shellenv)"` を含むもの）を、そのまま打つ。）

GitHub の認証の道具（gh）と、ターミナルを閉じても回し続ける道具（tmux）を入れる。

```bash
brew install gh tmux
```

Rust を入れる（質問には、そのまま Enter で答える）。

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

```bash
source "$HOME/.cargo/env"
```

uv（Python の道具）を入れる。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

```bash
source "$HOME/.local/bin/env" 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"
```

## 2. コードを取って、作る

GitHub にログインする（ブラウザが開く。非公開のリポジトリを取るため）。

```bash
gh auth login
```

リポジトリを取って、作業用のブランチに切り替える。

```bash
gh repo clone Yuno4148/mahjong-rule-simulator
```

```bash
cd mahjong-rule-simulator
```

```bash
git checkout claude/ai-phase1-wip
```

Python の部品と、本体（Rust）を作る。2つ目は数分かかる。**2つ目の `--release` は必須**（付けないと、約10倍遅い）。

```bash
uv sync --extra ai
```

```bash
uv run --extra ai maturin develop --uv --release
```

```bash
source .venv/bin/activate
```

（最後の1行は、ターミナルを開くたびに打つ。）

あとでコードが更新されたときは、次の3つを打ち直す。

```bash
git pull
```

```bash
uv sync --extra ai
```

```bash
uv run --extra ai maturin develop --uv --release
```

## 3. 動くことを確かめる

GPU（MPS）が使えるか。`mps` と出ればよい。

```bash
python -c "from riichienv.ai import memory; print(memory.gpu_kind())"
```

本番のモデルのテスト。すべて通ればよい（Linux の4コアで約45秒。Mac では測っていない）。

```bash
python -m pytest -q tests/test_ai_cycle.py -m "not slow"
```

このテストは CPU で回るので、MPS は通らない。本番のモデルが MPS で初めて動くのは、4章である。

## 4. 短く回して、速さとメモリを測る

本番を回す前に、Colab と同じ大きさの対局（1回の更新 64卓）を、更新2回だけ回して、測る。
結果の置き場所は、Mac の手元のフォルダにする（測るだけなので、ドライブには置かない）。

```bash
export RUN=~/mahjong-runs/m4test
```

```bash
mkdir -p "$RUN"
```

メモリの上限は、Mac のメモリに合わせて渡す。目安は、**16GB の Mac なら 10、24GB の Mac なら 16**
（OS と、ほかのアプリの分を残す。目安であって、測って決めた値ではない）。下は 16GB の例。

```bash
caffeinate -i python -m riichienv.ai.cycle --run "$RUN" --updates 2 --boot-east 16 --boot-half 16 --learn-eval-games 8 --max-memory-gb 10
```

- `caffeinate -i` は、回している間、Mac をスリープさせない。蓋は閉じない。
- 流れ：最初の牌譜（東風戦16対局・半荘戦16対局）→ 局の分析モデル → 相手の読みのモデル・手の進行の読みのモデル →
  学習を始める前の評価（東風戦・半荘戦 × 選び方2通り、それぞれ8対局）→ 更新2回。
- `--updates` は「合計がこの数になるまで」である。**同じフォルダで打ち直しても、測り直しにはならない**
  （2回終わっていれば、何もせずに終わる）。測り直すときは、フォルダを新しくする（下の例）。
- 更新が終わった時にメモリが上限を超えていると、「メモリが上限（…GB）を超えた」と出て止まる。そのときは、
  **新しいフォルダで**、コマンドの最後に `--learn-chunk 128` を足して、もう一度回す（学習の計算を、より小さく
  分けて通す。学習の中身は変わらない。メモリが下がる見込みだが、測っていない）。

```bash
export RUN=~/mahjong-runs/m4test2
```

```bash
mkdir -p "$RUN"
```

**見るもの**：`cycle_log.jsonl` の、`"stage": "learn"` の行（2行ある）。次のコマンドで取り出せる。

```bash
grep '"stage": "learn"' "$RUN/cycle_log.jsonl"
```

| 項目 | 意味 | Colab（CPU 2つ。trial5） | Colab（CPU 8つ。redesign1、更新1〜6回目） |
|---|---|---|---|
| `cpus` | CPU の数 | 2 | 8 |
| `seconds` | 更新1回の時間（秒） | 329〜363 | 212〜224 |
| `seconds_collect` | そのうち、対局を打つ時間 | 233〜258 | 106〜114 |
| `t_inputs` | そのうち、CPU が材料を数える時間 | 199〜222 | 54〜57 |
| `footprint_gb` | このプロセスが使っているメモリ（Mac の上限と比べる量。Mac だけ出る） | — | — |
| `gpu_reserved_gb` | GPU が確保しているメモリ | 4.1〜4.8 | 4.3〜5.4 |

出どころ：ドライブの「マイドライブ/mahjong_ai/runs/trial5/cycle_log.jsonl」と「…/runs/redesign1/cycle_log.jsonl」。
trial5 は、候補にアガリを入れる前のコード、redesign1 は、押し引きの出力から3択を外す前のコードなので、どちらも目安である。
学習の計算の時間は、`seconds` から `seconds_collect` を引いた値（redesign1 で約100〜110秒）。

この2行を、司令役（Claude）に見せれば、Mac で回すのがよいかを、数字で判断できる。
（`$RUN` をドライブに置いていないので、2行をそのまま貼るか、`cycle_log.jsonl` をドライブに置く。）

## 5. 本番を Mac で回すとき

4章の結果を見て、Mac で回すと決めた場合の手順。道は2つある。

**tmux についての注意**：`export` と `source .venv/bin/activate` は、**tmux の画面の中で**打つ。外で打っても、
tmux がすでに動いていると、中に伝わらないことがある。`tmux new -s train` が「duplicate session」で失敗したら、
前の画面が残っている（`tmux attach -t train` でつなぐか、名前を変える）。
抜けるのは `Ctrl-b` を押して離し `d`、つなぎ直すのは `tmux attach -t train`。

### 5.1 Mac で、新しく最初から回す

Colab の学習とは別の学習として、新しい名前で始める。

```bash
tmux new -s train
```

ここから先は、tmux の画面の中で打つ。

```bash
cd ~/mahjong-rule-simulator && source .venv/bin/activate
```

（リポジトリを取った場所が違うときは、`cd` の先を合わせる。）

```bash
export RUN=~/mahjong-runs/redesign_m4
```

```bash
mkdir -p "$RUN"
```

```bash
caffeinate -i python -m riichienv.ai.cycle --run "$RUN" --updates 1000000 --boot-east 200 --boot-half 200 --max-memory-gb 10
```

- 更新の回数に、上限は置いていない（`--updates` は「合計がこの数になるまで」なので、届かない大きな数を渡している）。
- 止めるときは、`Ctrl-C` を1回。同じコマンドをもう一度打てば、続きから回る。

### 5.2 Colab で回している学習（redesign2）を、Mac で引き継ぐ

学習のフォルダは、Google ドライブの「マイドライブ/mahjong_ai/runs/redesign2」にある（redesign1 は、押し引きの出力から
3択を外す前の重みなので、いまのコードでは続けられない）。

**同じ学習を、2か所で同時に回さない。** Colab の側は、いつも使用中の印を押し切って始める作り
（colab/job.sh が `--take-over` を付ける）なので、印では守れない。守りは、次の手順1だけである。

1. **Colab を止める**（ノートブックの停止ボタンを押し、ランタイムを切る。「ランタイム」→「セッションを管理」で、
   終了していることを確かめる）。止めた後は、Colab で「すべてのセルを実行」を押さない。
2. Mac に、パソコン版の Google ドライブを入れて、同じアカウントでログインする。設定で「ミラーリング」にするか、
   `mahjong_ai/runs/` を「オフラインで使用可能」にする（ストリーミングのままだと、読み書きのたびに通信が入る）。
   同期が終わるのを待つ（メニューバーのアイコンが「最新の状態」になるまで）。
3. Mac のコードを、Colab と同じ版にする（2章の「更新されたとき」の3つ）。
4. tmux の画面を作り、その中で、次を打つ。

```bash
tmux new -s train
```

```bash
cd ~/mahjong-rule-simulator && source .venv/bin/activate
```

```bash
export RUN="$HOME/Library/CloudStorage/GoogleDrive-<メールアドレス>/マイドライブ/mahjong_ai/runs/redesign2"
```

（ドライブの言語の設定によっては、「マイドライブ」が「My Drive」になる。Finder で確かめる。）

**道筋が合っているかを、必ず確かめる。** 次のコマンドで、2つのファイルが表示されればよい。
表示されないまま回すと、新しい学習が、最初から黙って始まってしまう。

```bash
ls "$RUN/learn.pt" "$RUN/brain.pt"
```

```bash
export MJ_READS_DIR=~/mahjong-reads/redesign2
```

（相手の読みのモデルと手の進行の読みのモデルのデータは、数GB になるので、ドライブではなく、Mac の手元に置く。
次の作り直しのときに、牌譜から取り出し直す。これを忘れると、データがドライブの `RUN/reads` に書かれる。）

```bash
caffeinate -i python -m riichienv.ai.cycle --run "$RUN" --updates 1000000 --boot-east 200 --boot-half 200 --max-memory-gb 10
```

- 「使用中の印」（`lock.json`）で止まったときは、Colab が本当に止まっているかを確かめてから、最後の更新から
  15分を過ぎるのを待って、もう一度打つ。印の時刻は、更新が1回終わるたびにしか新しくならない
  （最初の牌譜・評価・作り直しの間は古くなる）ので、印は、2か所で回すことを確実には防げない。
- Mac から Colab に戻すときも、同じ順番（Mac で `Ctrl-C` → 保存の表示を待つ → ドライブの同期を待つ →
  Colab で「すべてのセルを実行」）。Colab で書いた後は、ドライブに反映されるまで数分かかる（手順書 9.2）。

### 5.3 ドライブを使わずに、置き場（Cloudflare R2）で同期する（2026-11-16）

Google ドライブのデスクトップ版を入れずに、Mac と Colab で同じ学習を引き継ぐための仕組み（`riichienv/ai/sync.py`）。
学習のフォルダは、それぞれの端末の手元に置き、S3 の形の置き場（R2 のバケット）とそろえる。

- `cycle` に `--sync` を付けると、始める前に置き場から取ってきて（pull）、更新のたびと終わったときに上げる（push）。
- 使用中の印（`lock.json`）も置き場に上がる。もう片方の端末が回していれば、始める前の pull で印が届き、止まる。
- 最後にそろえた後で、置き場のほうが変わっていたら（もう片方が書いた）、push せずに止まる。古いフォルダで、
  新しい置き場を上書きしないため。
- 置き場の場所：`s3://<バケット>/runs/<フォルダの名前>/`。手で動かすときは
  `python -m riichienv.ai.sync status|pull|push --run "$RUN"`。

**設定（鍵）**：Mac では `~/.config/mahjong-ai/sync.env` に書く（`chmod 600`。リポジトリには入れない）。

```
MJ_SYNC_ENDPOINT=https://<アカウントのID>.r2.cloudflarestorage.com
MJ_SYNC_BUCKET=<バケットの名前>
MJ_SYNC_ACCESS_KEY_ID=<アクセスキーのID>
MJ_SYNC_SECRET_ACCESS_KEY=<シークレットのアクセスキー>
```

Colab では、同じ4つを、同じ名前でシークレット（左の鍵のアイコン）に入れ、「ノートブックからのアクセス」を ON にする。
4つともあれば、`colab/job.sh` は学習のフォルダを `/content/runs/` に置いて `--sync` で回す（`--take-over` は付けない）。
なければ、今までどおりドライブで回す。

**Mac で回す**：

```bash
caffeinate -i python -m riichienv.ai.cycle --run ~/mahjong-runs/redesign2 --updates 1000000 \
  --boot-east 200 --boot-half 200 --max-memory-gb 13 --learn-eval-every 100 --sync
```

**端末を替えるとき**：今の端末で `Ctrl-C` → 保存と push の表示を待つ（置き場の印が消える）→ もう片方で始める。
切れて push できずに終わったときは、置き場の印が古くなる（最後の更新から15分）まで待つ。

## 6. まだ決まっていないこと・確かめていないこと

- M4 の Mac で、本番のモデルの学習の計算（MPS）が、メモリに収まるか。どれくらいの時間がかかるか。
- CUDA で保存した重みと学習の状態を、MPS で読み込めるか（読める作りだが、実機では確かめていない）。
- メモリの上限の値（10・16）は、目安である。4章で測った `footprint_gb` を見て、決め直す。
- 学習の計算を小さく分ける大きさ（`--learn-chunk`。既定 256）を、Mac でいくつにするのがよいか。
- 長く回したときに、メモリが少しずつ増えないか（M1 の Mac では、第1段階のモデルで増えたことがあり、
  直してある。本番のモデルでは、まだ確かめていない。docs/ai_mps_memory_notes.md）。
