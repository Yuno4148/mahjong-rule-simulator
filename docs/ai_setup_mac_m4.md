# 会社の M4 の Mac で、本番のモデルの学習を回すための準備の手順（2026-11-15）

読む人：会社の M4 の Mac（メモリ 16GB か 24GB）に、対局AI の本番のモデルの学習を回す準備をする人。
この手順は、手順書（docs/ai_runbook.md）の 1.2「Mac」と 7.2「本番のモデルの学習の循環」と 9章「端末の切り替え」を、
M4 の Mac で本番のモデルを回す場合に絞って、順番に並べたものである。

## 0. 先に知っておくこと

- **本番のモデルは、まだ Mac で回したことがない**。Colab（T4 の GPU、CPU 2つ）でしか回していない。
  M4 の Mac で、メモリに収まるか、どれくらいの速さで回るかは、測っていない。だから、手順は
  「準備 → 短く回して測る → 本番を回すか決める」の順にしてある。
- この学習は、CPU と GPU の両方を使う。
  - 対局を打つあいだは、CPU が、判断の場面ごとの材料（向聴数、受け入れ、点数など）を数える。Colab では、
    1回の更新 約6分のうち、約3分半がこの計算だった（CPU 2つ）。CPU の数だけ並べて進む作りなので、
    CPU のコアが多い Mac では、ここが短くなる見込みがある。
  - 学習の計算は、GPU（Mac では MPS）がする。Colab では 約1分40秒だった。Mac でどうなるかは、測っていない。
- Mac は、メモリを OS と GPU で分け合う。学習は、メモリが上限を超えたら、保存して自分から止まる
  （上限は、コマンドの `--max-memory-gb` で渡す。4章）。
- 会社の Mac に、個人の GitHub の認証を入れることになる（リポジトリが非公開のため）。会社の決まりで
  問題がないかは、先に確かめておく。鍵やトークンは、チャットに貼らない。

## 1. 道具を入れる

ターミナルを開いて、上から順に打つ。

```bash
xcode-select --install
```

（git とコンパイラが入る。画面の案内に従う。すでに入っていれば、その旨が出る。）

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

（Rust。質問には、そのまま Enter で答える。）

```bash
source "$HOME/.cargo/env"
```

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

（uv。Python の道具。）

```bash
source "$HOME/.local/bin/env" 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"
```

Homebrew（https://brew.sh ）が入っているなら、次の2つも入れる（GitHub の認証と、ターミナルを閉じても回し続けるため）。

```bash
brew install gh tmux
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

本番のモデルのテスト（1〜2分）。すべて通ればよい。

```bash
python -m pytest -q tests/test_ai_cycle.py -m "not slow"
```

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
（OS と、ほかのアプリの分を残す。目安であって、測って決める値ではない）。下は 16GB の例。

```bash
caffeinate -i python -m riichienv.ai.cycle --run "$RUN" --updates 2 --boot-east 16 --boot-half 16 --learn-eval-games 8 --cycle-rebuild-every 1000 --max-memory-gb 10
```

- `caffeinate -i` は、回している間、Mac をスリープさせない。蓋は閉じない。
- 流れ：最初の牌譜（32局）→ 局の分析モデル → 相手の読みのモデル・手の進行の読みのモデル →
  学習を始める前の評価（小さく、8局ずつ）→ 更新2回。
- 途中でメモリの上限を超えると、「メモリが上限（…GB）を超えた」と出て止まる。そのときは、
  コマンドの最後に `--learn-chunk 128` を足して、もう一度回す（学習の計算を、より小さく分けて通す。
  学習の中身は変わらない）。

**見るもの**：`$RUN/cycle_log.jsonl` の、`"stage": "learn"` の行（2行ある）。

| 項目 | 意味 | Colab（T4、CPU 2つ）の値 |
|---|---|---|
| `cpus` | CPU の数 | 2 |
| `seconds` | 更新1回の時間（秒） | 329〜363 |
| `seconds_collect` | そのうち、対局を打つ時間 | 233〜258 |
| `t_inputs` | そのうち、CPU が材料を数える時間 | 200〜222 |
| `footprint_gb` | このプロセスが使っているメモリ（Mac の上限と比べる量） | — |
| `gpu_reserved_gb` | GPU が確保しているメモリ | 約4 |

Colab の値は、候補にアガリを入れる前の試し回し（trial5）のものなので、目安である。
この2行を、司令役（Claude）に見せれば、Mac で回すのがよいかを、数字で判断できる。
（`$RUN` をドライブに置いていないので、2行をそのまま貼るか、`cycle_log.jsonl` をドライブに置く。）

## 5. 本番を Mac で回すとき

4章の結果を見て、Mac で回すと決めた場合の手順。道は2つある。

### 5.1 Mac で、新しく最初から回す

Colab の学習とは別の学習として、新しい名前で始める。

```bash
export RUN=~/mahjong-runs/redesign_m4
```

```bash
mkdir -p "$RUN"
```

```bash
tmux new -s train
```

（この中で、次を打つ。ターミナルを閉じても回り続ける。抜けるのは `Ctrl-b` を押して離し `d`、つなぎ直すのは `tmux attach -t train`。）

```bash
caffeinate -i python -m riichienv.ai.cycle --run "$RUN" --updates 1000000 --boot-east 200 --boot-half 200 --max-memory-gb 10
```

- 更新の回数に、上限は置いていない（`--updates` は「合計がこの数になるまで」なので、届かない大きな数を渡している）。
- 止めるときは、`Ctrl-C` を1回。同じコマンドをもう一度打てば、続きから回る。

### 5.2 Colab で回している学習（redesign1）を、Mac で引き継ぐ

学習のフォルダは、Google ドライブの「マイドライブ/mahjong_ai/runs/redesign1」にある。

1. **Colab を止める**（ノートブックの停止ボタン。または、ランタイムを切る）。同じ学習を、2か所で同時に回さない。
2. Mac に、パソコン版の Google ドライブを入れて、同じアカウントでログインする。ドライブの同期が終わるのを待つ。
3. Mac のコードを、Colab と同じ版にする（2章の「更新されたとき」の3つ）。
4. 次を打つ。

```bash
export RUN="$HOME/Library/CloudStorage/GoogleDrive-<メールアドレス>/マイドライブ/mahjong_ai/runs/redesign1"
```

```bash
export MJ_READS_DIR=~/mahjong-reads/redesign1
```

（相手の読みのモデルと手の進行の読みのモデルのデータは、数GB になるので、ドライブではなく、Mac の手元に置く。
次の作り直しのときに、牌譜から取り出し直す。）

```bash
tmux new -s train
```

```bash
caffeinate -i python -m riichienv.ai.cycle --run "$RUN" --updates 1000000 --boot-east 200 --boot-half 200 --max-memory-gb 10
```

- 「使用中の印」で止まったときは、Colab が本当に止まっているかを確かめて、数分待ってから、もう一度打つ。
- 重みの保存は、CPU の形でしてあるので、Colab で保存したものを、そのまま Mac で読める。
- Mac から Colab に戻すときも、同じ順番（Mac を止める → 同期を待つ → Colab で「すべてのセルを実行」）。

## 6. まだ決まっていないこと・確かめていないこと

- M4 の Mac で、本番のモデルの学習の計算（MPS）が、メモリに収まるか。どれくらいの時間がかかるか。
- メモリの上限の値（10・16）は、目安である。4章で測った `footprint_gb` を見て、決め直す。
- 学習の計算を小さく分ける大きさ（`--learn-chunk`。既定 256）を、Mac でいくつにするのがよいか。
- 長く回したときに、メモリが少しずつ増えないか（M1 の Mac では、第1段階のモデルで増えたことがあり、
  直してある。本番のモデルでは、まだ確かめていない。docs/ai_mps_memory_notes.md）。
