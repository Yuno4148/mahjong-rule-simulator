# 対局AIを Mac mini で回す手順書

読む人：手元の M1 の Mac mini（メモリ 8GB）で、自分でコマンドを打って学習を回す人。上から順に、そのまま打てる形で書いてある。

先に大事なことを3つ。

- Mac mini のメモリは、OS と分け合う。何日も回すので、**メモリが増え続けていないか**を、必ず見る（6章）。
- 本体（Rust）は **`--release` で作り直す**。`--release` を付けないと、最適化なしの本体ができて、約10倍遅い（測った値：対局40局×2の正規化が、最適化なしで 43.8 秒、`--release` で 4.3 秒）。
- 結果は、リポジトリの**外**のフォルダ（以下 `RUN`。例：`~/mahjong-runs/run1`）に保存する。`RUN` を消さなければ、止めても、何日あとでも続きから再開できる。

以下の `RUN` は、自分で決めたフォルダに読み替える。最初に、シェルの変数に入れておくと打ちやすい。

```bash
export RUN=~/mahjong-runs/run1
mkdir -p "$RUN"
```

## 1. 準備

### 1.1 道具を入れる

```bash
# Xcode のコマンドラインツール（git とコンパイラが入る。画面の案内に従う）
xcode-select --install

# Rust（rustup。質問にはそのまま Enter で答えて、既定で入れる）
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"

# uv（Python の道具）
curl -LsSf https://astral.sh/uv/install.sh | sh
source "$HOME/.local/bin/env" 2>/dev/null || export PATH="$HOME/.local/bin:$PATH"
```

### 1.2 リポジトリを取って、ブランチを切り替える

```bash
git clone https://github.com/<リポジトリの持ち主>/mahjong-rule-simulator.git
cd mahjong-rule-simulator
git checkout claude/ai-phase1
```

（すでに取ってあるなら、`git fetch` してから `git checkout claude/ai-phase1` と `git pull`。）

### 1.3 Python の部品と本体を作る

```bash
uv sync --extra ai
uv run --extra ai maturin develop --uv --release
```

2つ目が本体（Rust）の作り直しで、数分かかる。**この2つ目に `--release` が必須**（理由は上に書いたとおり。`uv sync` だけでは、本体は作り直されない）。コードを更新（`git pull`）したときも、同じ2つを打ち直す。

以降のコマンドは、リポジトリのフォルダの中で、`uv run --extra ai python -m ...` の形で打つ（`uv run --extra ai` を付けると、入れた部品を使う）。

### 1.4 MPS（Mac の GPU）が使えるか確かめる

```bash
uv run --extra ai python -c "import torch; print(torch.backends.mps.is_available())"
```

`True` なら使える。`False` なら CPU だけで回すことになる（設定は `--device cpu`）。

## 2. 最初に回す順番

### 2.1 正規化の値を測る（1回だけ。M1 で 1〜3 分の見込み。クラウドの CPU では約 30 秒）

```bash
uv run --extra ai python -m riichienv.ai.normalize --out "$RUN"
```

`RUN/normalization.json` ができる。

### 2.2 計算する場所の確かめ（check_device）

CPU と MPS で、同じ結果になるか・どちらが速いか・メモリはどうかを、1回のコマンドで確かめる。まず短く（各組み合わせ 2 分）。

```bash
uv run --extra ai python -m riichienv.ai.check_device --run "$RUN" --seconds 120
```

MPS を使えるときは、数分〜20 分かかる。最後に、次のような要点が出る。

```
要点：
  (1) 学習率0：OK（approx_kl 1.2e-09、clip_frac 0.000）
  (2) cpu と mps の評価：OK
  (3) cpu/cpu：xxx 判断/秒、更新 xx.x 秒、メモリ x.xx+0.00 GB
  (3) mps/mps：xxx 判断/秒、更新 xx.x 秒、メモリ x.xx+x.xx GB
  (3) cpu/mps：xxx 判断/秒、更新 xx.x 秒、メモリ x.xx+x.xx GB
```

確かめる3つと、結果の見方：

1. **学習率0**：学習率を0にして更新を2回回す。対局中に記録した確率と、更新のときに計算し直した確率が一致していれば、`approx_kl` はほぼ 0（1e-3 未満）、`clip_frac` は 0 になる。「要確認」なら、その計算する場所の組み合わせでは、更新が正しくない可能性がある。**止めて報告する**。
2. **cpu と mps の評価**：同じ重みを、CPU と MPS で評価して比べる。小数の誤差が違うので、1局ごとの結果は完全には一致しない（「結果が同じ対局」の割合が出る）が、平均は統計としてほぼ同じ（差が標準誤差の3倍以内）になるはず。「差が大きい」なら、**止めて報告する**。
3. **速さとメモリ**：推論と更新の場所の組み合わせ（cpu/cpu、mps/mps、cpu で推論して mps で更新）で、決まった時間ずつ回して、1秒あたりの判断数・更新1回の秒数・メモリを比べる。

**推論と更新の場所の決め方**

- 最初は、(3) で **1秒あたりの判断数が最も多い組み合わせ**を選ぶ。ただし、メモリ（プロセス + MPS の確保量）が上限の5GBに近い組み合わせは選ばない。
- 差が1割以内なら、いちばんメモリが少ない組み合わせを選ぶ（MPS の確保量は、形が毎回変わる対局中の推論で増えることがある。mps/mps で最後のメモリが、最大のメモリに近づき続けるなら、mps で推論するのはやめる）。
- 選んだ組み合わせは、学習のコマンドに付ける。`--device` が更新の場所、`--rollout-device` が対局中の推論の場所（省略すると、`--device` と同じ）。例：cpu で推論して mps で更新するとき：`--device mps --rollout-device cpu`。cpu/cpu なら `--device cpu`、mps/mps なら `--device mps`。
- 選んだら、`--seconds 300`（既定）の長さで、もう1回 check_device を回して確かめておくとよい。

### 2.3 試し回し（約 30〜60 分）

本番の前に、短く回して、動き方を見る。`--time-limit` は秒（3600 秒 = 1時間）。

```bash
caffeinate -i uv run --extra ai python -m riichienv.ai.train --out "$RUN" --time-limit 3600 \
  --device mps --rollout-device cpu     # 2.2 で決めた組み合わせに変える
```

回している間は、別のターミナルで `report`（4章）を見る。試し回しで確かめること：

- メモリが増え続けていない（`mem_GB` が横ばい）。
- 押し度が端に張り付いていない（`low`・`high` が 0.9 未満）。
- `clip` が 0.3 を超え続けていない。
- 打ち切り（`stop` が `Y`）が、毎回1回目（`steps` が 0）で起きていない。

試し回しの速さ（`dec/s`・`局/秒`）から、5章の「○万局ごとに report を送る」の○を決める。

試し回しの結果が悪かった（押し度が張り付いた・メモリが増え続けた など）ときは、`RUN` を別のフォルダに変えて（古い `RUN` は残しておく）、報告する。

### 2.4 本番の段階1

試し回しの `RUN` をそのまま続けてよい（再開は3章）。やり直したいときは、新しいフォルダを `RUN` にして、2.1 から。

```bash
caffeinate -i uv run --extra ai python -m riichienv.ai.train --out "$RUN" --resume --time-limit 21600 \
  --device mps --rollout-device cpu
```

`--time-limit 21600` は6時間。何日も回すときは、tmux の中で、時間を区切って回す（3章）。

## 3. 止め方と再開

### 3.1 時間を決めて止める

`--time-limit 秒` を付けると、その秒数が経った後の、最初の更新の区切りで、保存して止まる（更新1回に約 1 分かかるので、数十秒〜1分ほど長くなる）。

```bash
uv run --extra ai python -m riichienv.ai.train --out "$RUN" --resume --time-limit 21600 --device mps
```

### 3.2 再開する

`--resume` を付けると、保存した続きから回る。設定は保存してあるものを使い、引数で書いた項目だけ上書きされる（`--device` などは毎回書く）。再開のとき、保存した更新より後の記録（log.jsonl・eval.jsonl の行）は取り除かれる。

```bash
uv run --extra ai python -m riichienv.ai.train --out "$RUN" --resume --time-limit 21600 --device mps
```

### 3.3 Ctrl-C で止めたとき

- **1回** Ctrl-C を押す（または、`kill` で SIGTERM を送る）と、今の更新が終わったところで、保存して止まる。画面に「止める合図を受けた…」と出る。更新1回は約 1 分なので、少し待つ。
- **もう1回**押すと、保存せずに、すぐに終わる（直前の保存までは残る）。
- 保存は、`save_every`（10）更新ごとにもしている。保存の前に電源が切れても、最大10更新ぶん巻き戻るだけで、`RUN` は壊れない（保存は、一時ファイルに書いてから置き換える）。
- `RUN/snapshots/` に、50 更新ごとに番号つきの写しが残る（新しい 20 個）。`checkpoint.pt` が壊れたら、いちばん新しい写しを `checkpoint.pt` として置けば、そこから再開できる（`cp "$RUN/snapshots/ckpt_00000100.pt" "$RUN/checkpoint.pt"`）。

### 3.4 Mac をスリープさせない（caffeinate）

回している間にスリープすると止まる。コマンドの前に `caffeinate -i` を付けると、そのコマンドが続く間、スリープしない（上の例のとおり）。蓋を閉じると止まるので、閉じない。

### 3.5 ターミナルを閉じても続ける（tmux）

```bash
brew install tmux                 # Homebrew が入っていなければ https://brew.sh から
tmux new -s train                 # 新しい画面を作る（以降のコマンドは、この中で打つ）
caffeinate -i uv run --extra ai python -m riichienv.ai.train --out "$RUN" --resume --time-limit 21600 --device mps
```

- 抜ける（回したまま、ターミナルを閉じられる）：`Ctrl-b` を押して離し、`d`。
- つなぎ直す：`tmux attach -t train`。
- 画面の一覧：`tmux ls`。終わらせる：中で `exit`。

## 4. 記録の見方（report）

別のターミナルで、いつでも打てる（学習を止めなくてよい）。

```bash
uv run --extra ai python -m riichienv.ai.report --run "$RUN" --last 10
```

最近 10 回ぶんの更新ごとの値と、評価ごとの値が、文字だけの短い表で出る。**この出力をそのまま貼り付けて報告してよい**。目安を外れた値には、右端に `!` で始まる印が付く（最後の「注意」の欄にもまとめる）。

**更新ごとの表（[更新ごと]）の列**

| 列 | 意味 | 見方 |
| --- | --- | --- |
| upd | 更新の番号 | |
| score | 局の素点の増減÷1000 の平均（学習に使った局） | 段階1で、上がっていけばよい。全ツッパ3人相手なので、最初はマイナス |
| reward | 学習に使った局の結果の平均（段階1では素点の増減÷1000、段階2では最終的なポイントの予測の差） | |
| ent | 方策のエントロピー（選択のばらつき） | 急に 0 に近づくときは、方策が固まりすぎている |
| kl | 最後に測ったミニバッチの approx_kl（方策の動いた量） | 目安は 0.02 以下。0.02 を超えると、その回の更新は打ち切られる |
| clip | 最後に測ったミニバッチの clip_frac（確率が枠の外に出た判断の割合） | 0.2 前後以下がよい。0.3 を超え続けたら注意（`!C`） |
| stop | 打ち切ったか（Y・-） | 時々 Y は普通。毎回 Y で steps が 0 なら、学習率が大きすぎる（`!K`） |
| steps | 重みを動かした回数 | 打ち切りがなければ、ミニバッチの数 × epochs（2） |
| push | 押し度の平均 | |
| low / high | 押し度が 0.05 未満・0.95 超の割合 | どちらかが 0.9 以上なら、押し度が端に張り付いている（`!P`） |
| dec/s | 対局中の1秒あたりの判断数 | 速さの目安（8章） |
| upd_s | 更新1回の秒数 | |
| mem_GB | プロセスのメモリ + MPS の確保量 | 6章 |

**評価ごとの表（[評価ごと]）の列**：長さ（1局・東風・半荘）ごとに1行。

- score：1局は素点の増減÷1000、東風・半荘は最終的なポイント（素点＋順位点）の平均 +- 標準誤差。**成績の本体**。段階1は1局の score を見る。段階2では東風・半荘の score を見る。全ツッパの機械より強くなれば、プラスになる。
- win・tenpai・dealin：和了率・テンパイ率・放銃率（局ごと）。全ツッパの機械は、和了率が約 23%、放銃率が約 17%。
- push・edge：押し度の平均と、押し度が両端の区画に入る割合（0.9 以上で `!P`）。
- sec：評価にかかった秒数。

生の記録は `RUN/log.jsonl`（更新ごと）と `RUN/eval.jsonl`（評価ごと）に1行ずつ入っている。

## 5. 止めて報告する目安

次のどれかが起きたら、学習を止めて（Ctrl-C を1回）、報告する。**そのとき送るもの：`report` の出力と、`RUN/config.json`**（可能なら、`RUN/log.jsonl` の末尾 20 行も）。

1. **損失が有限でなくなって止まった**。画面に「保存せずに止める」と出て、終了コードが 2。保存は上書きされていない。`RUN/log.jsonl` の最後の行（`event: non_finite`）も送る。再開しないで、報告を待つ。
2. **メモリの上限で止まった**。画面に「メモリの上限 5.0 GB を超えた」と出て、終了コードが 3。保存はしてある。報告を待つ（6章）。
3. **押し度の9割以上が端の1区画にある状態が、3回の評価で続いた**（report の注意の欄に `!P`）。
4. **clip_frac が 0.3 を超え続ける**（`!C`。3回の更新で続く）。
5. **打ち切りが毎回1回目で起きる**（`!K`）。
6. **一定の対局を回しても、評価の成績が上がらない**。段階1では **10 万局ごと** に `report` の出力を送る（クラウドの CPU で約 3 時間。M1 の速さは 2.3 の試し回しで測り、**10 万局にかかる時間を見積もって**、送る間隔を決めてよい）。評価の1局の score が、最初の評価から 3 回続けて上がっていないときは、止めて報告する。

## 6. メモリの見張り

メモリが 8GB なので、**5GB（既定の上限）を超えないこと**を最優先にする。上限は、設定 `max_memory_gb`（既定 5.0）。「プロセスのメモリ + MPS の確保量」が上限を超えると、保存して止まる（0 にすると見張らない。0 にしないこと）。

- **アクティビティモニタ**（アプリケーション → ユーティリティ）の「メモリ」の欄の下にある **「メモリプレッシャー」** のグラフを見る。緑ならよい。**黄色**になったら、すぐ止める（Ctrl-C を1回）。**赤**は、止めて、他のアプリも閉じる。回している間は、ほかの重いアプリ（ブラウザで動画・Xcode など）を開かない。
- **report の `mem_GB`**：更新ごとの、プロセスのメモリ + MPS の確保量（GB）。段階1の試し回しで約 1.3〜1.5GB で横ばいだった（クラウドの CPU）。**更新を重ねても、`mem_GB` が増え続けないこと**が条件。上限の 8 割（4GB）を超えると、`!M` が付く。
- **学習と同時に goal（目標の判定）を回さない**。goal は、東風戦と半荘戦をそれぞれ1万回打つので、時間もかかり、メモリも学習と合わせて足される。goal は、学習を止めて（保存してから）、単独で回す。
- **同時に進める対局の数（`--n-envs`）**：既定は 64。減らすとメモリは減るが、遅くなる。メモリが厳しいときは、`--n-envs 32` にする（再開のときにも指定できる）。増やしても、メモリは対局の数に比例して増える程度（クラウドの CPU で、64 対局の学習が約 1.3GB）。
- check_device の (3) の `メモリ プロセス a GB（最後 b）+ MPS c GB` も、同じ見方（最後が最大に近づき続けるなら、増え続けている）。

## 7. 段階2の手順（東風戦・半荘戦）

段階1で、評価の成績が上がってから進む。**混ぜる割合と、段階2へ移る時期は、段階1の結果を見て、司令役（設計の担当）が決めて伝える**。自分では決めない。

順番：outcome → 混ぜた学習 → goal。

```bash
# (1) 最終的なポイントの予測のモデル（段階1の重みで打たせて作る）
uv run --extra ai python -m riichienv.ai.outcome --run "$RUN" --device mps --rollout-device cpu

# (2) 混ぜた学習（割合は司令役が伝えた値に変える。ここは例）
caffeinate -i uv run --extra ai python -m riichienv.ai.train --out "$RUN" --resume --time-limit 21600 \
  --mix-single 0.5 --mix-east 0.25 --mix-half 0.25 --device mps --rollout-device cpu

# (3) 目標の判定（学習を止めてから、単独で。東風戦・半荘戦の各1万回）
uv run --extra ai python -m riichienv.ai.goal --run "$RUN" --device cpu
```

所要時間の目安（**クラウドの CPU 4コアで測った値。M1 の値ではない**。M1 では、2.2 の check_device の速さで読み替える）：

【測定値の表（あとで入れる）】

goal は、東風戦と半荘戦の各 1 万回の結果が、`RUN/goal.jsonl` に1行足される。「下の端が0を上回る」が両方 True なら、目標の達成。

## 8. 速さの目安（クラウドの CPU 4コアで測った値。M1 では違う）

【測定値（あとで入れる）】
