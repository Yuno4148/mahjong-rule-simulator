# mahjong-rule-simulator

ルールを項目ごとにオンオフ・数値で組み合わせられる、四人打ちの麻雀対局シミュレーター。
[RiichiEnv](https://github.com/smly/RiichiEnv)（Apache-2.0）を土台にしている。

- 要件：[docs/requirements.md](docs/requirements.md)
- 設計：[docs/design.md](docs/design.md)

## 使い方（Python）

```python
from riichienv import GameRule, RiichiEnv

env = RiichiEnv(game_mode="4p-half", seed=1, rule="renmei")  # プリセットの名前で渡す
obs = env.reset()
while not env.done():
    actions = {pid: o.legal_actions()[0] for pid, o in obs.items() if o.legal_actions()}
    obs = env.step(actions)
print(env.scores(), env.ranks(), env.points())

rule = GameRule.preset("kyoukai")  # 独自ルールはプリセットから項目を書き換えて作る
rule.aka_dora = True
rule.save("my_rule.json")  # JSON に保存し、GameRule.load("my_rule.json") で読み込む
env = RiichiEnv(game_mode="4p-half", seed=1, rule=GameRule.load("my_rule.json"))
```

プリセットの名前は `renmei`（連盟）、`saikouisen`（最高位戦）、`kyoukai`（協会）、`wrc`、`tenhou`、`mjsoul`。
設定項目の一覧は [docs/design.md](docs/design.md) の2章にある。

## 使い方（画面）

ブラウザで、ルールの設定と、ランダムの相手3人との練習対局ができる。

```bash
cargo install wasm-pack                       # 初回のみ
rustup target add wasm32-unknown-unknown      # 初回のみ
cd riichienv-ui
npm install                                   # 初回のみ
npm run build:wasm && npm run build:tiles     # 本体（Rust）を変えたときも build:wasm をやり直す
npm run dev
```

起動したら、ブラウザで http://localhost:8000/app.html を開く。

- 「ルールの設定」で、プリセットを選ぶか項目を変える。名前を付けてブラウザに保存でき、JSON（Python の `GameRule.load` で読める形）にも書き出せる。
- 「練習」で、対局の長さと自分の席を選んで「対局を始める」を押す。捨てる牌は手牌をクリックし、鳴き・リーチ・アガリはボタンで選ぶ。局の終わりには全員の手牌を開けて結果を表示する。終局後に点数・順位・ポイントを表示し、牌譜を MJAI 形式で保存できる。

## 開発環境

```bash
uv sync --dev            # Python の環境を作り、本体をビルドして入れる
uv run pytest            # Python のテスト
PYO3_PYTHON=$PWD/.venv/bin/python cargo test --all-targets --all-features   # Rust のテスト
cd riichienv-ui && npm test && npm run lint   # 画面のテスト（先に npm run build:wasm と build:tiles を行う）
```

## ライセンス

Apache License 2.0。RiichiEnv から取り込んだ部分の出典は [NOTICE](NOTICE) に記す。
