# mahjong-rule-simulator

ルールを項目ごとにオンオフ・数値で組み合わせられる、四人打ちの麻雀対局シミュレーター。
[RiichiEnv](https://github.com/smly/RiichiEnv)（Apache-2.0）を土台にしている。

- 要件：[docs/requirements.md](docs/requirements.md)
- 設計：[docs/design.md](docs/design.md)

## 開発環境

```bash
uv sync --dev            # Python の環境を作り、本体をビルドして入れる
uv run pytest            # Python のテスト
PYO3_PYTHON=$PWD/.venv/bin/python cargo test --all-targets --all-features   # Rust のテスト
```

## ライセンス

Apache License 2.0。RiichiEnv から取り込んだ部分の出典は [NOTICE](NOTICE) に記す。
