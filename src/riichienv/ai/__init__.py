"""対局AI（第1段階）の学習の仕組み。

`import riichienv` からはこの部分を読み込まない（PyTorch がなくても本体は動く）。使うときは
`riichienv.ai.models` などを直接 import する。PyTorch は追加の依存（`ai`）で入れる：

    uv sync --extra ai          # Linux では CPU 版の PyTorch、Mac では PyPI の版（MPS が使える）
    pip install 'mahjong-rule-simulator[ai]'

入口のコマンド（結果はリポジトリの外のフォルダ RUN に保存する）：

    python -m riichienv.ai.normalize --out RUN              # 正規化の値を測る（全ツッパ4人の天鳳の東風戦・半荘戦）
    python -m riichienv.ai.train --out RUN --time-limit 600  # 学習（段階1：1局だけの対局）。--resume で再開
    python -m riichienv.ai.evaluate --run RUN                # 保存した重みの評価

設定の項目は `riichienv.ai.config.AiConfig` を参照（`--width 128 --device mps` のように上書きできる）。
作りは、docs/design.md の「対局AI」と、設計メモの「4つのモデルと学習の仕組み」のとおり。

- features.py：トークンを numpy の配列にし、正規化する　　config.py：設定
- game.py：1局の対局（学ぶ側の判断の流れ）　　runner.py：多くの対局をまとめてモデルに通す
- models.py：4つのモデル　　batching.py：テンソルへの変換と、選ぶ・確率の計算
- ppo.py：PPO の更新　　checkpoint.py：保存と再開　　train.py / evaluate.py / normalize.py：入口
"""
