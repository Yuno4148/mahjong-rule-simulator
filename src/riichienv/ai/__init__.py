"""対局AI（第1段階）の学習の仕組み。

`import riichienv` からはこの部分を読み込まない（PyTorch がなくても本体は動く）。使うときは
`riichienv.ai.models` などを直接 import する。PyTorch は追加の依存（`ai`）で入れる：

    uv sync --extra ai          # Linux では CPU 版の PyTorch、Mac では PyPI の版（MPS が使える）。Colab は setup.sh
    pip install 'mahjong-rule-simulator[ai]'

入口のコマンド（結果はリポジトリの外のフォルダ RUN に保存する）。本体（Rust）は `--release` で作り直す
（`--release` なしは約10倍遅い）：

    uv sync --extra ai
    uv run --extra ai maturin develop --uv --release         # 本体の作り直し（Python のテストや学習の前に）

    python -m riichienv.ai.normalize --out RUN              # 正規化の値を測る（全ツッパ4人の天鳳の東風戦・半荘戦）
    python -m riichienv.ai.check_device --run RUN           # 計算する場所（CPU と、あれば GPU）の確かめ。要点を短く出す
    python -m riichienv.ai.train --out RUN --time-limit 600  # 学習（段階1：1局だけの対局）。--resume で再開
    python -m riichienv.ai.report --run RUN [--last 10]      # 記録（log.jsonl・eval.jsonl）の短い表と、注意の印
    python -m riichienv.ai.evaluate --run RUN                # 保存した重みの評価（1局だけ・東風戦・半荘戦）

段階2（東風戦・半荘戦。設定の mix_east / mix_half で対局の長さの割合を決める）：

    python -m riichienv.ai.outcome --run RUN                 # 最終的なポイントの予測のモデル（作り直しも同じ）
    python -m riichienv.ai.train --out RUN --resume --mix-single 0.5 --mix-east 0.25 --mix-half 0.25
    python -m riichienv.ai.train --out RUN --resume --past-self true   # 相手に過去の自分（RUN/past.pt）を混ぜる
    python -m riichienv.ai.goal --run RUN [--games 10000]    # 目標の判定（95%信頼区間の下の端が0超か）

回す手順は docs/ai_runbook.md（最初に回す順番・止め方と再開・記録の見方・止めて報告する目安・
メモリの見張り・段階2の手順。作業場所ごとの準備の節：Mac・Google Colab・Linux。端末の切り替えの節もある）。
作業場所によらず、コマンドは同じ。GPU は、その計算機にあるもの（CUDA があれば CUDA、なければ MPS。
memory.gpu_kind）を使う。Colab は colab/ai_colab.ipynb（ドライブの job.sh を走らせる）。
作業場所の設定（device など。config.py の WORKPLACE_FIELDS）は、保存から引き継がない。

設定の項目は `riichienv.ai.config.AiConfig` を参照（`--width 128 --device mps` のように上書きできる）。
作りは、docs/design.md の「対局AI」と、設計メモの「4つのモデルと学習の仕組み」のとおり。

- features.py：トークンを numpy の配列にし、正規化する　　config.py：設定
- game.py：1局の対局（学ぶ側の判断の流れ）　　runner.py：多くの対局をまとめてモデルに通す
- models.py：4つのモデル　　batching.py：テンソルへの変換と、選ぶ・確率の計算
- outcome.py：最終的なポイントの予測のモデル（段階2）　goal.py：目標の判定の評価（段階2）
- ppo.py：PPO の更新　　checkpoint.py：保存と再開　　memory.py：メモリと GPU の見張り
- train.py / evaluate.py / normalize.py / check_device.py / report.py：入口
"""
