"""対局AI（設計は docs/design.md の9章「本番のモデルの再設計・第2版」）。

`import riichienv` からはこの部分を読み込まない（PyTorch がなくても本体は動く）。PyTorch は追加の依存（`ai`）で入れる。
本体（Rust）は `--release` で作る。結果は、リポジトリの外のフォルダに保存する。フォルダは学習ごとに1つ
（~/mahjong-runs/solo・~/mahjong-runs/discard。runs.py）。始め直すときは `--fresh` で、前の中身を archive に移す。

考える順番：局面を見る → 相手を読む → 自分の手を測る → どこまで押すかを決める → 打牌を選ぶ。

    python -m riichienv.ai.solo_learn --rounds N --resume    # 手牌価値モデル（一人麻雀）の学習（--fresh で始め直す）
    python -m riichienv.ai.learn --updates N --resume        # 打牌選択モデルの学習（--fresh で始め直す）

- inputs.py：入力の組み立て（本体の出力を、網に通す形にする）　　config.py：設定
- analysis.py：局の分析モデル　　round_table.py：結果ごとの表と、局の成績　　payoff.py：成績の式
- solo.py・solo_nets.py・solo_goal.py・solo_learn.py：一人麻雀の場、速度評価モデルと打点評価モデル、教師、学習
- solo_report.py・solo_check.py：一人麻雀の学習の進み具合の画面の数字、何切るの確かめ
- publish.py：進み具合の画面（solo_report.html・learn_report.html。どの画面にも学習の切り替え switch.html を
  足す）を、学習ごとに GitHub Pages に上げる
- nets.py：相手の読み・押し引き・打牌選択の網　　agent.py：1手を決める打ち手
- play.py：対局を同時に進める　　learn.py：打牌選択モデルの学習と評価　　reward.py：押し引きのお題と報酬関数
- learn_numbers.py：学習の記録と、進み具合の画面の数字
- runs.py：学習のフォルダ　　record.py：対局の記録
- checkpoint.py・memory.py・lock.py・sync.py：保存、メモリの見張り、使用中の印、置き場との同期
"""
