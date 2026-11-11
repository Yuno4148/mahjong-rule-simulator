#!/usr/bin/env bash
# Colab で走らせるコマンド（司令役が書く。コマンドは手順書 docs/ai_runbook.md と同じ）。
# ノートブックが、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（取ったコード）を渡す。
#
# 今の中身：試し回し selfplay1（学習の相手は自分と同じモデル。同時に128局）を、保存の続きから3時間回す。
# 切れて押し直したときは、前の Colab はもう止まっているので、使用中の印を外して続ける（--take-over）。

cd "$MJ_REPO"
NORM="$MJ_REPO/docs/ai_handover/logs/stage1_run1/normalization.json"
RUN="$MJ_BASE/runs/selfplay1"
SET="--time-limit 10800 --n-envs 128"
if [ -f "$RUN/checkpoint.pt" ]; then
  python -m riichienv.ai.train --out "$RUN" --resume --take-over $SET
else
  python -m riichienv.ai.train --out "$RUN" --normalization "$NORM" $SET
fi
echo "selfplay1 の終了コード：$?"

# 記録のまとめ（評価のたびの表は RUN/report.txt にも書かれる）
python -m riichienv.ai.report --run "$RUN" > "$MJ_BASE/status/report_selfplay1.txt" 2>&1
