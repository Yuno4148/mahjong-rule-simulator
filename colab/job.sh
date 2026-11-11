#!/usr/bin/env bash
# 走らせるコマンド（司令役が書いて、ブランチ claude/ai-phase1-wip に push する。コマンドは手順書 docs/ai_runbook.md と同じ）。
# ノートブックが、git で取ったこのファイルを走らせ、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（git で取ったコード一式）を渡す。
#
# 2026-11-11 その2（コード ecab7d9。学習の相手は自分と同じモデル）：
#   試し回し selfplay2。selfplay1 で、更新の打ち切りが出始め、リーチの迷い（エントロピー）が 0.05 を下回ったので、
#   設計メモの「学習のデータ」「警報と対応」の決まりどおり、1回の更新のデータを 16,384 判断に、
#   迷いを残す項の重みを 0.02 に上げて、最初からやり直す。同時に128局、3時間で止めて保存する。

echo "job：selfplay2（batch_decisions 16384、ent_coef 0.02）"
cd "$MJ_REPO"
NORM="$MJ_REPO/docs/ai_handover/logs/stage1_run1/normalization.json"
STATUS="$MJ_BASE/status"

# 前の試し回し（selfplay1）の学習が残っていれば止める（セルの停止ボタンでは、裏の学習が残ることがあるため）
pkill -f "runs/selfplay1" && echo "selfplay1 の学習を止めた" && sleep 5

RUN="$MJ_BASE/runs/selfplay2"
SET="--time-limit 10800 --n-envs 128 --batch-decisions 16384 --ent-coef 0.02"
# 切れて押し直したときは、前の Colab はもう止まっているので、使用中の印を外して続ける（--take-over）。
if [ -f "$RUN/checkpoint.pt" ]; then
  python -m riichienv.ai.train --out "$RUN" --resume --take-over $SET
else
  python -m riichienv.ai.train --out "$RUN" --normalization "$NORM" $SET
fi
echo "selfplay2 の終了コード：$?"

# 記録のまとめ（評価のたびの表は RUN/report.txt にも書かれる）
python -m riichienv.ai.report --run "$RUN" > "$STATUS/report_selfplay2.txt" 2>&1
