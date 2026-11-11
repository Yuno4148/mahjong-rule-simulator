#!/usr/bin/env bash
# 走らせるコマンド（司令役が書く。コマンドは手順書 docs/ai_runbook.md と同じ）。
# ノートブックが、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（展開したコード一式）を渡す。
#
# 2026-11-11（コード dbd4d3d）：
#   (1) 計算する場所の確かめ（済んでいれば飛ばす）
#   (2) 試し回し：段階1、既定の設定、3時間で止めて保存する。保存があれば続きから
#   (3) 記録のまとめ

cd "$MJ_REPO"
NORM="$MJ_REPO/docs/ai_handover/logs/stage1_run1/normalization.json"

# (1) 計算する場所の確かめ
CHK="$MJ_BASE/runs/check_device"
if [ ! -f "$CHK/check_device.json" ]; then
  mkdir -p "$CHK" && cp "$NORM" "$CHK/normalization.json"
  python -m riichienv.ai.check_device --run "$CHK"
  echo "check_device の終了コード：$?"
fi

# (2) 試し回し
RUN="$MJ_BASE/runs/trial1"
if [ -f "$RUN/checkpoint.pt" ]; then
  python -m riichienv.ai.train --out "$RUN" --resume --time-limit 10800
else
  python -m riichienv.ai.train --out "$RUN" --normalization "$NORM" --time-limit 10800
fi
echo "train の終了コード：$?"

# (3) 記録のまとめ
python -m riichienv.ai.report --run "$RUN" | tee "$MJ_BASE/status/report_trial1.txt"
