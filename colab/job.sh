#!/usr/bin/env bash
# Colab で走らせるコマンド（司令役が書く。コマンドは手順書 docs/ai_runbook.md の 7.2 と同じ）。
# ノートブックが、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（取ったコード）を渡す。
#
# 今の中身：本番のモデル（再設計）の学習（redesign1）。更新の回数に上限は置かない（止めるまで回る）。
#   学習に入るものは、このモデル自身が打った対局の結果だけ（第1段階のモデルと全ツッパの機械の牌譜は使わない）。
#   1. まだ何も学んでいないモデル自身の対局（東風戦 200・半荘戦 200。量は仮）で、最初の牌譜を作る
#      → 局の分析モデル → 相手の読みのモデル・手の進行の読みのモデル。
#   2. 学習を始める前の評価 → 更新を続ける（1回64卓。東風戦と半荘戦が半々）。10回ごとに評価、50回ごとに
#      読みのモデルと局の分析モデルの作り直し（どれも設定の既定値。仮の値で、結果を見て変える）。
#   学習の対局と、牌譜を作る対局の山は、対局ごとにその場で引いた乱数で決まる（回すたびに違う山）。
#   評価の対局（全ツッパの機械3人が相手）だけ、学習の前後を比べるために、決まった山で打つ。
#   Mac のためのメモリの上限（5GB で自分から止まる）は、Colab では外す（--max-memory-gb 0）。
#   結果は MJ_BASE/runs/redesign1/cycle_log.jsonl（1行ずつ）、MJ_BASE/runs/redesign1/report.txt（評価の比べる表）、
#   MJ_BASE/status/cycle_redesign1.log。
# 切れて押し直したときは、続きから回る。停止ボタン（Ctrl-C）で止めたときは、このスクリプトも止まる。

trap 'exit 130' INT TERM
cd "$MJ_REPO"

cycle() {  # cycle <フォルダの名前> <更新の回数（合計）> [設定 --名前 値 ...]
  local NAME="$1" UPDATES="$2"
  shift 2
  # 読みのデータ（数GB）は、ドライブではなく Colab の手元のディスクに置く（切れたら、次の作り直しで作り直す）
  export MJ_READS_DIR="/content/reads_$NAME"
  python -m riichienv.ai.cycle --run "$MJ_BASE/runs/$NAME" --updates "$UPDATES" \
    --take-over "$@" 2>&1 | tee -a "$MJ_BASE/status/cycle_$NAME.log"
  local CODE="${PIPESTATUS[0]}"
  echo "$NAME の終了コード：$CODE"
  return "$CODE"
}

# 更新の回数は「合計がこの数になるまで」。上限を置かないので、届かない大きな数を渡す。
cycle redesign1 1000000 --boot-east 200 --boot-half 200 --max-memory-gb 0
exit $?
