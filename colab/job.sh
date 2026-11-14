#!/usr/bin/env bash
# Colab で走らせるコマンド（司令役が書く。コマンドは手順書 docs/ai_runbook.md と同じ）。
# ノートブックが、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（取ったコード）を渡す。
#
# 今の中身：本番のモデル（再設計）の、監査の後の直し（2026-11-14）を入れた短い試し回し（trial5）。
#   trial4 は、PPO で GPU のメモリが足りずに止まった。ミニバッチを小分けに通す直し（学習の中身は同じ）を入れ、
#   新しいフォルダで最初から作る。
#   1. 最初の牌譜（entall_e03 で東風戦 40・半荘戦 40）→ 局の分析モデル → 読みのモデル（役・降りの正解、
#      高い手が要る局の始まりの一覧も作る）。
#   2. 学習を始める前の評価 → 更新を4回（1回64卓。東風戦と半荘戦が半々。同時に64卓）。更新3回の所で、
#      評価と読みのモデルの作り直しが1回ずつ入る。
#   見るもの：方策の動き（kl_end・stopped_at・policy_steps）、決定の迷い（ent_goal・ent_tol・ent_floor）、
#   押し引きの決定と行動の食い違い（fold_unsafe・tol0_unsafe）、各段の時間、GPU・メモリの負荷。
#   結果は MJ_BASE/runs/trial5/cycle_log.jsonl（1行ずつ）、MJ_BASE/runs/trial5/report.txt（評価の比べる表）、
#   MJ_BASE/status/cycle_trial5.log。
# 切れて押し直したときは、続きから回る。停止ボタン（Ctrl-C）で止めたときは、このスクリプトも止まる。

trap 'exit 130' INT TERM
cd "$MJ_REPO"

cycle() {  # cycle <フォルダの名前> <更新の回数（合計）> [設定 --名前 値 ...]
  local NAME="$1" UPDATES="$2"
  shift 2
  # 読みのデータ（数GB）は、ドライブではなく Colab の手元のディスクに置く（切れたら、次の作り直しで作り直す）
  export MJ_READS_DIR="/content/reads_$NAME"
  python -m riichienv.ai.cycle --run "$MJ_BASE/runs/$NAME" --updates "$UPDATES" \
    --stage1 "$MJ_BASE/runs/entall_e03/checkpoint.pt" --take-over "$@" 2>&1 | tee -a "$MJ_BASE/status/cycle_$NAME.log"
  echo "$NAME の終了コード：${PIPESTATUS[0]}"
}

TRIAL=(--boot-east 40 --boot-half 40 --learn-eval-every 3 --learn-eval-games 32 --cycle-rebuild-every 3
       --cycle-record-games 32 --reads-recent-games 80 --cycle-value-warmup-max 1)
cycle trial5 4 "${TRIAL[@]}" --learn-games 64 --n-envs 64

# 本番（試し回しの結果を見て、量を決めてから戻す）：
# cycle redesign1 300 --boot-east 1000 --boot-half 1000 --n-envs 64
