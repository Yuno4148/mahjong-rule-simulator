# 実装担当への指示：試行錯誤を増やす直し（対局AI）

## 目的
- 自分と打つ学習で、少ないデータに引っ張られて手の選び方が早く決まり切り、伸びが止まった。
- 利用者の方針「もっと試行錯誤させろ。限定するな」と、監査役の判断に従って直す。
- 設計メモ（Claude Docs、版164）の「試行錯誤を増やす直し」「打ち切り」「評価の中身」のとおり。

## 作業場所と決まり
- 作業場所：/home/user/mahjong-rule-simulator/.claude/worktrees/agent-ace7adc99abf9757d。新しい作業ツリーは作らない。
- 最初に `git fetch origin claude/ai-phase1-wip && git reset --hard FETCH_HEAD` で、作業用のブランチの最新（944cc35）にそろえる（引き継ぎの資料の更新が載っている。未コミットの変更はない）。
- 本体は作り直さない。`uv sync`・`maturin develop` は打たない。コマンドは `uv run --extra ai --no-sync ...`。
- 学習は回さない。テストは、直した所に関係するファイルだけを走らせる（test_ai_ppo 相当・report・evaluate のテスト）。全体は走らせない。
- **行数の上限**：ソース（src/riichienv/ai）の増えは正味50行まで。テストの増えは正味40行まで。超えそうなら、止まって報告する。新しいファイルは作らない。
- 古いものは消して置き換える。ソースのコメントは今の姿だけを書く（取り消し線や日付の印は書かない）。
- コミット：`git -c user.name=Claude -c user.email=noreply@anthropic.com commit`。メッセージは日本語。push はしない。末尾に次の2行を付ける。
  ```
  Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_0127gtSxUBVyTZWPa8MowvZL
  ```

## 直すこと

1. **打ち切りは方策だけ**（ppo.py `ppo_update`・`minibatch_loss`）
   - ミニバッチの approx_kl が `1.5 × target_kl` を超えたら、その後の残りのミニバッチと epoch では、方策の損失とエントロピーの項を外す。価値の損失だけで、重みを動かし続ける。
   - 記録の `early_stop`・`steps`・`final_approx_kl` の意味は保つ。`steps` は方策を動かした回数。価値だけで動かした回数を、別の値で1つ記録する。
2. **エントロピーの項を、判断の種類ごとに平均してからかける**（ppo.py `minibatch_loss`）
   - 今は全判断のエントロピーを1つに平均している。これを、判断の種類（discard・call・riichi・kan・kyushu）ごとに平均し、そのミニバッチにある種類の平均をとってから `ent_coef` をかける。
   - 重みは1つ（`ent_coef`）のまま。設定は増やさない。
3. **価値の見積もりの当たり具合を記録する**（ppo.py）
   - `ppo_update` の始めに、集めた手番すべてで `1 − Var(ret − value) ÷ Var(ret)` を計算し、log.jsonl に `value_ev` として書く。
   - report の「学習中」の表に、1列足す。
4. **評価で、確率どおりに選んだときの成績も記録する**（evaluate.py）
   - 1局だけの対局の評価で、最も高い手を選ぶ今の評価に加えて、同じ山で確率どおりに選ぶ評価もする。素点の増減と和了率を、eval.jsonl に書く。
   - report の「評価」の表に、確率どおりの素点と和了率を足す。
5. **設定の既定値を変える**（config.py。設計メモの値）
   - `batch_decisions` 32768
   - `minibatch_turns` 2048
   - `target_kl` 0.01
   - `ent_coef` 0.1
   - `eval_games` 2048
   - `eval_multi_games` 0
6. **colab/job.sh を、次の中身に置き換える**（司令役が書いたもの。そのまま置く）

```bash
#!/usr/bin/env bash
# Colab で走らせるコマンド（司令役が書く。コマンドは手順書 docs/ai_runbook.md と同じ）。
# ノートブックが、MJ_BASE（マイドライブ/mahjong_ai）と MJ_REPO（取ったコード）を渡す。
#
# 今の中身：試行錯誤を増やす直しの比べ。学習の相手は自分と同じモデル、段階1、同時に128局。
#   explore_e10：エントロピーの重み 0.1（既定）。最初から、更新70回（約5万局）まで。
#   explore_e03：エントロピーの重み 0.03。最初から、更新70回まで。
# 切れて押し直したときは、保存の続きから、残りの回数だけ回す（使用中の印は外して続ける）。

cd "$MJ_REPO"
NORM="$MJ_REPO/docs/ai_handover/logs/stage1_run1/normalization.json"
TOTAL=70

run() {  # run <フォルダの名前> <エントロピーの重み>
  local RUN="$MJ_BASE/runs/$1" DONE=0
  if [ -f "$RUN/checkpoint.pt" ]; then
    DONE=$(python -c "import sys,torch;print(torch.load(sys.argv[1],weights_only=False)['state']['updates'])" "$RUN/checkpoint.pt")
  fi
  if [ "$DONE" -lt "$TOTAL" ]; then
    if [ "$DONE" -gt 0 ]; then
      python -m riichienv.ai.train --out "$RUN" --resume --take-over --n-envs 128 --ent-coef "$2" --max-updates $((TOTAL - DONE))
    else
      python -m riichienv.ai.train --out "$RUN" --normalization "$NORM" --n-envs 128 --ent-coef "$2" --max-updates "$TOTAL"
    fi
    echo "$1 の終了コード：$?"
  fi
  python -m riichienv.ai.report --run "$RUN" > "$MJ_BASE/status/report_$1.txt" 2>&1
}

run explore_e10 0.1
run explore_e03 0.03
```

7. 手順書（docs/ai_runbook.md）は、既定値の数字が書いてある所だけを直す。手順書は設計の文書なので、取り消し線と「（2026-11-11 改訂）」で直す。

## 報告（短く、すべて終わってから1回だけ。待つ間にターンを終えない）
- コミットの番号
- 直したこと（1〜7を1行ずつ）
- 行数の前後（ソース・テスト）
- 走らせたテストのファイルと結果
