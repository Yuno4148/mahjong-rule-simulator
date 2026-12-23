#!/usr/bin/env bash
# Colab で走らせる、ザンルールの対局の進め方の、時間の内訳の計測（colab/measure_zan.py）。
# ノートブック colab/ai_colab_zan.ipynb で、最後のセルの前に、環境変数 MJ_JOB にこのファイルを指定して走らせる：
#   os.environ["MJ_JOB"] = os.path.join(MJ_REPO, "colab", "job_zan_measure.sh")
#
# 学習のフォルダ MJ_BASE/runs/zan1 は、設定と重みを読むだけで、何も書かない。
# 結果は MJ_BASE/status/zan_measure.json、画面の出力の記録は MJ_BASE/status/zan_measure.log。

trap 'exit 130' INT TERM
cd "$MJ_REPO"

python colab/measure_zan.py --run "$MJ_BASE/runs/zan1" --out "$MJ_BASE/status/zan_measure.json" \
  2>&1 | tee -a "$MJ_BASE/status/zan_measure.log"
CODE="${PIPESTATUS[0]}"
echo "計測の終了コード：$CODE"
exit "$CODE"
