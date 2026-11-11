#!/usr/bin/env bash
# 準備のスクリプト：Colab（のように、GPU 版の PyTorch が最初から入っている場所）で、本体（Rust）を使えるようにする。
#
#     bash colab/setup.sh        # リポジトリ（コード一式を展開した場所）の中で。どこから呼んでもよい
#
# - Rust（rustup、minimal）と maturin を入れる。
# - `maturin build --release` で wheel を作って、pip で入れる（最適化なしの本体は約10倍遅い）。
# - その場所にある PyTorch（Colab なら GPU 版）は入れ直さない。pyproject の Linux 向けの設定は CPU 版の PyTorch を
#   入れるので、`uv sync` は使わない。要るのは、numpy・psutil・pyyaml・pygments だけ（すでに入っているものは上げない）。
# - 済んでいれば飛ばす（印のファイル .mj_setup_done。コード一式を新しく展開すると印は消えるので、作り直す）。
# - 最後に、`import riichienv.ai.train` ができること、GPU の種類、PyTorch の版を表示する。
#
# 環境変数：PYTHON（使う python。既定 python3）

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python3}"
MARK=".mj_setup_done"

report() {
  "$PY" - <<'EOF'
import torch
from riichienv.ai import memory
import riichienv.ai.train  # noqa: F401  （import できることの確かめ）

kind = memory.gpu_kind()
print("import riichienv.ai.train：できた")
print(f"GPU の種類：{kind or 'なし（CPU だけ）'}", end="")
if kind == "cuda":
    print(f"（{torch.cuda.get_device_name(0)}、CUDA {torch.version.cuda}）")
else:
    print()
print(f"PyTorch：{torch.__version__}")
EOF
}

if [ -f "$MARK" ] && "$PY" -c "import riichienv.ai.train" >/dev/null 2>&1; then
  echo "準備は済んでいるので飛ばす（$MARK）"
  report
  exit 0
fi

# --- Rust ---
export PATH="$HOME/.cargo/bin:$PATH"
if ! command -v rustup >/dev/null 2>&1; then
  echo "Rust（rustup）を入れる"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain none
  export PATH="$HOME/.cargo/bin:$PATH"
fi
# rust-toolchain.toml の版を、minimal で入れる（その指定の追加の部品や wasm の対象は、本体の作成に要らない）
CHANNEL="$(sed -n 's/^channel *= *"\(.*\)"/\1/p' rust-toolchain.toml 2>/dev/null | head -n1)"
CHANNEL="${CHANNEL:-stable}"
rustup toolchain install "$CHANNEL" --profile minimal
export RUSTUP_TOOLCHAIN="$CHANNEL"
cargo --version

# --- Python の部品（PyTorch は入れ直さない） ---
# --upgrade は付けない：すでに入っているもの（Colab の numpy など）は上げず、足りないとき（なし・下限未満）だけ入れる。
# numpy を上げると、最初から入っている別の部品（numba など）との食い違いの警告が出る（2026-11-11 改訂）。
"$PY" -m pip install -q "maturin>=1.9.4,<2.0" numpy "psutil>=5.9" "pyyaml>=6.0.3" "pygments>=2.20.0"

# --- 本体 ---
rm -rf dist
maturin build --release --interpreter "$(command -v "$PY")" -o dist
"$PY" -m pip install -q --force-reinstall --no-deps dist/*.whl

touch "$MARK"
echo "準備ができた"
report
