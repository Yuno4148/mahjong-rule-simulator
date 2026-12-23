#!/usr/bin/env bash
# 準備のスクリプト：Colab（のように、GPU 版の PyTorch が最初から入っている場所）で、本体（Rust）を使えるようにする。
#
#     bash colab/setup.sh        # リポジトリ（git で取った場所）の中で。どこから呼んでもよい
#
# - Rust（rustup、minimal）と maturin を入れる。
# - `maturin build --release` で wheel を作り、その中の本体（.so）を src/riichienv に置く（最適化なしの本体は約10倍遅い）。
#   Python 側は src をそのまま使う（.pth）ので、Python 側だけの更新は、作り直さなくても効く。
# - その場所にある PyTorch（Colab なら GPU 版）は入れ直さない。pyproject の Linux 向けの設定は CPU 版の PyTorch を
#   入れるので、`uv sync` は使わない。要るのは、numpy・psutil・pyyaml・pygments・boto3（同期）だけ（すでに入っているものは上げない）。
# - Rust 側（riichienv-core・riichienv-python・Cargo.toml・Cargo.lock）の中身を表す番号を、印のファイル .mj_setup_done に書く。
#   番号が同じで、import もできるなら飛ばす。Rust 側が変わったときだけ、作り直す（Python 側だけの更新では、作り直さない）。
# - 最後に、`import riichienv.zan_ai.train` ができること、GPU の種類、PyTorch の版を表示する。
#
# 環境変数：PYTHON（使う python。既定 python3）

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${PYTHON:-python3}"
MARK=".mj_setup_done"

# Rust 側の中身を表す番号（ファイルの中身から。作業ツリーの未コミットの変更も入る）
rust_stamp() {
  find riichienv-core riichienv-python Cargo.toml Cargo.lock -type f -not -path '*/target/*' -print0 \
    | sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1
}
STAMP="$(rust_stamp)"

report() {
  "$PY" - <<'EOF'
import torch
from riichienv.ai import memory
import riichienv.zan_ai.train  # noqa: F401  （import できることの確かめ）

kind = memory.gpu_kind()
print("import riichienv.zan_ai.train：できた")
print(f"GPU の種類：{kind or 'なし（CPU だけ）'}", end="")
if kind == "cuda":
    print(f"（{torch.cuda.get_device_name(0)}、CUDA {torch.version.cuda}）")
else:
    print()
print(f"PyTorch：{torch.__version__}")
EOF
}

if [ -f "$MARK" ] && [ "$(cat "$MARK")" = "$STAMP" ] && "$PY" -c "import riichienv.zan_ai.train, boto3" >/dev/null 2>&1; then
  echo "準備は済んでいるので飛ばす（Rust 側は変わっていない。$MARK）"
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
"$PY" -m pip install -q "maturin>=1.9.4,<2.0" numpy "psutil>=5.9" "pyyaml>=6.0.3" "pygments>=2.20.0" "boto3>=1.35"

# --- 本体 ---
rm -rf dist
maturin build --release --interpreter "$(command -v "$PY")" -o dist
# Python 側（src/riichienv）は git で取った場所のものをそのまま使う（Python 側だけの更新で作り直さないため）。
# wheel から本体（.so）だけを src/riichienv に取り出し、wheel は入れず、src を .pth で python の道筋に足す。
"$PY" -m pip uninstall -y -q mahjong-rule-simulator riichienv >/dev/null 2>&1 || true
"$PY" - <<'EOF'
import glob
import os
import site
import zipfile

whl = glob.glob("dist/*.whl")[0]
with zipfile.ZipFile(whl) as z:
    for name in z.namelist():
        if name.startswith("riichienv/_riichienv") and name.endswith((".so", ".pyd")):
            with open(os.path.join("src", name), "wb") as f:
                f.write(z.read(name))
src = os.path.abspath("src")
with open(os.path.join(site.getsitepackages()[0], "riichienv_repo.pth"), "w", encoding="utf-8") as f:
    f.write(src + "\n")
EOF

echo "$STAMP" > "$MARK"
echo "準備ができた"
report
