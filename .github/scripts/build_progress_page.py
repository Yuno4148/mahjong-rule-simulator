"""正本 src/riichienv/zan_ai/progress.html から GitHub Pages 用ページを生成する。

データ取得部分（Claude MCP 経由の Google ドライブ読み取り）だけを、
同一オリジンの eval.jsonl を fetch する形に差し替える。
eval.jsonl 自体は生成時に、このリポジトリの progress-data ブランチから取得して
_site に同梱する。そこへ送るのは、学習を回している端末の
src/riichienv/zan_ai/progress_upload.py（学習とは別のプロセス）。
画面のレイアウト・計算は正本のまま。
"""
import pathlib
import re
import sys
import urllib.request

EVAL_URL = "https://raw.githubusercontent.com/Yuno4148/mahjong-rule-simulator/progress-data/eval.jsonl"

REPLACEMENT = """async function read() {
  try {
    const res = await fetch("eval.jsonl?t=" + Date.now(), { cache: "no-store" });
    if (!res.ok) throw new Error("HTTP " + res.status);
    show({ content: [{ text: await res.text() }] });
  } catch (error) { fail(error); }
}

async function start() {
  await read();
  setInterval(read, REREAD);
}
start();"""


def main() -> None:
    src = pathlib.Path("src/riichienv/zan_ai/progress.html").read_text(encoding="utf-8")
    out, n = re.subn(
        r"async function read\(\) \{.*?^start\(\);",
        REPLACEMENT,
        src,
        count=1,
        flags=re.S | re.M,
    )
    if n != 1:
        sys.exit("progress.html のデータ取得部分が見つかりませんでした")
    site = pathlib.Path("_site")
    site.mkdir(exist_ok=True)
    (site / "index.html").write_text(out, encoding="utf-8")
    with urllib.request.urlopen(EVAL_URL, timeout=60) as res:
        data = res.read()
    (site / "eval.jsonl").write_bytes(data)
    print("built _site/index.html", len(out), "eval.jsonl", len(data))


if __name__ == "__main__":
    main()
