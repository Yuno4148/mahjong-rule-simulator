"""正本 src/riichienv/zan_ai/progress.html から GitHub Pages 用ページを生成する。

データ取得部分（Claude MCP 経由の Google ドライブ読み取り）だけを、
リンク閲覧可の eval.jsonl をブラウザから直接 fetch する形に差し替える。
画面のレイアウト・計算は正本のまま。
"""
import pathlib
import re
import sys

REPLACEMENT = """async function read() {
  try {
    const res = await fetch(
      "https://drive.usercontent.google.com/download?id=" + SOURCE.file +
      "&export=download&t=" + Date.now(), { cache: "no-store" });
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
    pathlib.Path("_site").mkdir(exist_ok=True)
    pathlib.Path("_site/index.html").write_text(out, encoding="utf-8")
    print("built _site/index.html", len(out))


if __name__ == "__main__":
    main()
