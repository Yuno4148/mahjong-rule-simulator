"""学習の記録（eval.jsonl）を GitHub の専用ブランチへ送る。学習とは別のプロセスで動かす。

学習（iterate）は記録を run フォルダに書くだけで、外へ送ることはしない。
送るのはこのプログラムだけの仕事で、学習のプロセスには触れない（ファイルを読むだけ）。
進捗ページ（.github/scripts/build_progress_page.py）は、ここで送った先を読む。

    1回だけ送る:        python progress_upload.py --run ~/mahjong-runs/zan2 --repo 持ち主/リポジトリ
    定期実行に登録する:  上に --install を付ける（macOS の launchd に登録し、--every 秒ごとに送る）
    登録を外す:          python progress_upload.py --uninstall

GitHub への書き込みは gh コマンドの認証をそのまま使う。標準ライブラリだけで動き、
riichienv 本体（torch など）は読み込まない。
"""

from __future__ import annotations

import argparse
import base64
import datetime
import json
import pathlib
import plistlib
import shutil
import subprocess
import sys

FILE = "eval.jsonl"
BRANCH = "progress-data"
EVERY = 300
LABEL = "com.riichienv.progress-upload"


def _plist_path() -> pathlib.Path:
    return pathlib.Path.home() / "Library" / "LaunchAgents" / (LABEL + ".plist")


def _api(gh: str, path: str, body: dict | None = None, method: str = "GET", raw: bool = False) -> bytes | None:
    """GitHub の API を gh 経由で呼ぶ。無い（404）ときは None を返し、それ以外の失敗は例外にする。"""
    cmd = [gh, "api", "-X", method, path]
    if raw:
        cmd += ["-H", "Accept: application/vnd.github.raw"]
    if body is not None:
        cmd += ["--input", "-"]
    done = subprocess.run(
        cmd, check=False, input=None if body is None else json.dumps(body).encode(), capture_output=True
    )
    if done.returncode != 0:
        err = done.stderr.decode(errors="replace")
        if "HTTP 404" in err:
            return None
        raise RuntimeError(f"gh api {method} {path}: {err.strip()}")
    return done.stdout


def upload(run: pathlib.Path, repo: str, branch: str, gh: str) -> str:
    """run フォルダの記録が送り先と違うときだけ送る。何をしたかを1行で返す。"""
    data = (run / FILE).read_bytes()
    base = f"repos/{repo}"
    if _api(gh, f"{base}/contents/{FILE}?ref={branch}", raw=True) == data:
        return "同じ内容なので送っていません"
    head = _api(gh, f"{base}/git/ref/heads/{branch}")
    parent = json.loads(head)["object"]["sha"] if head else None
    blob = json.loads(
        _api(gh, f"{base}/git/blobs", {"content": base64.b64encode(data).decode(), "encoding": "base64"}, "POST")
    )["sha"]
    tree = json.loads(
        _api(gh, f"{base}/git/trees", {"tree": [{"path": FILE, "mode": "100644", "type": "blob", "sha": blob}]}, "POST")
    )["sha"]
    lines = data.count(b"\n")
    commit = json.loads(
        _api(
            gh,
            f"{base}/git/commits",
            {"message": f"学習の記録 {lines} 行", "tree": tree, "parents": [parent] if parent else []},
            "POST",
        )
    )["sha"]
    if parent:
        _api(gh, f"{base}/git/refs/heads/{branch}", {"sha": commit}, "PATCH")
    else:
        _api(gh, f"{base}/git/refs", {"ref": f"refs/heads/{branch}", "sha": commit}, "POST")
    return f"{lines} 行を送りました（{commit[:7]}）"


def install(run: pathlib.Path, repo: str, branch: str, gh: str, every: int) -> None:
    """launchd に登録する。ログイン中、every 秒ごとにこのファイルを1回動かす。"""
    log = str(run / "progress_upload.log")
    plist = {
        "Label": LABEL,
        "ProgramArguments": [
            sys.executable,
            "-I",
            str(pathlib.Path(__file__).resolve()),
            "--run",
            str(run),
            "--repo",
            repo,
            "--branch",
            branch,
            "--gh",
            gh,
        ],
        "StartInterval": every,
        "RunAtLoad": True,
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }
    path = _plist_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    uninstall()
    path.write_bytes(plistlib.dumps(plist))
    subprocess.run(["/bin/launchctl", "load", str(path)], check=True)
    print("登録しました:", path)


def uninstall() -> None:
    path = _plist_path()
    if path.exists():
        subprocess.run(["/bin/launchctl", "unload", str(path)], check=False)
        path.unlink()
        print("登録を外しました:", path)


def main() -> None:
    ap = argparse.ArgumentParser(description="学習の記録を GitHub の専用ブランチへ送る")
    ap.add_argument("--run", type=pathlib.Path, help="学習の run フォルダ")
    ap.add_argument("--repo", help="送り先のリポジトリ（持ち主/名前）")
    ap.add_argument("--branch", default=BRANCH, help="送り先のブランチ")
    ap.add_argument("--gh", default=shutil.which("gh"), help="gh コマンドの場所")
    ap.add_argument("--every", type=int, default=EVERY, help="定期実行の間隔（秒）")
    ap.add_argument("--install", action="store_true", help="定期実行に登録する")
    ap.add_argument("--uninstall", action="store_true", help="定期実行の登録を外す")
    args = ap.parse_args()
    if args.uninstall:
        uninstall()
        return
    if not args.run or not args.repo or not args.gh:
        ap.error("--run と --repo が要ります（gh コマンドが見つからないときは --gh も）")
    run = args.run.expanduser().resolve()
    if args.install:
        install(run, args.repo, args.branch, args.gh, args.every)
        return
    print(
        datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), upload(run, args.repo, args.branch, args.gh), flush=True
    )


if __name__ == "__main__":
    main()
