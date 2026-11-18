"""学習のフォルダ（RUN）の同期。Google ドライブを使わずに、S3 の形の置き場（Cloudflare R2 など）と RUN をそろえる。

Mac でも Colab でも同じ置き場を使えば、どちらの端末でも同じ学習の続きを回せる（片方を止めて、もう片方で始める）。

    python -m riichienv.ai.sync pull --run RUN     # 置き場 → RUN
    python -m riichienv.ai.sync push --run RUN     # RUN → 置き場
    python -m riichienv.ai.sync status --run RUN   # 違うファイルを並べるだけ（何も動かさない）

学習（cycle）に `--sync` を付けると、始める前に pull し、更新のたびと終わったときに push する。

置き場：`s3://<MJ_SYNC_BUCKET>/<MJ_SYNC_PREFIX>/<RUN のフォルダ名>/...`（MJ_SYNC_PREFIX の既定は runs）。
設定は環境変数から読む。環境変数になければ、設定のファイル（`MJ_SYNC_ENV_FILE`、既定 ~/.config/mahjong-ai/sync.env。
`名前=値` の行）から読む。鍵はコードにもリポジトリにも書かない。

- MJ_SYNC_ENDPOINT：置き場の URL（R2 なら https://<アカウントのID>.r2.cloudflarestorage.com）
- MJ_SYNC_BUCKET：バケットの名前
- MJ_SYNC_ACCESS_KEY_ID・MJ_SYNC_SECRET_ACCESS_KEY：アクセスキー
- MJ_SYNC_PREFIX：バケットの中の場所（既定 runs）

決まりごと：
- 最後にそろえたときの各ファイルの状態（大きさ・更新時刻・置き場の ETag）を RUN/.sync_state.json に残す。
- push：変わったファイルだけを上げる。RUN にないファイルは置き場から消す（世代の整理などを置き場にも映す）。
  ただし、最後にそろえた後で置き場のほうが変わっていたら（別の端末が書いた）、何もせずに止める（`SyncConflictError`）。
  古い RUN で新しい置き場を上書きしないため。分かったうえで上書きするときだけ `--force`。
- pull：置き場で変わったファイルだけを取ってくる。前にそろえたのに置き場から消えたファイルは、RUN からも消す
  （RUN で書き換えていたものは消さない）。それ以外の RUN のファイルには触らない。
- 使用中の印（lock.json）も同期する。別の端末で回している学習の印が pull で届くので、lock.py の決まりで止まる。
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
from dataclasses import dataclass

STATE_NAME = ".sync_state.json"
DEFAULT_ENV_FILE = os.path.join("~", ".config", "mahjong-ai", "sync.env")
ENV_KEYS = ("MJ_SYNC_ENDPOINT", "MJ_SYNC_BUCKET", "MJ_SYNC_ACCESS_KEY_ID", "MJ_SYNC_SECRET_ACCESS_KEY")


class SyncConflictError(RuntimeError):
    """最後にそろえた後で、置き場のほうが変わっている（別の端末が書いた）。"""


class SyncConfigError(RuntimeError):
    """置き場の設定（環境変数・設定のファイル）が足りない。"""


# --- 置き場 ---


class S3Store:
    """S3 の形の置き場（R2 など）の、1つの学習の場所（`prefix/`）。"""

    def __init__(self, endpoint: str, bucket: str, key_id: str, secret: str, prefix: str):
        import boto3  # noqa: PLC0415  （同期するときだけ要る）
        from botocore.config import Config  # noqa: PLC0415

        self.bucket, self.prefix = bucket, prefix.strip("/") + "/"
        self.name = f"s3://{bucket}/{self.prefix}"
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=key_id,
            aws_secret_access_key=secret,
            region_name="auto",
            # R2 は、新しい boto3 が既定で付ける検査の値の一部に対応していないので、要るときだけにする
            config=Config(request_checksum_calculation="when_required", response_checksum_validation="when_required"),
        )

    def list(self) -> dict[str, str]:
        """置き場のファイル：RUN の中の場所 → ETag。"""
        out = {}
        for page in self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix):
            for obj in page.get("Contents", []):
                out[obj["Key"][len(self.prefix) :]] = obj["ETag"].strip('"')
        return out

    def upload(self, rel: str, path: str) -> str:
        with open(path, "rb") as f:
            res = self.client.put_object(Bucket=self.bucket, Key=self.prefix + rel, Body=f)
        return res["ETag"].strip('"')

    def download(self, rel: str, path: str) -> None:
        self.client.download_file(self.bucket, self.prefix + rel, path)

    def delete(self, rel: str) -> None:
        self.client.delete_object(Bucket=self.bucket, Key=self.prefix + rel)


class DirStore:
    """手元のフォルダを置き場とみなす（確かめ用）。ETag はファイルの中身の md5。"""

    def __init__(self, root: str):
        self.root, self.name = root, root

    def list(self) -> dict[str, str]:
        return {rel: _md5(os.path.join(self.root, rel)) for rel in _walk(self.root)}

    def upload(self, rel: str, path: str) -> str:
        dst = os.path.join(self.root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(path, dst)
        return _md5(dst)

    def download(self, rel: str, path: str) -> None:
        shutil.copyfile(os.path.join(self.root, rel), path)

    def delete(self, rel: str) -> None:
        os.remove(os.path.join(self.root, rel))


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_env_file(path: str) -> dict[str, str]:
    """`名前=値` の行（`#` で始まる行と空の行は飛ばす。`export ` と値の引用符は外す）。なければ空。"""
    out: dict[str, str] = {}
    try:
        with open(os.path.expanduser(path), encoding="utf-8") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        return out
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        out[name.strip()] = value.strip().strip("'\"")
    return out


def settings(environ=None) -> dict[str, str]:
    """環境変数（優先）と設定のファイルを合わせた、置き場の設定。"""
    environ = os.environ if environ is None else environ
    merged = read_env_file(environ.get("MJ_SYNC_ENV_FILE", DEFAULT_ENV_FILE))
    merged.update({k: v for k, v in environ.items() if k.startswith("MJ_SYNC_") and v})
    return merged


def store_for(run: str, environ=None) -> S3Store:
    """設定から、この学習（RUN のフォルダ名）の置き場を作る。"""
    s = settings(environ)
    missing = [k for k in ENV_KEYS if not s.get(k)]
    if missing:
        where = s.get("MJ_SYNC_ENV_FILE", DEFAULT_ENV_FILE)
        raise SyncConfigError(f"置き場の設定が足りない：{', '.join(missing)}（環境変数か {where} に書く）")
    name = os.path.basename(os.path.normpath(run))
    prefix = f"{s.get('MJ_SYNC_PREFIX', 'runs').strip('/')}/{name}"
    return S3Store(
        s["MJ_SYNC_ENDPOINT"], s["MJ_SYNC_BUCKET"], s["MJ_SYNC_ACCESS_KEY_ID"], s["MJ_SYNC_SECRET_ACCESS_KEY"], prefix
    )


# --- RUN の側 ---


def _skip(rel: str) -> bool:
    base = os.path.basename(rel)
    return base == STATE_NAME or base.endswith(".tmp") or base == ".DS_Store"


def _walk(root: str) -> list[str]:
    out = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            rel = os.path.relpath(os.path.join(dirpath, name), root).replace(os.sep, "/")
            if not _skip(rel):
                out.append(rel)
    return sorted(out)


def _stat(path: str) -> tuple[int, int]:
    st = os.stat(path)
    return st.st_size, st.st_mtime_ns


def load_state(run: str) -> dict[str, dict]:
    try:
        with open(os.path.join(run, STATE_NAME), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(run: str, state: dict[str, dict]) -> None:
    path = os.path.join(run, STATE_NAME)
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=0, sort_keys=True)
    os.replace(path + ".tmp", path)


def _same_local(state: dict, rel: str, path: str) -> bool:
    """RUN のファイルが、最後にそろえたときのままか。"""
    s = state.get(rel)
    return s is not None and os.path.exists(path) and list(_stat(path)) == [s["size"], s["mtime_ns"]]


@dataclass
class Plan:
    """そろえるときに動かすファイル。"""

    up: list[str]
    down: list[str]
    delete_remote: list[str]
    delete_local: list[str]
    conflicts: list[str]  # 最後にそろえた後で、置き場のほうが変わった（push を止める理由）
    remote: dict[str, str]  # 置き場のファイル → ETag


def plan(run: str, store) -> Plan:
    remote, state = store.list(), load_state(run)
    local = _walk(run) if os.path.isdir(run) else []
    paths = {rel: os.path.join(run, rel) for rel in local}
    conflicts = sorted(rel for rel, etag in remote.items() if state.get(rel, {}).get("etag") != etag)
    up = [rel for rel in local if not (rel in remote and _same_local(state, rel, paths[rel]))]
    down = [rel for rel in conflicts if not _skip(rel)]
    delete_remote = sorted(set(remote) - set(local))
    # 前にそろえたのに置き場から消えた（別の端末が消した）。RUN で書き換えていなければ、RUN からも消す
    delete_local = [rel for rel in local if rel in state and rel not in remote and _same_local(state, rel, paths[rel])]
    return Plan(up, down, delete_remote, delete_local, conflicts, remote)


def push(run: str, store, force: bool = False, log=print) -> Plan:
    """RUN → 置き場。置き場のほうが変わっていたら、`force` でなければ何もせずに `SyncConflictError`。"""
    p = plan(run, store)
    if p.conflicts and not force:
        shown = ", ".join(p.conflicts[:5]) + (" …" if len(p.conflicts) > 5 else "")
        raise SyncConflictError(
            f"最後にそろえた後で、置き場（{store.name}）のほうが変わっている：{shown}。"
            "別の端末が書いている。先に pull する（分かったうえで上書きするときだけ --force）"
        )
    state = load_state(run)
    for rel in p.up:
        path = os.path.join(run, rel)
        size, mtime = _stat(path)
        etag = store.upload(rel, path)
        state[rel] = {"size": size, "mtime_ns": mtime, "etag": etag}
    for rel in p.delete_remote:
        store.delete(rel)
        state.pop(rel, None)
    for rel in [r for r in state if not os.path.exists(os.path.join(run, r))]:
        state.pop(rel)
    save_state(run, state)
    if p.up or p.delete_remote:
        log(f"同期（push）：上げた {len(p.up)}、置き場から消した {len(p.delete_remote)}（{store.name}）")
    return p


def pull(run: str, store, log=print) -> Plan:
    """置き場 → RUN。置き場で変わったものを取ってきて、置き場から消えたものを RUN からも消す。"""
    os.makedirs(run, exist_ok=True)
    p = plan(run, store)
    state = load_state(run)
    for rel in p.down:
        path = os.path.join(run, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        store.download(rel, path + ".tmp")
        os.replace(path + ".tmp", path)
        size, mtime = _stat(path)
        state[rel] = {"size": size, "mtime_ns": mtime, "etag": p.remote[rel]}
    for rel in p.delete_local:
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(run, rel))
        state.pop(rel, None)
    save_state(run, state)
    if p.down or p.delete_local:
        log(f"同期（pull）：取ってきた {len(p.down)}、RUN から消した {len(p.delete_local)}（{store.name}）")
    return p


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["push", "pull", "status"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--force", action="store_true", help="push で、置き場のほうが変わっていても上書きする")
    args = parser.parse_args(argv)
    try:
        store = store_for(args.run)
        if args.action == "push":
            push(args.run, store, force=args.force)
        elif args.action == "pull":
            pull(args.run, store)
        else:
            p = plan(args.run, store)
            print(f"置き場：{store.name}")
            for title, items in [
                ("上げる", p.up),
                ("置き場のほうが新しい（pull で取ってくる）", p.down),
                ("置き場から消す", p.delete_remote),
                ("RUN から消す", p.delete_local),
            ]:
                print(f"{title}：{len(items)}")
                for rel in items[:20]:
                    print(f"  {rel}")
    except (SyncConflictError, SyncConfigError) as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()
