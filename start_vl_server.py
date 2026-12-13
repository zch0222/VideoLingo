#!/usr/bin/env python3
"""Standalone launcher for the VideoLingo ``vl_server`` API service.

The launcher owns argument parsing, the optional admin Token, the "public bind
without a Token" safety guard, the virtual environment probe and the uvicorn
process.  ``vl_server.app.create_app`` builds the FastAPI application (health,
capabilities, tasks, chunked uploads, URL/local input, execution control and
task SSE).

Only the standard library is imported at the top level, so ``--gen-token`` and
``--version`` work before any dependency is installed.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import secrets
import socket
import sys
from pathlib import Path
from typing import Sequence

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_DATA_DIRNAME = ".vl_server_data"
REEXEC_ENV = "VL_SERVER_NO_REEXEC"


def repo_root() -> Path:
    """The checkout that contains this script (never a hard-coded absolute path)."""
    return Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Small pure helpers (unit tested without starting a server)
# ---------------------------------------------------------------------------


def is_loopback_host(host: str) -> bool:
    """True when binding ``host`` only exposes the local machine.

    ``localhost`` and every address a host name resolves to must be loopback.
    An empty host, ``0.0.0.0``, ``::``, a private/public IP or a name that
    cannot be resolved is *not* loopback (fail closed).
    """
    host = (host or "").strip()
    if not host:
        return False
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        pass
    try:
        infos = socket.getaddrinfo(host, None)
    except (OSError, UnicodeError):
        return False
    addresses = []
    for info in infos:
        sockaddr = info[4] if len(info) > 4 else None
        if not sockaddr:
            continue
        addresses.append(str(sockaddr[0]))
    if not addresses:
        return False
    for address in addresses:
        try:
            if not ipaddress.ip_address(address.split("%", 1)[0]).is_loopback:
                return False
        except ValueError:
            return False
    return True


def detect_venv_python(repo_root: Path, home: Path = Path.home()) -> Path | None:
    """Find an interpreter of ``.venv`` or ``~/.venvs/videolingo``.

    Returns ``None`` when neither exists.  The caller decides whether to
    ``os.execv`` into it; this function never starts anything.
    """
    repo_root = Path(repo_root)
    home = Path(home)
    if os.name == "nt":
        candidates = (
            repo_root / ".venv" / "Scripts" / "python.exe",
            home / ".venvs" / "videolingo" / "Scripts" / "python.exe",
        )
    else:
        candidates = (
            repo_root / ".venv" / "bin" / "python",
            home / ".venvs" / "videolingo" / "bin" / "python",
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _split_tokens(value: str | None) -> list[str]:
    if not value:
        return []
    return [part.strip() for part in value.split(",") if part.strip()]


def _dedupe(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def _warn(message: str) -> None:
    print(message, file=sys.stderr)


def _server_json_tokens(data_dir: Path) -> list[str]:
    """``auth.tokens`` of ``<data_dir>/server.json``; a missing or broken file is tolerated."""
    path = Path(data_dir) / "server.json"
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []
    except OSError as exc:
        _warn(f"⚠️ 无法读取 {path}（{type(exc).__name__}: {exc}），忽略其中的 auth.tokens。")
        return []
    try:
        data = json.loads(raw)
    except ValueError as exc:
        _warn(f"⚠️ {path} 不是合法 JSON（{type(exc).__name__}: {exc}），忽略其中的 auth.tokens。")
        return []
    auth = data.get("auth") if isinstance(data, dict) else None
    tokens = auth.get("tokens") if isinstance(auth, dict) else None
    if tokens is None:
        return []
    if isinstance(tokens, str):
        tokens = [tokens]
    if not isinstance(tokens, list):
        _warn(f"⚠️ {path} 的 auth.tokens 既不是字符串也不是列表，已忽略。")
        return []
    result: list[str] = []
    for token in tokens:
        if isinstance(token, str) and token.strip():
            result.append(token.strip())
    return result


def resolve_tokens(args: argparse.Namespace, data_dir: Path) -> list[str]:
    """Resolve Tokens: CLI > ``VL_API_TOKEN`` > ``server.json`` (empty means unset)."""
    cli = _split_tokens(getattr(args, "api_token", None))
    if cli:
        return _dedupe(cli)
    env = _split_tokens(os.environ.get("VL_API_TOKEN"))
    if env:
        return _dedupe(env)
    return _dedupe(_server_json_tokens(data_dir))


def security_guard(
    host: str,
    tokens: Sequence[str],
    allow_insecure_no_auth: bool = False,
    *,
    data_dir: Path | None = None,
    verbose: bool = False,
) -> int | None:
    """Refuse a non-loopback bind without Tokens unless explicitly allowed.

    Returns an exit code when the server must not start, ``None`` when it may.
    """
    if tokens:
        return None
    if is_loopback_host(host):
        if verbose:
            _warn("未配置 API Token；仅监听回环地址，按协议 §1.4 允许。")
        return None
    if allow_insecure_no_auth:
        _warn(
            "⚠️ 警告：未配置任何 API Token，却通过 --allow-insecure-no-auth 允许监听非回环地址 "
            f"{host!r}。管理接口（配置、任务产物、外部服务调用）将对能访问该地址的所有人开放，"
            "请只在完全可信的网络中使用。"
        )
        return None
    server_json = (Path(data_dir) if data_dir is not None else repo_root() / DEFAULT_DATA_DIRNAME) / "server.json"
    _warn(
        "安全护栏：未配置任何 API Token，却要监听非回环地址 "
        f"{host!r}。\n"
        "VideoLingo 的 Token 是单租户管理员凭据：持有者可以修改配置、下载任务产物并触发外部服务。\n"
        "因此默认拒绝启动。请任选一种方式：\n"
        "  1. 生成高熵 Token：python start_vl_server.py --gen-token\n"
        f"     然后启动：python start_vl_server.py --host {host} --api-token <TOKEN>\n"
        f"     或写入 {server_json}：{{\"auth\": {{\"tokens\": [\"<TOKEN>\"]}}}}\n"
        "  2. 只在完全可信的网络中，明确追加 --allow-insecure-no-auth 以承担裸奔风险。\n"
        "（也可以改用 --host 127.0.0.1 只监听本机。）"
    )
    return 2


def _reexec_in_venv(root: Path, verbose: bool = False, argv: Sequence[str] | None = None) -> None:
    """Re-exec with ``.venv`` / ``~/.venvs/videolingo`` when running on the system Python."""
    if os.environ.get(REEXEC_ENV) == "1":
        return
    if sys.prefix != sys.base_prefix:  # already inside a virtual environment
        return
    target = detect_venv_python(root)
    if target is None:
        return
    # No "target resolves to the current interpreter" short-cut: the venv
    # interpreter (``.venv/bin/python``) is usually a symlink to the base
    # interpreter that started this process, but the current process did not
    # load the venv site-packages, so the re-exec is still required.
    os.environ[REEXEC_ENV] = "1"  # never recurse if the target turns out unusable
    if verbose:
        _warn(f"复用虚拟环境解释器：{target}")
    script_args = list(sys.argv[1:] if argv is None else argv)
    try:
        os.execv(str(target), [str(target), str(Path(__file__).resolve()), *script_args])
    except OSError as exc:
        _warn(f"⚠️ 无法复用虚拟环境解释器 {target}（{type(exc).__name__}: {exc}），继续使用当前解释器。")


def _install_hint(root: Path) -> str:
    python = root / ".venv" / "bin" / "python"
    if os.name == "nt":
        python = root / ".venv" / "Scripts" / "python.exe"
    return (
        "依赖安装命令（在独立环境中执行）：\n"
        f"  {python} -m pip install fastapi uvicorn pydantic\n"
        f"  或 uv pip install --python {python} fastapi uvicorn pydantic"
    )


def _print_missing_app_help(exc: BaseException, root: Path) -> None:
    _warn(
        "VideoLingo API 服务不可用：无法导入 vl_server.app。\n"
        "请确认在 VideoLingo 仓库根目录运行，且 vl_server 包完整。\n"
        f"{_install_hint(root)}\n"
        f"错误详情：{type(exc).__name__}: {exc}"
    )


def _print_dependency_help(exc: BaseException, root: Path) -> None:
    _warn(
        f"无法导入 vl_server.app：缺少依赖 {getattr(exc, 'name', None) or '未知模块'}。\n"
        f"{_install_hint(root)}\n"
        f"错误详情：{type(exc).__name__}: {exc}"
    )


def _is_missing_app(exc: BaseException) -> bool:
    """True when the failure is the T0-1 skeleton (app module absent), not a missing dependency."""
    missing = getattr(exc, "name", None)
    if missing is None:
        return True  # e.g. cannot import name 'create_app' from 'vl_server.app'
    return str(missing) == "vl_server.app" or str(missing).startswith("vl_server.app.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="start_vl_server.py",
        description="VideoLingo 独立 HTTP 服务启动器",
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"监听地址（默认 {DEFAULT_HOST}）")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"监听端口（默认 {DEFAULT_PORT}）")
    parser.add_argument("--api-token", default=None, help="管理员 Token，多个用逗号分隔")
    parser.add_argument(
        "--data-dir",
        default=None,
        help=f"服务数据目录（默认 <repo>/{DEFAULT_DATA_DIRNAME}）",
    )
    parser.add_argument("--gen-token", action="store_true", help="生成 256-bit URL-safe Token 后退出")
    parser.add_argument(
        "--allow-insecure-no-auth",
        action="store_true",
        help="显式允许非回环监听且不配置 Token（不推荐）",
    )
    parser.add_argument("--version", action="store_true", help="打印版本后退出")
    parser.add_argument("--public-mode", action="store_true", help="显式声明公网部署模式")
    parser.add_argument("--egress-proxy", default=None, help="受控出站代理 URL（公网 URL 下载必需）")
    parser.add_argument(
        "--enable-url-download",
        action="store_true",
        help="请求启用 URL 下载（公网仍需 egress 验证）",
    )
    parser.add_argument(
        "--disable-url-download",
        action="store_true",
        help="显式关闭 URL 下载（优先于 --enable-url-download）",
    )
    parser.add_argument(
        "--allow-server-local-paths",
        action="store_true",
        help="允许服务端读取本地路径（公网/鉴权模式默认禁用）",
    )
    parser.add_argument("--allow-private-urls", action="store_true", help="允许 URL 访问私网/回环地址")
    parser.add_argument(
        "--trusted-proxies",
        default=None,
        help="可信反代 IP/CIDR，多个用逗号分隔；仅这些对端可解析 X-Forwarded-For",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="输出更多启动诊断")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.gen_token:
        # 32 random bytes -> 43 URL-safe characters, no dependency needed.
        print(secrets.token_urlsafe(32))
        return 0

    if args.version:
        from vl_server import API_VERSION, SERVICE_NAME, __version__

        print(f"{SERVICE_NAME} {__version__} (api_version {API_VERSION})")
        return 0

    root = repo_root()
    data_dir = Path(args.data_dir) if args.data_dir is not None else root / DEFAULT_DATA_DIRNAME
    tokens = resolve_tokens(args, data_dir)
    guard = security_guard(
        args.host,
        tokens,
        args.allow_insecure_no_auth,
        data_dir=data_dir,
        verbose=args.verbose,
    )
    if guard is not None:
        return guard

    _reexec_in_venv(root, verbose=args.verbose, argv=argv)

    try:
        # Deliberately late: the skeleton must stay importable without FastAPI.
        from vl_server.app import create_app
        from vl_server.settings import load_settings
    except (ImportError, ModuleNotFoundError) as exc:
        if _is_missing_app(exc):
            _print_missing_app_help(exc, root)
        else:
            _print_dependency_help(exc, root)
        return 3

    try:
        settings = load_settings(
            host=args.host,
            port=args.port,
            data_dir=data_dir,
            repo_root=root,
            cli_tokens=tokens,
            env={},
            allow_insecure_no_auth=args.allow_insecure_no_auth,
            public_mode=True if args.public_mode else None,
            allow_server_local_paths=True if args.allow_server_local_paths else None,
            allow_private_urls=args.allow_private_urls,
            url_download_requested=(
                False
                if args.disable_url_download
                else (True if args.enable_url_download else None)
            ),
            egress_proxy_url=args.egress_proxy,
            trusted_proxies=args.trusted_proxies,
        )
    except ValueError as exc:
        _warn(f"配置错误：{exc}")
        return 2

    try:
        import uvicorn
    except ImportError as exc:
        _warn(
            "缺少 uvicorn，无法启动服务。\n"
            f"{_install_hint(root)}\n"
            f"错误详情：{type(exc).__name__}: {exc}"
        )
        return 3

    app = create_app(settings=settings)
    uvicorn.run(
        app,
        host=settings.host,
        port=settings.port,
        proxy_headers=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
