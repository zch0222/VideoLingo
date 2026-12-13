"""The only boundary between ``vl_server`` and the upstream VideoLingo core.

Design rules (enforced by ``tests/test_vl_server/test_upstream_compat.py``):

* The top level of this module imports the standard library only.  It never
  imports ``core.*`` and never reads ``config.yaml``.
* Every upstream module is imported lazily and cached by
  :func:`_upstream_module`; every upstream symbol is reached through a named
  accessor in this file, so a rename in one upstream file is fixed in one place.
* :data:`UPSTREAM_SYMBOLS` records the real upstream signatures.  The static
  verification (:func:`verify_symbols`) parses ``core/**.py`` with :mod:`ast`,
  so it runs in an environment where the heavy VideoLingo dependencies (torch,
  whisper, demucs, ...) are not installed.
* :data:`RECOVERY_SPECS` describes every real ``core.pipeline.get_steps()``
  step for the crash-recovery contract of the design document §2.4.4, and
  :func:`validate_pipeline_coverage` statically cross-checks it against the
  current ``core/pipeline.py`` literals.

Upstream facts that matter to callers:

* ``core/_1_ytdlp.py`` starts with ``from core.utils import *`` and its
  ``update_ytdlp()`` runs ``pip install --upgrade yt-dlp``.  Importing the
  module is therefore only safe on demand; importing :mod:`vl_server.compat`
  does not do it.  ``download_video_ytdlp()`` calls ``update_ytdlp()`` itself,
  so the first real download in a worker performs that network install.  The
  worker/shim layer (T1) is responsible for neutralising it; this module only
  documents it.
* ``core.pipeline.get_steps()`` returns ``(label, partial)`` pairs, not bare
  callables, and appends a ``_finish`` marker step whose labels are
  ``"Finalize subtitle outputs"`` / ``"Finalize dubbing outputs"``.  The
  coverage checker mirrors that structure, including the markers.
* The six SRTs of ``core/_6_gen_sub.py:11-21,176-190`` are required outputs of
  the split step, not optional ones: two of them are the only source of the
  dubbing lines (``core/_8_1_audio_task.py:55,58``) and two are burned into the
  video (``core/_7_sub_into_vid.py:43-45``).
* A user supplied SRT makes step 1 own three files at once
  (``core/_2_import_subtitles.py:84-106``) and step 2 never runs, so the
  recovery descriptions are per input scenario (:data:`INPUT_SCENARIOS`) and
  :func:`resolve_specs` is the only way to read them.
* ``core/pipeline.py:160-163`` only clears a stage's done marker in the first
  step of its group, and ``core/_8_1_audio_task.py:135`` returns as soon as the
  old task table exists: rerunning any step must invalidate every later step of
  both groups, which :func:`invalidation_closure` encodes.
* ``core/utils/ask_gpt.py:18,32-40,109-114`` caches answers in
  ``output/gpt_log/{log_title}.json`` before it reads ``api.model`` and rewrites
  the file non-atomically, so every LLM step declares that cache.
* ``core/_10_gen_audio.py:22,86-88`` writes ``output/audio/tmp/*_temp.wav`` and
  ``core/tts_backend/tts_main.py:35-36`` returns as soon as that file exists, so
  the temp directory is a cleanup path of the dubbing step; ``:182,277`` also
  rewrite ``tts_tasks.xlsx`` in place, which is why it is modelled as a shared
  file with a snapshot instead of a plain hashed output.
"""

from __future__ import annotations

import ast
import functools
import importlib
import inspect
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Mapping, Sequence

__all__ = [
    "CompatImportError",
    "PipelineContractError",
    "UpstreamSymbol",
    "UPSTREAM_SYMBOLS",
    "SymbolReport",
    "verify_symbols",
    "repo_root",
    "INPUT_SCENARIOS",
    "INPUT_SYMBOLS",
    "StepOutputGroup",
    "ConditionalOutputs",
    "StepVariant",
    "SharedFileRewrite",
    "CacheRule",
    "AlignmentRule",
    "StepRecoverySpec",
    "ResolvedStep",
    "RECOVERY_SPECS",
    "MAX_PLAN",
    "resolve_specs",
    "expand_required_outputs",
    "invalidation_closure",
    "downstream_done_markers",
    "RecoveryContractReport",
    "validate_recovery_contract",
    "parse_config_text",
    "StepDescriptor",
    "CoverageReport",
    "AllStagesCoverageReport",
    "validate_pipeline_coverage",
    "validate_all_stages",
    # pipeline
    "get_steps",
    "terminology_error",
    "translation_error",
    "truncated_dubbing_lines",
    "review_messages",
    # task_runner
    "task_runner_class",
    "stop_task_class",
    # decorator
    "check_file_exists",
    # config_utils
    "load_key",
    "load_key_or",
    "update_key",
    # _1_ytdlp
    "download_video_ytdlp",
    "find_media_file",
    "find_subtitle_file",
    "is_audio_only_input",
    "write_input_manifest",
    "needs_cookies",
    "sanitize_filename",
    "generated_audio_names",
    "generated_video_names",
    # _2_import_subtitles
    "read_cues",
    "add_input_subtitles",
    # sidebar_setting
    "recognition_languages",
    "fetch_model_list",
    "check_api",
    # tts_settings
    "tts_providers",
    "tts_key_paths",
    "configured_keys",
    "save_settings",
    "save_provider_key",
    # subtitle_style
    "burn_modes",
    "get_burn_mode",
    "get_subtitle_style",
    "save_subtitle_style",
    "to_ass_color",
    "to_hex_color",
    # mai_asr / fish_audio_tts / onekeycleanup
    "detect_region",
    "voice_id_of",
    "cleanup",
]


# ---------------------------------------------------------------------------
# Repository root and import errors
# ---------------------------------------------------------------------------


def repo_root() -> Path:
    """The VideoLingo checkout that contains this package, derived from ``__file__``."""
    return Path(__file__).resolve().parent.parent


class CompatImportError(RuntimeError):
    """An upstream module or symbol could not be reached.

    ``module`` names the upstream module, ``cause`` keeps the original
    exception (usually ``ImportError`` or ``AttributeError``) and ``symbol`` is
    set when only one symbol is missing.
    """

    def __init__(
        self,
        module: str,
        cause: BaseException | None = None,
        *,
        symbol: str | None = None,
        detail: str = "",
    ) -> None:
        self.module = module
        self.cause = cause
        self.symbol = symbol
        self.detail = detail
        if symbol:
            message = f"无法访问上游符号 {f'{module}.{symbol}'!r}"
        else:
            message = f"无法导入上游模块 {module!r}"
        if detail:
            message += f"：{detail}"
        if cause is not None:
            message += f"（{type(cause).__name__}: {cause}）"
        message += "。上游可能改名或删除；请集中修订 vl_server/compat.py。"
        super().__init__(message)


class PipelineContractError(RuntimeError):
    """``core/pipeline.py`` no longer matches the static recovery contract."""


# ---------------------------------------------------------------------------
# Lazy import infrastructure
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _upstream_module(module_name: str) -> ModuleType:
    """Import an upstream module once, wrapping ``ImportError`` in :class:`CompatImportError`."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:  # ModuleNotFoundError is an ImportError
        raise CompatImportError(module_name, exc) from exc


def _symbol(module_name: str, name: str) -> Any:
    """Fetch one attribute of an upstream module or raise :class:`CompatImportError`."""
    try:
        module = _upstream_module(module_name)
    except CompatImportError as exc:
        # Keep the symbol in the message even when the whole module (e.g. a
        # missing ruamel.yaml) could not be imported.
        raise CompatImportError(
            module_name,
            exc.cause,
            symbol=name,
            detail=f"模块导入失败，无法取得上游符号 `{name}`",
        ) from exc
    try:
        return getattr(module, name)
    except (AttributeError, ImportError) as exc:
        # core.utils uses a module __getattr__ that re-raises the original
        # dependency ImportError, so both exception types are "symbol missing".
        raise CompatImportError(
            module_name,
            exc,
            symbol=name,
            detail=f"上游符号 `{name}` 缺失（模块 `{module_name}` 中不存在或无法加载）",
        ) from exc


# ---------------------------------------------------------------------------
# Named upstream accessors: callers in vl_server never import core.* directly
# ---------------------------------------------------------------------------


# -- core.pipeline ----------------------------------------------------------


def get_steps(stage: str = "subtitles", dubbing: bool = False) -> list[tuple[str, Callable[[], None]]]:
    """``core.pipeline.get_steps``: a fresh plan of ``(label, partial)`` pairs."""
    return _symbol("core.pipeline", "get_steps")(stage=stage, dubbing=dubbing)


def terminology_error() -> str | None:
    """``core.pipeline.terminology_error``: what is wrong with terminology.json, or None."""
    return _symbol("core.pipeline", "terminology_error")()


def translation_error(source: Sequence[str], translation: Sequence[str]) -> str | None:
    """``core.pipeline.translation_error``: what is wrong with the edited translation Excel, or None.

    ``core/pipeline.py:82,91`` compares the freshly read ``list[str]`` with the
    argument using ``!=``, and ``["a"] != ("a",)`` even for equal content, so
    both sequences are converted to ``list`` before the upstream call.
    """
    return _symbol("core.pipeline", "translation_error")(list(source), list(translation))


def truncated_dubbing_lines() -> list[dict[str, Any]]:
    """``core.pipeline.truncated_dubbing_lines``: lines cut at the end while dubbing."""
    return _symbol("core.pipeline", "truncated_dubbing_lines")()


def review_messages() -> dict[str, str]:
    """The four review messages of ``core.pipeline`` as a plain ``dict`` copy."""
    names = (
        "REVIEW_TERMINOLOGY",
        "REVIEW_TRANSLATION",
        "INVALID_TERMINOLOGY",
        "INVALID_TRANSLATION",
    )
    return {name: _symbol("core.pipeline", name) for name in names}


# -- core.task_runner -------------------------------------------------------


def task_runner_class() -> type:
    """``core.task_runner.TaskRunner`` (the class, not an instance)."""
    return _symbol("core.task_runner", "TaskRunner")


def stop_task_class() -> type:
    """``core.task_runner.StopTask``."""
    return _symbol("core.task_runner", "StopTask")


# -- core.utils.decorator ---------------------------------------------------


def check_file_exists(file_path: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """``core.utils.decorator.check_file_exists``: the decorator itself, unchanged."""
    return _symbol("core.utils.decorator", "check_file_exists")(file_path)


# -- core.utils.config_utils ------------------------------------------------


def load_key(key: str) -> Any:
    """``core.utils.config_utils.load_key``."""
    return _symbol("core.utils.config_utils", "load_key")(key)


def load_key_or(key: str, default: Any) -> Any:
    """``core.utils.config_utils.load_key_or``."""
    return _symbol("core.utils.config_utils", "load_key_or")(key, default)


def update_key(key: str, new_value: Any, add_missing: bool = False) -> bool:
    """``core.utils.config_utils.update_key``."""
    return _symbol("core.utils.config_utils", "update_key")(key, new_value, add_missing)


# -- core._1_ytdlp ----------------------------------------------------------


def download_video_ytdlp(url: str, save_path: str = "output", resolution: str = "1080") -> None:
    """``core._1_ytdlp.download_video_ytdlp``.

    Warning: upstream calls ``update_ytdlp()`` inside, which runs
    ``pip install --upgrade yt-dlp`` and reloads ``yt_dlp``.  The T1 worker shim
    must neutralise that side effect; this task does not modify upstream.
    """
    return _symbol("core._1_ytdlp", "download_video_ytdlp")(url, save_path=save_path, resolution=resolution)


def find_media_file(save_path: str = "output") -> tuple[str, str]:
    """``core._1_ytdlp.find_media_file``: ``(path, "video" | "audio" | "subtitle")``."""
    return _symbol("core._1_ytdlp", "find_media_file")(save_path)


def find_subtitle_file(save_path: str = "output") -> str | None:
    """``core._1_ytdlp.find_subtitle_file``: the user supplied SRT, or None."""
    return _symbol("core._1_ytdlp", "find_subtitle_file")(save_path)


def is_audio_only_input(save_path: str = "output") -> bool:
    """``core._1_ytdlp.is_audio_only_input``."""
    return _symbol("core._1_ytdlp", "is_audio_only_input")(save_path)


def write_input_manifest(
    media_file: str,
    media_type: str,
    save_path: str = "output",
    subtitle_file: str | None = None,
) -> None:
    """``core._1_ytdlp.write_input_manifest`` (not atomic upstream; see §2.4.4)."""
    return _symbol("core._1_ytdlp", "write_input_manifest")(media_file, media_type, save_path, subtitle_file)


def needs_cookies(error: BaseException | str) -> bool:
    """``core._1_ytdlp.needs_cookies``."""
    return _symbol("core._1_ytdlp", "needs_cookies")(error)


def sanitize_filename(filename: str) -> str:
    """``core._1_ytdlp.sanitize_filename``."""
    return _symbol("core._1_ytdlp", "sanitize_filename")(filename)


def generated_audio_names() -> frozenset[str]:
    """A copy of ``core._1_ytdlp.GENERATED_AUDIO_NAMES``."""
    return frozenset(_symbol("core._1_ytdlp", "GENERATED_AUDIO_NAMES"))


def generated_video_names() -> frozenset[str]:
    """A copy of ``core._1_ytdlp.GENERATED_VIDEO_NAMES``."""
    return frozenset(_symbol("core._1_ytdlp", "GENERATED_VIDEO_NAMES"))


# -- core._2_import_subtitles -----------------------------------------------


def read_cues(content: bytes) -> list[tuple[float, float, str]]:
    """``core._2_import_subtitles.read_cues``: an SRT as ``(start, end, text)`` seconds."""
    return _symbol("core._2_import_subtitles", "read_cues")(content)


def add_input_subtitles(name: str, content: bytes, save_path: str = "output") -> str:
    """``core._2_import_subtitles.add_input_subtitles``: store the user SRT and manifest."""
    return _symbol("core._2_import_subtitles", "add_input_subtitles")(name, content, save_path)


# -- core.st_utils.sidebar_setting ------------------------------------------


def recognition_languages(configured: str | None = None) -> dict[str, str]:
    """``core.st_utils.sidebar_setting.recognition_languages``: label -> code."""
    return _symbol("core.st_utils.sidebar_setting", "recognition_languages")(configured)


def fetch_model_list(base_url: str, api_key: str) -> list[str]:
    """``core.st_utils.sidebar_setting._fetch_model_list`` (private upstream name)."""
    return _symbol("core.st_utils.sidebar_setting", "_fetch_model_list")(base_url, api_key)


def check_api() -> tuple[bool, str]:
    """``core.st_utils.sidebar_setting.check_api``: one real LLM request, ``(valid, error)``."""
    return _symbol("core.st_utils.sidebar_setting", "check_api")()


# -- core.st_utils.tts_settings ---------------------------------------------


def tts_providers() -> dict[str, tuple[str, ...]]:
    """A copy of ``core.st_utils.tts_settings.PROVIDERS``."""
    providers = _symbol("core.st_utils.tts_settings", "PROVIDERS")
    return {name: tuple(methods) for name, methods in providers.items()}


def tts_key_paths() -> dict[str, tuple[str, ...]]:
    """A copy of ``core.st_utils.tts_settings.KEY_PATHS``."""
    key_paths = _symbol("core.st_utils.tts_settings", "KEY_PATHS")
    return {name: tuple(paths) for name, paths in key_paths.items()}


def configured_keys(provider: str, method: str, load_key: Callable[[str], Any]) -> tuple[str, bool]:
    """``core.st_utils.tts_settings.configured_keys``.

    The upstream third parameter is itself named ``load_key``; the name is kept
    so keyword calls behave exactly as upstream (it shadows this module's own
    ``load_key`` accessor only inside this function).
    """
    return _symbol("core.st_utils.tts_settings", "configured_keys")(provider, method, load_key)


def save_settings(values: Mapping[str, Any]) -> None:
    """``core.st_utils.tts_settings.save_settings``: write ``section.key`` values."""
    return _symbol("core.st_utils.tts_settings", "save_settings")(values)


def save_provider_key(provider: str, value: str) -> None:
    """``core.st_utils.tts_settings.save_provider_key``."""
    return _symbol("core.st_utils.tts_settings", "save_provider_key")(provider, value)


# -- core.utils.subtitle_style ----------------------------------------------


def burn_modes() -> tuple[str, ...]:
    """A copy of ``core.utils.subtitle_style.BURN_MODES``."""
    return tuple(_symbol("core.utils.subtitle_style", "BURN_MODES"))


def get_burn_mode(video: str) -> str:
    """``core.utils.subtitle_style.get_burn_mode``: ``"bilingual" | "translation" | "source"``."""
    return _symbol("core.utils.subtitle_style", "get_burn_mode")(video)


def get_subtitle_style(kind: str) -> dict[str, Any]:
    """``core.utils.subtitle_style.get_subtitle_style`` for ``"source"`` or ``"translation"``."""
    return _symbol("core.utils.subtitle_style", "get_subtitle_style")(kind)


def save_subtitle_style(style: Mapping[str, Any]) -> None:
    """``core.utils.subtitle_style.save_subtitle_style``."""
    return _symbol("core.utils.subtitle_style", "save_subtitle_style")(style)


def to_ass_color(value: str) -> str | None:
    """``core.utils.subtitle_style.to_ass_color``."""
    return _symbol("core.utils.subtitle_style", "to_ass_color")(value)


def to_hex_color(ass_color: str) -> str:
    """``core.utils.subtitle_style.to_hex_color``."""
    return _symbol("core.utils.subtitle_style", "to_hex_color")(ass_color)


# -- core.asr_backend.mai_asr / core.tts_backend.fish_audio_tts / onekeycleanup

def detect_region(
    api_key: str,
    regions: Sequence[str] | None = None,
    timeout: int = 10,
) -> str | None:
    """``core.asr_backend.mai_asr.detect_region``; ``regions=None`` keeps upstream's default list."""
    func = _symbol("core.asr_backend.mai_asr", "detect_region")
    if regions is None:
        return func(api_key, timeout=timeout)
    return func(api_key, regions, timeout=timeout)


def voice_id_of(value: str | None) -> str:
    """``core.tts_backend.fish_audio_tts.voice_id_of``."""
    return _symbol("core.tts_backend.fish_audio_tts", "voice_id_of")(value)


def cleanup(history_dir: str = "history") -> Any:
    """``core.utils.onekeycleanup.cleanup``."""
    return _symbol("core.utils.onekeycleanup", "cleanup")(history_dir)


# ---------------------------------------------------------------------------
# Upstream symbol contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UpstreamSymbol:
    """One upstream name that ``vl_server`` depends on.

    ``params`` holds every parameter name in source order
    (``positional_only`` + positional-or-keyword + ``keyword_only``), or ``None``
    for classes/constants.  ``positional_only`` and ``keyword_only`` record the
    parameter kind, ``required`` the names without a default and ``varargs`` /
    ``varkw`` the ``*args`` / ``**kwargs`` names.  A change of *any* of them
    breaks the call sites of this module, so the static and the runtime check
    both compare the kind and the presence of a default, not only the order.
    """

    module: str
    name: str
    kind: str  # "function" | "class" | "constant"
    params: tuple[str, ...] | None = None
    keyword_only: tuple[str, ...] = ()
    positional_only: tuple[str, ...] = ()
    required: tuple[str, ...] = ()
    varargs: str | None = None
    varkw: str | None = None
    note: str = ""


# Every entry below was read from the real source with ``ast`` (see the report
# for the full table).  ``core/_1_ytdlp.py`` re-exports names through
# ``from core.utils import *``, but all symbols listed here are defined in that
# module itself.  ``required`` is the subset without a default value: a call
# that omits one of them raises ``TypeError``, so a new default in the source
# must fail this contract.
UPSTREAM_SYMBOLS: tuple[UpstreamSymbol, ...] = (
    # -- core.pipeline ------------------------------------------------------
    UpstreamSymbol("core.pipeline", "get_steps", "function", ("stage", "dubbing"),
                   note="返回 (label, partial) 对，不是裸 callable；stage 默认 subtitles。"),
    UpstreamSymbol("core.pipeline", "terminology_error", "function", (), required=()),
    UpstreamSymbol("core.pipeline", "translation_error", "function", ("source", "translation"),
                   required=("source", "translation"),
                   note="用 != 直接比较 list[str]；compat.translation_error 先 list() 化。"),
    UpstreamSymbol("core.pipeline", "truncated_dubbing_lines", "function", (), required=()),
    UpstreamSymbol("core.pipeline", "REVIEW_TERMINOLOGY", "constant",
                   note="§6.2 列出的审核消息。"),
    UpstreamSymbol("core.pipeline", "REVIEW_TRANSLATION", "constant",
                   note="§6.2 列出的审核消息。"),
    UpstreamSymbol("core.pipeline", "INVALID_TERMINOLOGY", "constant",
                   note="§6.2 未单列；review_messages() 契约需要。"),
    UpstreamSymbol("core.pipeline", "INVALID_TRANSLATION", "constant",
                   note="§6.2 未单列；review_messages() 契约需要。"),
    UpstreamSymbol("core.pipeline", "SUBTITLE_STEPS", "constant",
                   note="§6.2 未单列；§2.4.4 步骤恢复契约静态读取。"),
    UpstreamSymbol("core.pipeline", "TRANSCRIBE_STEPS", "constant",
                   note="非纯字面量：SUBTITLE_STEPS[:2] + [...]，覆盖检查支持受限求值。"),
    UpstreamSymbol("core.pipeline", "DUBBING_STEPS", "constant",
                   note="§6.2 未单列；§2.4.4 步骤恢复契约静态读取。"),
    # -- core.task_runner ---------------------------------------------------
    UpstreamSymbol("core.task_runner", "TaskRunner", "class",
                   note="dataclass；_current 为类级单例。"),
    UpstreamSymbol("core.task_runner", "StopTask", "class"),
    # -- core.utils.decorator ----------------------------------------------
    UpstreamSymbol("core.utils.decorator", "check_file_exists", "function", ("file_path",),
                   required=("file_path",),
                   note="只判断路径存在；不能当作完整性证明（§2.4.4）。"),
    # -- core.utils.config_utils -------------------------------------------
    UpstreamSymbol("core.utils.config_utils", "load_key", "function", ("key",),
                   required=("key",)),
    UpstreamSymbol("core.utils.config_utils", "load_key_or", "function", ("key", "default"),
                   required=("key", "default")),
    UpstreamSymbol("core.utils.config_utils", "update_key", "function",
                   ("key", "new_value", "add_missing"), required=("key", "new_value")),
    # -- core._1_ytdlp ------------------------------------------------------
    UpstreamSymbol("core._1_ytdlp", "download_video_ytdlp", "function",
                   ("url", "save_path", "resolution"), required=("url",),
                   note="内部调用 update_ytdlp() -> pip install --upgrade yt-dlp；T1 用 shim 处理。"),
    UpstreamSymbol("core._1_ytdlp", "find_media_file", "function", ("save_path",), required=()),
    UpstreamSymbol("core._1_ytdlp", "find_subtitle_file", "function", ("save_path",), required=()),
    UpstreamSymbol("core._1_ytdlp", "is_audio_only_input", "function", ("save_path",), required=()),
    UpstreamSymbol("core._1_ytdlp", "write_input_manifest", "function",
                   ("media_file", "media_type", "save_path", "subtitle_file"),
                   required=("media_file", "media_type"),
                   note="直接写目标文件，非原子。"),
    UpstreamSymbol("core._1_ytdlp", "needs_cookies", "function", ("error",), required=("error",)),
    UpstreamSymbol("core._1_ytdlp", "sanitize_filename", "function", ("filename",),
                   required=("filename",)),
    UpstreamSymbol("core._1_ytdlp", "GENERATED_AUDIO_NAMES", "constant",
                   note="集合；compat 返回 frozenset 副本。"),
    UpstreamSymbol("core._1_ytdlp", "GENERATED_VIDEO_NAMES", "constant",
                   note="集合；compat 返回 frozenset 副本。"),
    # -- core._2_import_subtitles ------------------------------------------
    UpstreamSymbol("core._2_import_subtitles", "read_cues", "function", ("content",),
                   required=("content",)),
    UpstreamSymbol("core._2_import_subtitles", "add_input_subtitles", "function",
                   ("name", "content", "save_path"), required=("name", "content")),
    # -- core.st_utils.sidebar_setting -------------------------------------
    UpstreamSymbol("core.st_utils.sidebar_setting", "recognition_languages", "function",
                   ("configured",), required=()),
    UpstreamSymbol("core.st_utils.sidebar_setting", "_fetch_model_list", "function",
                   ("base_url", "api_key"), required=("base_url", "api_key"),
                   note="上游私有名；compat 暴露 fetch_model_list()。"),
    UpstreamSymbol("core.st_utils.sidebar_setting", "check_api", "function", (), required=()),
    # -- core.st_utils.tts_settings ----------------------------------------
    UpstreamSymbol("core.st_utils.tts_settings", "PROVIDERS", "constant",
                   note="dict provider -> tuple(methods)；compat 返回副本。"),
    UpstreamSymbol("core.st_utils.tts_settings", "KEY_PATHS", "constant",
                   note="dict provider -> tuple(config paths)；compat 返回副本。"),
    UpstreamSymbol("core.st_utils.tts_settings", "configured_keys", "function",
                   ("provider", "method", "load_key"),
                   required=("provider", "method", "load_key"),
                   note="第三个形参就叫 load_key，与 config_utils.load_key 同名不同物。"),
    UpstreamSymbol("core.st_utils.tts_settings", "save_settings", "function", ("values",),
                   required=("values",)),
    UpstreamSymbol("core.st_utils.tts_settings", "save_provider_key", "function",
                   ("provider", "value"), required=("provider", "value")),
    # -- core.utils.subtitle_style -----------------------------------------
    UpstreamSymbol("core.utils.subtitle_style", "BURN_MODES", "constant"),
    UpstreamSymbol("core.utils.subtitle_style", "get_burn_mode", "function", ("video",),
                   required=("video",)),
    UpstreamSymbol("core.utils.subtitle_style", "get_subtitle_style", "function", ("kind",),
                   required=("kind",)),
    UpstreamSymbol("core.utils.subtitle_style", "save_subtitle_style", "function", ("style",),
                   required=("style",)),
    UpstreamSymbol("core.utils.subtitle_style", "to_ass_color", "function", ("value",),
                   required=("value",)),
    UpstreamSymbol("core.utils.subtitle_style", "to_hex_color", "function", ("ass_color",),
                   required=("ass_color",)),
    # -- core.asr_backend.mai_asr ------------------------------------------
    UpstreamSymbol("core.asr_backend.mai_asr", "detect_region", "function",
                   ("api_key", "regions", "timeout"), required=("api_key",),
                   note="regions 默认 REGIONS、timeout 默认 10；都省略会 TypeError。"),
    # -- core.tts_backend.fish_audio_tts -----------------------------------
    UpstreamSymbol("core.tts_backend.fish_audio_tts", "voice_id_of", "function", ("value",),
                   required=("value",)),
    # -- core.utils.onekeycleanup ------------------------------------------
    UpstreamSymbol("core.utils.onekeycleanup", "cleanup", "function", ("history_dir",),
                   required=()),
)


# ---------------------------------------------------------------------------
# Static / runtime verification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SymbolReport:
    """Result of :func:`verify_symbols`."""

    ok: bool
    checked: int
    missing: list[str] = field(default_factory=list)
    signature_mismatches: list[str] = field(default_factory=list)
    via_import: list[str] = field(default_factory=list)
    unavailable: list[dict[str, Any]] = field(default_factory=list)
    mode: str = "static"

    def render(self) -> str:
        lines = [
            f"上游符号核对（mode={self.mode}）",
            f"  checked: {self.checked}",
            f"  missing: {len(self.missing)}",
            f"  signature_mismatches: {len(self.signature_mismatches)}",
            f"  via_import: {len(self.via_import)}",
            f"  unavailable: {len(self.unavailable)}",
            f"  结果: {'通过' if self.ok else '失败'}",
        ]
        for title, entries in (
            ("缺失符号", self.missing),
            ("形参不一致", self.signature_mismatches),
            ("仅由 import 引入", self.via_import),
        ):
            if entries:
                lines.append(f"{title}:")
                lines.extend(f"  - {entry}" for entry in entries)
        if self.unavailable:
            lines.append("不可用模块:")
            for entry in self.unavailable:
                target = entry.get("module", "?")
                if entry.get("symbol"):
                    target += f".{entry['symbol']}"
                lines.append(f"  - {target}: {entry.get('error', '')}")
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - convenience only
        return self.render()


def _module_relative_path(module_name: str) -> Path:
    return Path(*module_name.split("."))


def _module_file(module_name: str, root: Path | None = None) -> Path | None:
    root = root or repo_root()
    relative = _module_relative_path(module_name)
    for candidate in (root / relative.with_suffix(".py"), root / relative / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


@dataclass(frozen=True)
class _FunctionInfo:
    """The shape of one function signature, static or runtime.

    ``params`` keeps every parameter name in source order; ``required`` the
    names without a default value.  Comparing two of these is what makes the
    symbol check notice ``get_steps(stage, dubbing, /)`` or a ``regions``
    parameter that lost its default.
    """

    positional_only: tuple[str, ...] = ()
    positional_or_keyword: tuple[str, ...] = ()
    keyword_only: tuple[str, ...] = ()
    required: tuple[str, ...] = ()
    varargs: str | None = None
    varkw: str | None = None

    @property
    def params(self) -> tuple[str, ...]:
        return self.positional_only + self.positional_or_keyword + self.keyword_only


@dataclass
class _StaticModuleInfo:
    path: Path
    functions: dict[str, _FunctionInfo] = field(default_factory=dict)
    classes: set[str] = field(default_factory=set)
    constants: set[str] = field(default_factory=set)
    imported: dict[str, str] = field(default_factory=dict)


def _function_params(node: ast.FunctionDef | ast.AsyncFunctionDef) -> _FunctionInfo:
    """Kind and default information of one ``ast`` function definition."""
    args = node.args
    positional = [*args.posonlyargs, *args.args]
    with_default = {argument.arg for argument in positional[len(positional) - len(args.defaults):]}
    required = [argument.arg for argument in positional if argument.arg not in with_default]
    required.extend(
        argument.arg
        for argument, default in zip(args.kwonlyargs, args.kw_defaults)
        if default is None
    )
    return _FunctionInfo(
        positional_only=tuple(argument.arg for argument in args.posonlyargs),
        positional_or_keyword=tuple(argument.arg for argument in args.args),
        keyword_only=tuple(argument.arg for argument in args.kwonlyargs),
        required=tuple(required),
        varargs=args.vararg.arg if args.vararg is not None else None,
        varkw=args.kwarg.arg if args.kwarg is not None else None,
    )


def _parse_module_info(path: Path) -> _StaticModuleInfo:
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    info = _StaticModuleInfo(path=path)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info.functions[node.name] = _function_params(node)
        elif isinstance(node, ast.ClassDef):
            info.classes.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    info.constants.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            info.constants.add(node.target.id)
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            for alias in node.names:
                local = alias.asname or alias.name
                if local != "*":
                    info.imported[local] = f"from {module} import {alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".", 1)[0]
                info.imported[local] = f"import {alias.name}"
    return info


def _runtime_function_info(func: Callable[..., Any]) -> _FunctionInfo:
    """Kind and default information of one real function object."""
    signature = inspect.signature(func)
    positional_only: list[str] = []
    positional_or_keyword: list[str] = []
    keyword_only: list[str] = []
    required: list[str] = []
    varargs: str | None = None
    varkw: str | None = None
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            positional_only.append(parameter.name)
        elif parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD:
            positional_or_keyword.append(parameter.name)
        elif parameter.kind is inspect.Parameter.KEYWORD_ONLY:
            keyword_only.append(parameter.name)
        elif parameter.kind is inspect.Parameter.VAR_POSITIONAL:
            varargs = parameter.name
            continue
        elif parameter.kind is inspect.Parameter.VAR_KEYWORD:
            varkw = parameter.name
            continue
        else:  # pragma: no cover - inspect has no other kind
            raise ValueError(f"未知的参数种类：{parameter.kind}")
        if parameter.default is inspect.Parameter.empty:
            required.append(parameter.name)
    return _FunctionInfo(
        positional_only=tuple(positional_only),
        positional_or_keyword=tuple(positional_or_keyword),
        keyword_only=tuple(keyword_only),
        required=tuple(required),
        varargs=varargs,
        varkw=varkw,
    )


def _format_params(info: _FunctionInfo) -> str:
    parts: list[str] = []
    if info.positional_only:
        parts.extend(info.positional_only)
        parts.append("/")
    parts.extend(info.positional_or_keyword)
    if info.varargs is not None:
        parts.append(f"*{info.varargs}")
    elif info.keyword_only:
        parts.append("*")
    parts.extend(info.keyword_only)
    if info.varkw is not None:
        parts.append(f"**{info.varkw}")
    return "(" + ", ".join(parts) + ")"


def _declared_function_info(symbol: UpstreamSymbol) -> _FunctionInfo:
    names = tuple(symbol.params or ())
    return _FunctionInfo(
        positional_only=symbol.positional_only,
        positional_or_keyword=tuple(
            name for name in names
            if name not in symbol.positional_only and name not in symbol.keyword_only
        ),
        keyword_only=symbol.keyword_only,
        required=symbol.required,
        varargs=symbol.varargs,
        varkw=symbol.varkw,
    )


def _signature_mismatches(symbol: UpstreamSymbol, info: _FunctionInfo) -> list[str]:
    """Everything that differs between the declared and the real signature.

    Order, parameter kind, whether a parameter has a default (``required``) and
    the ``*args`` / ``**kwargs`` names are all compared, because each of them
    makes an otherwise valid call site of this module raise ``TypeError``.
    """
    target = f"{symbol.module}.{symbol.name}"
    declared = _declared_function_info(symbol)
    problems: list[str] = []
    if declared.params != info.params:
        problems.append(f"{target}: 形参顺序 {_format_params(declared)}，实际 {_format_params(info)}")
    if declared.positional_only != info.positional_only:
        problems.append(
            f"{target}: 仅限位置形参 清单 {declared.positional_only}，实际 {info.positional_only}"
        )
    if declared.keyword_only != info.keyword_only:
        problems.append(
            f"{target}: 仅限关键字形参 清单 {declared.keyword_only}，实际 {info.keyword_only}"
        )
    if declared.required != info.required:
        problems.append(f"{target}: 必填形参 清单 {declared.required}，实际 {info.required}")
    if (declared.varargs, declared.varkw) != (info.varargs, info.varkw):
        problems.append(
            f"{target}: *args/**kwargs 清单 {(declared.varargs, declared.varkw)}，"
            f"实际 {(info.varargs, info.varkw)}"
        )
    return problems


def _verify_symbols_static(root: Path) -> SymbolReport:
    missing: list[str] = []
    mismatches: list[str] = []
    via_import: list[str] = []
    unavailable: list[dict[str, Any]] = []
    checked = 0
    parsed: dict[Path, _StaticModuleInfo] = {}

    for symbol in UPSTREAM_SYMBOLS:
        path = _module_file(symbol.module, root)
        if path is None:
            unavailable.append({
                "module": symbol.module,
                "symbol": symbol.name,
                "error": f"源码文件不存在：{_module_relative_path(symbol.module)}.py",
            })
            continue
        info = parsed.get(path)
        if info is None:
            try:
                info = _parse_module_info(path)
            except (OSError, SyntaxError) as exc:
                unavailable.append({"module": symbol.module, "error": f"{type(exc).__name__}: {exc}"})
                continue
            parsed[path] = info
        checked += 1
        target = f"{symbol.module}.{symbol.name}"

        function = info.functions.get(symbol.name)
        is_class = symbol.name in info.classes
        is_constant = symbol.name in info.constants

        if function is None and not is_class and not is_constant:
            if symbol.name in info.imported:
                via_import.append(f"{target} <- {info.imported[symbol.name]}")
                continue
            missing.append(target)
            continue

        if symbol.kind == "function":
            if function is None:
                mismatches.append(f"{target}: 期望函数，源码为 class/constant")
                continue
            if symbol.params is not None:
                mismatches.extend(_signature_mismatches(symbol, function))
        elif symbol.kind == "class":
            if not is_class:
                mismatches.append(f"{target}: 期望 class，源码为 function/constant")
        elif symbol.kind == "constant":
            if not is_constant:
                mismatches.append(f"{target}: 期望 constant，源码为 function/class")
        else:
            mismatches.append(f"{target}: 未知 kind {symbol.kind!r}")

    ok = not missing and not mismatches and not unavailable
    return SymbolReport(
        ok=ok,
        checked=checked,
        missing=missing,
        signature_mismatches=mismatches,
        via_import=via_import,
        unavailable=unavailable,
        mode="static",
    )


def _verify_symbols_runtime() -> SymbolReport:
    missing: list[str] = []
    mismatches: list[str] = []
    unavailable: list[dict[str, Any]] = []
    checked = 0

    symbols_by_module: dict[str, list[UpstreamSymbol]] = {}
    for symbol in UPSTREAM_SYMBOLS:
        symbols_by_module.setdefault(symbol.module, []).append(symbol)

    for module_name, symbols in symbols_by_module.items():
        try:
            module = _upstream_module(module_name)
        except CompatImportError as exc:
            unavailable.append({
                "module": module_name,
                "error": str(exc),
                "error_type": type(exc.cause).__name__ if exc.cause is not None else type(exc).__name__,
            })
            continue
        for symbol in symbols:
            checked += 1
            target = f"{module_name}.{symbol.name}"
            try:
                value = getattr(module, symbol.name)
            except Exception as exc:  # core.utils.__getattr__ may raise ImportError
                unavailable.append({
                    "module": module_name,
                    "symbol": symbol.name,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue
            if symbol.kind == "function":
                if not callable(value):
                    mismatches.append(f"{target}: 期望函数，实际为 {type(value).__name__}")
                    continue
                if symbol.params is not None:
                    try:
                        info = _runtime_function_info(value)
                    except (TypeError, ValueError) as exc:
                        unavailable.append({
                            "module": module_name,
                            "symbol": symbol.name,
                            "error": f"inspect.signature 失败：{type(exc).__name__}: {exc}",
                        })
                        continue
                    mismatches.extend(_signature_mismatches(symbol, info))
            elif symbol.kind == "class":
                if not inspect.isclass(value):
                    mismatches.append(f"{target}: 期望 class，实际为 {type(value).__name__}")
            elif symbol.kind == "constant" and callable(value) and not isinstance(value, type):
                mismatches.append(f"{target}: 期望 constant，实际为可调用对象")

    ok = not missing and not mismatches and not unavailable
    return SymbolReport(
        ok=ok,
        checked=checked,
        missing=missing,
        signature_mismatches=mismatches,
        via_import=[],
        unavailable=unavailable,
        mode="runtime",
    )


def verify_symbols(mode: str = "static") -> SymbolReport:
    """Verify :data:`UPSTREAM_SYMBOLS` against the checkout.

    ``mode="static"`` parses ``core/**.py`` with :mod:`ast` and never imports
    ``core.*``; it works without torch/whisper/demucs installed and is the gate
    used by CI and by this task.  ``mode="runtime"`` really imports the modules
    and inspects signatures; a module whose dependencies are missing is listed
    in ``unavailable`` instead of aborting the whole report (for T0-5/T1-6 in a
    complete environment).
    """
    if mode == "static":
        return _verify_symbols_static(repo_root())
    if mode == "runtime":
        return _verify_symbols_runtime()
    raise ValueError(f"未知的 verify_symbols 模式：{mode!r}（只支持 'static' 或 'runtime'）")


# ---------------------------------------------------------------------------
# Pipeline step recovery descriptions (design document §2.4.4)
# ---------------------------------------------------------------------------
#
# Upstream facts behind every path and config key below (re-read from the
# checkout, not from memory):
#
# * ``core/utils/models.py:5-34`` defines the intermediate files, the audio
#   files, the done markers and ``_AUDIO_TMP_DIR``.  Every path constant of this
#   module is cross-checked against those literals by
#   :func:`validate_recovery_contract`.
# * ``core/_2_import_subtitles.py:84-106`` writes ``cleaned_chunks.xlsx`` and
#   *both* sentence files in one step, and returns early as soon as
#   ``cleaned_chunks.xlsx`` exists (:87-88).  So for a user supplied SRT the
#   three files are one atomic group owned by step 1, and step 2 (SpaCy + LLM)
#   does not run at all.
# * ``core/_2_asr.py:20-35,61`` prepares the audio before the cache lookup:
#   ``convert_video_to_audio`` for ``media_type == "video"``, otherwise
#   ``prepare_audio_for_asr``; both write ``output/audio/raw.mp3``.
#   ``demucs=True`` additionally writes ``vocal.mp3`` / ``background.mp3``.
#   ``core/_2_import_subtitles.py:96-99`` only prepares that audio when
#   ``media_type == "video"``; a pure audio input with a user SRT therefore has
#   no ``raw.mp3`` (an upstream gap this contract records but does not fix).
# * ``core/_6_gen_sub.py:11-21`` defines the four display SRTs (``Source`` /
#   ``Translation`` columns of ``_5_SPLIT_SUB``) and the two dubbing SRTs
#   (``_5_REMERGED``); ``:176-190`` writes all six unconditionally from
#   ``align_timestamp_main``.  ``core/_7_sub_into_vid.py:43-45`` and
#   ``core/_8_1_audio_task.py:55,58`` read them back.
# * ``core/_4_1_summarize.py:7,37`` reads ``custom_terms.xlsx``.
# * ``core/_6_gen_sub.py:165`` -> ``core/_5_split_sub.py:124-144`` reads
#   ``subtitle.max_length``, ``max_workers`` and the LLM (``api``) only when the
#   user did not supply subtitles.
# * ``core/_10_gen_audio.py:22,86-88`` writes ``output/audio/tmp/*_temp.wav``
#   and ``core/tts_backend/tts_main.py:35-36`` returns as soon as that file
#   exists; ``:182,277`` adds ``new_sub_times`` to ``tts_tasks.xlsx`` in place.
# * ``core/utils/ask_gpt.py:18,32-40,109-114`` caches every answer in
#   ``output/gpt_log/{log_title}.json`` *before* reading ``api.model`` and
#   rewrites the whole file non-atomically.
# * ``core/pipeline.py:148-164`` is the plan this contract mirrors:
#   ``get_steps`` builds the subtitle group, then the dubbing group, and it
#   clears the stage done marker on the first step of each group only
#   (``core/pipeline.py:133-135,160-163``).

# Paths mirrored from core/utils/models.py and the step modules.  They are data
# here (not imported) so that static verification stays free of core imports;
# validate_recovery_contract() cross-checks every one of them against the
# models.py literals and against the two core/_6_gen_sub.py output tables.
_CLEANED_CHUNKS = "output/log/cleaned_chunks.xlsx"
_NLP_SPLIT = "output/log/split_by_nlp.txt"
_MEANING_SPLIT = "output/log/split_by_meaning.txt"
_TERMINOLOGY = "output/log/terminology.json"
_TRANSLATION = "output/log/translation_results.xlsx"
_SPLIT_SUB = "output/log/translation_results_for_subtitles.xlsx"
_REMERGED = "output/log/translation_results_remerged.xlsx"
_AUDIO_TASK = "output/audio/tts_tasks.xlsx"
_DUB_TRUNCATED = "output/log/dub_truncated.json"
_RAW_AUDIO = "output/audio/raw.mp3"
_VOCAL_AUDIO = "output/audio/vocal.mp3"
_BACKGROUND_AUDIO = "output/audio/background.mp3"
_REFERS_DIR = "output/audio/refers"
_SEGS_DIR = "output/audio/segs"
_AUDIO_TMP_DIR = "output/audio/tmp"
_GPT_LOG_DIR = "output/gpt_log"
_SRC_SRT = "output/src.srt"
_TRANS_SRT = "output/trans.srt"
_SRC_TRANS_SRT = "output/src_trans.srt"
_TRANS_SRC_SRT = "output/trans_src.srt"
_AUDIO_SRC_SRT = "output/audio/src_subs_for_audio.srt"
_AUDIO_TRANS_SRT = "output/audio/trans_subs_for_audio.srt"
_SUB_VIDEO = "output/output_sub.mp4"
_DUB_VIDEO = "output/output_dub.mp4"
_DUB_AUDIO = "output/dub.mp3"
_DUB_SRT = "output/dub.srt"
_DUB_SRC_SRT = "output/dub_src.srt"
_TEXT_DONE_MARKER = "output/.subtitle_done"
_AUDIO_DONE_MARKER = "output/.dubbing_done"

#: Task directory layout for the rollback snapshots of shared in-place rewrites.
_SNAPSHOT_ROOT = "checkpoints/snapshots"

#: Every input scenario the recovery contract distinguishes.  ``"video"``,
#: ``"audio"`` and ``"subtitle"`` are the three ``find_media_file()`` media
#: types; the ``+srt`` forms additionally carry a user supplied SRT.
INPUT_SCENARIOS: tuple[str, ...] = ("video", "audio", "subtitle", "video+srt", "audio+srt")

#: Scenarios that run the recognition (no user SRT).
_ASR_SCENARIOS: tuple[str, ...] = ("video", "audio")
#: Scenarios where ``_2_import_subtitles.import_subtitles`` writes the
#: ``cleaned_chunks`` group and ``_3_1_split_nlp`` / ``_3_2_split_meaning`` are
#: skipped.
_USER_SRT_SCENARIOS: tuple[str, ...] = ("subtitle", "video+srt", "audio+srt")

#: Symbols accepted in :attr:`StepRecoverySpec.input_deps`.  A dependency is
#: either one of these symbols, a known ``output/...`` artifact, or a path that
#: really exists in the checkout (``custom_terms.xlsx``).
INPUT_SYMBOLS: Mapping[str, str] = {
    "input:media": "find_media_file() 找到的原始媒体（视频或音频），core/_1_ytdlp.py:149-159",
    "input:subtitle": "用户提供的 SRT；没有时 find_subtitle_file() 返回 None，core/_2_import_subtitles.py:86-93",
}


@dataclass(frozen=True)
class StepOutputGroup:
    """Outputs that upstream always writes together.

    A recovery that finds one of them missing or unreadable must quarantine the
    whole group and rerun the producing step; it may never rebuild only part of
    it.
    """

    outputs: tuple[str, ...]
    reason: str = ""


@dataclass(frozen=True)
class ConditionalOutputs:
    """Outputs required only while ``condition_path`` in config.yaml is truthy."""

    condition_path: str
    outputs: tuple[str, ...]
    reason: str = ""


@dataclass(frozen=True)
class StepVariant:
    """Overrides of a :class:`StepRecoverySpec` for one input scenario.

    ``None`` keeps the base field, an empty tuple replaces it with "nothing".
    ``skipped=True`` means the step does not run at all in that scenario (a user
    supplied SRT replaces the recognition *and* the sentence splitting), so its
    required outputs are empty.
    """

    required_outputs: tuple[str, ...] | None = None
    optional_outputs: tuple[str, ...] | None = None
    input_deps: tuple[str, ...] | None = None
    config_deps: tuple[str, ...] | None = None
    cleanup_paths: tuple[str, ...] | None = None
    atomic_output_groups: tuple[StepOutputGroup, ...] | None = None
    conditional_outputs: tuple[ConditionalOutputs, ...] | None = None
    cache_rules: tuple[CacheRule, ...] | None = None
    skipped: bool = False
    note: str = ""


@dataclass(frozen=True)
class SharedFileRewrite:
    """A file that one step writes and a later step rewrites in place.

    The owner's completion record cannot be a plain content hash of the final
    file: ``core/_10_gen_audio.py:182,277`` adds ``real_dur`` / ``new_sub_times``
    to ``tts_tasks.xlsx`` after ``core/_8_2_dub_chunks.py:208`` wrote it.  The
    completion checklist of ``owner_step`` therefore records the SHA256 of the
    initial file and the rewriter snapshots that version to ``snapshot_path``
    before it starts; a later review of the owner step compares the restored
    snapshot, never the mutated file.  When the snapshot is missing or unusable
    the recovery falls back to rebuilding ``fallback_step``.
    """

    path: str
    owner_step: str
    rewriter_step: str
    snapshot_path: str
    fallback_step: str
    reason: str = ""


@dataclass(frozen=True)
class CacheRule:
    """A content cache outside the step outputs.

    ``core/utils/ask_gpt.py:18,32-40,109-114`` keeps ``output/gpt_log`` shared by
    every step that calls ``ask_gpt``: the cached answer is looked up by prompt
    and response type only, before ``api.model`` is read, so a churn of the
    model or the endpoint silently reuses answers of the previous model, and
    ``_save_cache`` rewrites the whole JSON file non-atomically.  ``quarantine``
    means a half written file is moved aside instead of being trusted.
    """

    path: str
    validator: str
    quarantine: bool
    invalidate_on_config: tuple[str, ...]


@dataclass(frozen=True)
class AlignmentRule:
    """Binds one generated SRT to the Excel and the columns it was aligned from.

    ``row_source`` is ``"translation"`` for the display SRTs
    (``core/_6_gen_sub.py:182`` aligns ``_5_SPLIT_SUB``) and ``"remerged"`` for
    the dubbing SRTs (``:189`` aligns ``_5_REMERGED``).
    """

    srt_path: str
    source_excel: str
    columns: tuple[str, ...]
    row_source: str


@dataclass(frozen=True)
class StepRecoverySpec:
    """Crash-recovery description of one real ``core.pipeline`` step.

    ``invalidates`` lists every downstream ``step_id`` of the maximal plan
    (subtitle group + dubbing group) and must equal
    :func:`invalidation_closure` exactly.  ``cleanup_paths`` lists what a
    recovery quarantines; ``done_marker`` is only set on the finalize steps.

    ``required_outputs`` are the files a *normally executing* step must leave
    behind; ``variants`` refines that per input scenario and
    ``conditional_outputs`` per config value.  ``input_deps`` names the original
    input symbols and the upstream products the step reads.

    ``shared_rewrites`` describe files another step rewrites in place, and
    ``cache_rules`` the LLM content cache.  A recovery must quarantine this
    step's outputs plus every invalidated step's outputs, and must also roll the
    cache rules and snapshots forward.
    """

    step_id: str
    label: str
    calls: tuple[str, ...]
    required_outputs: tuple[str, ...]
    optional_outputs: tuple[str, ...] = ()
    input_deps: tuple[str, ...] = ()
    config_deps: tuple[str, ...] = ()
    conditional_config_deps: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    conditional_outputs: tuple[ConditionalOutputs, ...] = ()
    variants: Mapping[str, StepVariant] = field(default_factory=dict)
    scenarios: tuple[str, ...] = ()
    atomic_output_groups: tuple[StepOutputGroup, ...] = ()
    shared_rewrites: tuple[SharedFileRewrite, ...] = ()
    cache_rules: tuple[CacheRule, ...] = ()
    alignment: tuple[AlignmentRule, ...] = ()
    validator: str = ""
    validators: tuple[str, ...] = ()
    invalidates: tuple[str, ...] = ()
    cleanup_paths: tuple[str, ...] = ()
    done_marker: str | None = None


# -- shared description fragments -------------------------------------------

_IMPORT_GROUP = StepOutputGroup(
    outputs=(_CLEANED_CHUNKS, _NLP_SPLIT, _MEANING_SPLIT),
    reason="core/_2_import_subtitles.py:101-106 在一个步骤里同时写出三份文件，且 :87-88 见到 cleaned_chunks.xlsx 就直接返回",
)

_DEMUCS_OUTPUTS = ConditionalOutputs(
    condition_path="demucs",
    outputs=(_VOCAL_AUDIO, _BACKGROUND_AUDIO),
    reason="core/_2_asr.py:27-35：demucs=True 时由 raw.mp3 分离出人声与背景两轨",
)

_GPT_LOG_RULE = CacheRule(
    path=_GPT_LOG_DIR,
    validator="json:gpt_log",
    quarantine=True,
    invalidate_on_config=("api.model", "api.base_url", "api.key"),
)

_ALIGNMENT_RULES: tuple[AlignmentRule, ...] = (
    AlignmentRule(_SRC_SRT, _SPLIT_SUB, ("Source",), "translation"),
    AlignmentRule(_TRANS_SRT, _SPLIT_SUB, ("Translation",), "translation"),
    AlignmentRule(_SRC_TRANS_SRT, _SPLIT_SUB, ("Source", "Translation"), "translation"),
    AlignmentRule(_TRANS_SRC_SRT, _SPLIT_SUB, ("Translation", "Source"), "translation"),
    AlignmentRule(_AUDIO_SRC_SRT, _REMERGED, ("Source",), "remerged"),
    AlignmentRule(_AUDIO_TRANS_SRT, _REMERGED, ("Translation",), "remerged"),
)

_SIX_SRTS: tuple[str, ...] = (
    _SRC_SRT, _TRANS_SRT, _SRC_TRANS_SRT, _TRANS_SRC_SRT, _AUDIO_SRC_SRT, _AUDIO_TRANS_SRT,
)

#: Per-``tts_method`` config dependencies, read from the backend sources:
#: ``core/tts_backend/openai_tts.py:14-21`` (base_url/model/voice/api_key),
#: ``core/tts_backend/edge_tts.py:20-22`` (voice), ``core/tts_backend/fish_audio_tts.py:68-85``
#: (mode/api_key/voice_id/model), ``core/tts_backend/sf_fishtts.py:27,182-206``
#: (api_key/voice/custom_name/voice_id/mode), ``core/tts_backend/gpt_sovits_tts.py:56-63``
#: (character/refer_mode plus the languages it sends), ``core/tts_backend/_302_f5tts.py:13,31``
#: (302_api), ``core/tts_backend/sf_cosyvoice2.py:32`` (api_key) and
#: ``core/tts_backend/custom_tts.py`` (no config at all).
_TTS_CONFIG_DEPS: Mapping[str, tuple[str, ...]] = {
    "openai_tts": ("openai_tts.api_key", "openai_tts.voice", "openai_tts.model", "openai_tts.base_url"),
    "fish_audio": (
        "fish_audio.api_key", "fish_audio.mode", "fish_audio.voice_id",
        "fish_audio.voices", "fish_audio.model",
    ),
    "sf_fish_tts": (
        "sf_fish_tts.api_key", "sf_fish_tts.voice", "sf_fish_tts.custom_name",
        "sf_fish_tts.voice_id", "sf_fish_tts.mode",
    ),
    "sf_cosyvoice2": ("sf_cosyvoice2.api_key",),
    "edge_tts": ("edge_tts.voice",),
    "gpt_sovits": (
        "gpt_sovits.character", "gpt_sovits.refer_mode",
        "target_language", "whisper.language", "whisper.detected_language",
    ),
    "f5tts": ("f5tts.302_api",),
    "custom_tts": (),
}

_TTS_SHARED_CONFIG_DEPS: tuple[str, ...] = (
    "tts_method", "max_workers", "api",
    "speed_factor.min", "speed_factor.accept", "speed_factor.max",
    "min_subtitle_duration", "min_trim_duration", "tolerance",
)

_AUDIO_TASK_REWRITE = SharedFileRewrite(
    path=_AUDIO_TASK,
    owner_step="audio_tasks",
    rewriter_step="gen_audio",
    snapshot_path=f"{_SNAPSHOT_ROOT}/gen_audio/tts_tasks.initial.xlsx",
    fallback_step="audio_tasks",
    reason="core/_10_gen_audio.py:182,277 在 _8_2_dub_chunks.py:208 写出的同一路径上原地追加 real_dur/new_sub_times 并覆写",
)

# -- the thirteen real steps of the maximal plan ----------------------------

_S_TRANSCRIBE = StepRecoverySpec(
    step_id="transcribe",
    label="Word-level transcription and alignment",
    calls=("_2_import_subtitles.import_subtitles", "_2_asr.transcribe"),
    required_outputs=(_CLEANED_CHUNKS, _RAW_AUDIO),
    optional_outputs=(),
    input_deps=("input:media", "input:subtitle"),
    config_deps=("whisper", "demucs", "allowed_video_formats", "allowed_audio_formats"),
    conditional_outputs=(_DEMUCS_OUTPUTS,),
    validator="excel:cleaned_chunks",
    invalidates=(
        "split_sentences", "translate", "split_subtitles", "merge_subtitles",
        "finalize_subtitles", "audio_tasks", "refer_audio", "gen_audio",
        "merge_audio", "dub_video", "finalize_dubbing",
    ),
    cleanup_paths=(_CLEANED_CHUNKS, _RAW_AUDIO, _VOCAL_AUDIO, _BACKGROUND_AUDIO),
    variants={
        "video": StepVariant(
            note="core/_2_asr.py:22-23,61：视频输入先 convert_video_to_audio() 写 raw.mp3",
        ),
        "audio": StepVariant(
            note="core/_2_asr.py:24-25,61：纯音频输入由 prepare_audio_for_asr() 同样写 raw.mp3",
        ),
        "subtitle": StepVariant(
            required_outputs=(_CLEANED_CHUNKS, _NLP_SPLIT, _MEANING_SPLIT),
            conditional_outputs=(),
            cleanup_paths=(_CLEANED_CHUNKS, _NLP_SPLIT, _MEANING_SPLIT),
            atomic_output_groups=(_IMPORT_GROUP,),
            note="core/_2_import_subtitles.py:84-106：用户 SRT 同时写三份文件；media_type == 'subtitle' 时不准备音频",
        ),
        "video+srt": StepVariant(
            required_outputs=(_CLEANED_CHUNKS, _NLP_SPLIT, _MEANING_SPLIT, _RAW_AUDIO),
            cleanup_paths=(
                _CLEANED_CHUNKS, _NLP_SPLIT, _MEANING_SPLIT,
                _RAW_AUDIO, _VOCAL_AUDIO, _BACKGROUND_AUDIO,
            ),
            atomic_output_groups=(_IMPORT_GROUP,),
            note="core/_2_import_subtitles.py:96-106：三份导入文件为原子组，且 media_type == 'video' 时另写 raw.mp3（demucs 时再加两轨）",
        ),
        "audio+srt": StepVariant(
            required_outputs=(_CLEANED_CHUNKS, _NLP_SPLIT, _MEANING_SPLIT),
            conditional_outputs=(),
            cleanup_paths=(_CLEANED_CHUNKS, _NLP_SPLIT, _MEANING_SPLIT),
            atomic_output_groups=(_IMPORT_GROUP,),
            note="core/_2_import_subtitles.py:96-99 只在 media_type == 'video' 时准备音频：纯音频 + 用户 SRT 不产出 raw.mp3（上游缺口，配音步骤的 raw.mp3 依赖不满足）",
        ),
    },
)

_S_SPLIT_SENTENCES = StepRecoverySpec(
    step_id="split_sentences",
    label="Sentence segmentation using NLP and LLM",
    calls=("_3_1_split_nlp.split_by_spacy", "_3_2_split_meaning.split_sentences_by_meaning"),
    required_outputs=(_NLP_SPLIT, _MEANING_SPLIT),
    input_deps=(_CLEANED_CHUNKS,),
    config_deps=("whisper", "spacy_model_map", "max_split_length", "max_workers", "api"),
    validator="text:sentence_lines",
    cache_rules=(_GPT_LOG_RULE,),
    invalidates=(
        "translate", "split_subtitles", "merge_subtitles", "finalize_subtitles",
        "audio_tasks", "refer_audio", "gen_audio", "merge_audio", "dub_video",
        "finalize_dubbing",
    ),
    cleanup_paths=(_NLP_SPLIT, _MEANING_SPLIT),
    variants={
        scenario: StepVariant(
            required_outputs=(),
            input_deps=(),
            cleanup_paths=(),
            atomic_output_groups=(),
            skipped=True,
            note="core/_2_import_subtitles.py:101-106 已经按用户 SRT 写好两份分句文件，:87-88 的存在检查让本步骤不会重跑",
        )
        for scenario in _USER_SRT_SCENARIOS
    },
)

_S_TRANSLATE = StepRecoverySpec(
    step_id="translate",
    label="Summarization and multi-step translation",
    calls=(
        "_4_1_summarize.get_summary",
        "pipeline.review_terminology",
        "_4_2_translate.translate_all",
        "pipeline.review_translation",
    ),
    required_outputs=(_TERMINOLOGY, _TRANSLATION),
    input_deps=(_MEANING_SPLIT, "custom_terms.xlsx"),
    config_deps=(
        "api",
        "target_language",
        "summary_length",
        "max_workers",
        "min_trim_duration",
        "pause_before_translate",
        "pause_after_translate",
    ),
    validator="excel:translation_results",
    cache_rules=(_GPT_LOG_RULE,),
    invalidates=(
        "split_subtitles", "merge_subtitles", "finalize_subtitles", "audio_tasks",
        "refer_audio", "gen_audio", "merge_audio", "dub_video", "finalize_dubbing",
    ),
    cleanup_paths=(_TERMINOLOGY, _TRANSLATION),
)

_S_SPLIT_SUBTITLES = StepRecoverySpec(
    step_id="split_subtitles",
    label="Cutting and aligning long subtitles",
    calls=("_5_split_sub.split_for_sub_main", "_6_gen_sub.align_timestamp_main"),
    required_outputs=(_SPLIT_SUB, _REMERGED, *_SIX_SRTS),
    optional_outputs=(),
    input_deps=(_TRANSLATION, "input:subtitle"),
    config_deps=("subtitle", "max_split_length", "max_workers", "api"),
    validator="excel:translation_split",
    cache_rules=(_GPT_LOG_RULE,),
    alignment=_ALIGNMENT_RULES,
    invalidates=(
        "merge_subtitles", "finalize_subtitles", "audio_tasks", "refer_audio",
        "gen_audio", "merge_audio", "dub_video", "finalize_dubbing",
    ),
    cleanup_paths=(_SPLIT_SUB, _REMERGED, *_SIX_SRTS),
    variants={
        "video+srt": StepVariant(
            note="core/_5_split_sub.py:153-158：有用户 SRT 时保留原行，不再调用 LLM 对齐；六份 SRT 仍由 align_timestamp_main 写出",
        ),
        "audio+srt": StepVariant(note="core/_5_split_sub.py:153-158：同上"),
        "subtitle": StepVariant(note="core/_5_split_sub.py:153-158：同上"),
    },
)

_S_MERGE_SUBTITLES = StepRecoverySpec(
    step_id="merge_subtitles",
    label="Merging subtitles into the video",
    calls=("_7_sub_into_vid.merge_subtitles_to_video",),
    required_outputs=(_SUB_VIDEO,),
    input_deps=("input:media", _SRC_SRT, _TRANS_SRT),
    config_deps=("burn_subtitles", "subtitle", "ffmpeg_gpu"),
    validator="media:video_or_audio_only_skip",
    invalidates=(
        "finalize_subtitles", "audio_tasks", "refer_audio", "gen_audio",
        "merge_audio", "dub_video", "finalize_dubbing",
    ),
    cleanup_paths=(_SUB_VIDEO,),
)

_S_FINALIZE_SUBTITLES = StepRecoverySpec(
    step_id="finalize_subtitles",
    label="Finalize subtitle outputs",
    calls=(),
    required_outputs=(),
    config_deps=(),
    validator="marker",
    invalidates=(
        "audio_tasks", "refer_audio", "gen_audio", "merge_audio", "dub_video",
        "finalize_dubbing",
    ),
    cleanup_paths=(),
    done_marker=_TEXT_DONE_MARKER,
)

_S_GEN_SOURCE = StepRecoverySpec(
    step_id="gen_source_subtitles",
    label="Generate subtitle files",
    calls=("_6_gen_sub.gen_source_subtitles",),
    required_outputs=(_SRC_SRT,),
    input_deps=(_CLEANED_CHUNKS, _MEANING_SPLIT),
    config_deps=("whisper",),
    validator="srt:source",
    invalidates=(
        "merge_subtitles", "finalize_subtitles", "audio_tasks", "refer_audio",
        "gen_audio", "merge_audio", "dub_video", "finalize_dubbing",
    ),
    cleanup_paths=(_SRC_SRT,),
    variants={
        "video": StepVariant(
            config_deps=("whisper", "subtitle.max_length", "max_workers", "api"),
            cache_rules=(_GPT_LOG_RULE,),
            note="core/_6_gen_sub.py:165 -> core/_5_split_sub.py:124-144：无用户 SRT 时按 subtitle.max_length 切行并调用 LLM",
        ),
        "audio": StepVariant(
            config_deps=("whisper", "subtitle.max_length", "max_workers", "api"),
            cache_rules=(_GPT_LOG_RULE,),
            note="core/_6_gen_sub.py:165 -> core/_5_split_sub.py:124-144：同上",
        ),
        "video+srt": StepVariant(
            input_deps=(_CLEANED_CHUNKS, _MEANING_SPLIT, "input:subtitle"),
            note="core/_6_gen_sub.py:165：有用户 SRT 时保留原行，不读 subtitle.max_length、不调用 LLM",
        ),
        "audio+srt": StepVariant(
            input_deps=(_CLEANED_CHUNKS, _MEANING_SPLIT, "input:subtitle"),
            note="core/_6_gen_sub.py:165：同上",
        ),
        "subtitle": StepVariant(
            input_deps=(_CLEANED_CHUNKS, _MEANING_SPLIT, "input:subtitle"),
            note="core/_6_gen_sub.py:165：同上",
        ),
    },
    # The transitive LLM use (split_source_lines -> split_sentence) hits the very
    # same output/gpt_log cache, so the ASR scenarios that take that branch
    # declare the shared rule too; with a user SRT the lines are kept as they are
    # and core/_6_gen_sub.py:165 does not call the LLM.
)

_S_AUDIO_TASKS = StepRecoverySpec(
    step_id="audio_tasks",
    label="Generate audio tasks and chunks",
    calls=(
        "pipeline.check_tts_method",
        "_8_1_audio_task.gen_audio_task_main",
        "_8_2_dub_chunks.gen_dub_chunks",
    ),
    required_outputs=(_AUDIO_TASK,),
    input_deps=(_AUDIO_SRC_SRT, _AUDIO_TRANS_SRT, _SRC_SRT, _TRANS_SRT, _RAW_AUDIO),
    config_deps=("tts_method", "speed_factor", "min_subtitle_duration", "tolerance", "api"),
    validator="excel:tts_tasks",
    cache_rules=(_GPT_LOG_RULE,),
    invalidates=("refer_audio", "gen_audio", "merge_audio", "dub_video", "finalize_dubbing"),
    cleanup_paths=(_AUDIO_TASK,),
)

_S_REFER_AUDIO = StepRecoverySpec(
    step_id="refer_audio",
    label="Extract reference audio",
    calls=("_9_refer_audio.extract_refer_audio_main",),
    required_outputs=(_REFERS_DIR + "/1.wav",),
    input_deps=(_AUDIO_TASK, _VOCAL_AUDIO, _RAW_AUDIO),
    config_deps=("tts_method",),
    validator="wav_set:refers",
    invalidates=("gen_audio", "merge_audio", "dub_video", "finalize_dubbing"),
    cleanup_paths=(_REFERS_DIR,),
    # Upstream only checks refers/1.wav before returning early, so 1.wav alone
    # is not proof; wav_set:refers validates every task number.
)

_S_GEN_AUDIO = StepRecoverySpec(
    step_id="gen_audio",
    label="Generate and merge audio files",
    calls=("_10_gen_audio.gen_audio",),
    required_outputs=(_AUDIO_TASK, _SEGS_DIR),
    optional_outputs=(_DUB_TRUNCATED,),
    input_deps=(_AUDIO_TASK, _REFERS_DIR),
    config_deps=_TTS_SHARED_CONFIG_DEPS,
    conditional_config_deps=_TTS_CONFIG_DEPS,
    validator="wav_set:segs",
    validators=("wav_set:segs", "wav_set:audio_tmp"),
    shared_rewrites=(_AUDIO_TASK_REWRITE,),
    cache_rules=(_GPT_LOG_RULE,),
    invalidates=("merge_audio", "dub_video", "finalize_dubbing"),
    cleanup_paths=(_SEGS_DIR, _AUDIO_TMP_DIR, _DUB_TRUNCATED),
    # _AUDIO_TASK is deliberately absent: the initial version is snapshotted by
    # shared_rewrites and the completion record must keep its SHA256, see
    # SharedFileRewrite.
)

_S_MERGE_AUDIO = StepRecoverySpec(
    step_id="merge_audio",
    label="Merge full audio",
    calls=("_11_merge_audio.merge_full_audio",),
    required_outputs=(_DUB_AUDIO, _DUB_SRT),
    optional_outputs=(_DUB_SRC_SRT,),
    input_deps=(_AUDIO_TASK, _SEGS_DIR),
    config_deps=(),
    validator="media:audio",
    invalidates=("dub_video", "finalize_dubbing"),
    cleanup_paths=(_DUB_AUDIO, _DUB_SRT, _DUB_SRC_SRT),
)

_S_DUB_VIDEO = StepRecoverySpec(
    step_id="dub_video",
    label="Merge final audio into video",
    calls=("_12_dub_to_vid.merge_video_audio",),
    required_outputs=(_DUB_VIDEO,),
    input_deps=("input:media", _DUB_AUDIO, _DUB_SRT),
    config_deps=("burn_subtitles", "subtitle", "ffmpeg_gpu"),
    validator="media:video_or_audio_only_skip",
    invalidates=("finalize_dubbing",),
    cleanup_paths=(_DUB_VIDEO,),
)

_S_FINALIZE_DUBBING = StepRecoverySpec(
    step_id="finalize_dubbing",
    label="Finalize dubbing outputs",
    calls=(),
    required_outputs=(),
    config_deps=(),
    validator="marker",
    invalidates=(),
    cleanup_paths=(),
    done_marker=_AUDIO_DONE_MARKER,
)

_SUBTITLE_SPECS: tuple[StepRecoverySpec, ...] = (
    _S_TRANSCRIBE,
    _S_SPLIT_SENTENCES,
    _S_TRANSLATE,
    _S_SPLIT_SUBTITLES,
    _S_MERGE_SUBTITLES,
    _S_FINALIZE_SUBTITLES,
)
_DUBBING_SPECS: tuple[StepRecoverySpec, ...] = (
    _S_AUDIO_TASKS,
    _S_REFER_AUDIO,
    _S_GEN_AUDIO,
    _S_MERGE_AUDIO,
    _S_DUB_VIDEO,
    _S_FINALIZE_DUBBING,
)

RECOVERY_SPECS: Mapping[str, tuple[StepRecoverySpec, ...]] = {
    "transcribe": (_S_TRANSCRIBE, _S_SPLIT_SENTENCES, _S_GEN_SOURCE),
    "subtitles": _SUBTITLE_SPECS,
    "dubbing": _DUBBING_SPECS,
    # Full combination; validate_pipeline_coverage uses the subtitle part only
    # when called with stage="all", dubbing=False (mirroring get_steps()).
    "all": _SUBTITLE_SPECS + _DUBBING_SPECS,
}

#: The maximal execution plan of the two pipeline groups: the six
#: subtitle-group steps followed by the six dubbing-group steps
#: (``core/pipeline.py:154-163``).  Every later step of this sequence is
#: invalidated when a step runs again.
MAX_PLAN: tuple[str, ...] = (
    "transcribe",
    "split_sentences",
    "translate",
    "split_subtitles",
    "merge_subtitles",
    "finalize_subtitles",
    "audio_tasks",
    "refer_audio",
    "gen_audio",
    "merge_audio",
    "dub_video",
    "finalize_dubbing",
)

#: ``gen_source_subtitles`` only exists in the transcribe plan, but it writes the
#: same ``src.srt`` that ``split_subtitles`` writes and ``merge_subtitles``
#: reads, so its invalidation starts at the tier of ``split_subtitles``.
AUXILIARY_PLAN_POSITIONS: Mapping[str, str] = {"gen_source_subtitles": "split_subtitles"}

_SPECS_BY_ID: Mapping[str, StepRecoverySpec] = {
    spec.step_id: spec
    for group in (
        _SUBTITLE_SPECS + _DUBBING_SPECS + (_S_GEN_SOURCE,),
    )
    for spec in group
}
# -- resolving a spec for one input scenario --------------------------------


@dataclass(frozen=True)
class ResolvedStep:
    """One :class:`StepRecoverySpec` after applying an input scenario.

    This is what a recovery planner consumes: the files the step must leave
    behind in *that* scenario, what it reads, what a rerun invalidates and what
    it must quarantine.  ``skipped`` steps do not run at all (a user supplied
    SRT replaces the recognition and the sentence splitting).
    """

    step_id: str
    label: str
    calls: tuple[str, ...]
    scenario: str
    skipped: bool = False
    required_outputs: tuple[str, ...] = ()
    optional_outputs: tuple[str, ...] = ()
    conditional_outputs: tuple[ConditionalOutputs, ...] = ()
    input_deps: tuple[str, ...] = ()
    config_deps: tuple[str, ...] = ()
    conditional_config_deps: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    cleanup_paths: tuple[str, ...] = ()
    atomic_output_groups: tuple[StepOutputGroup, ...] = ()
    shared_rewrites: tuple[SharedFileRewrite, ...] = ()
    cache_rules: tuple[CacheRule, ...] = ()
    alignment: tuple[AlignmentRule, ...] = ()
    invalidates: tuple[str, ...] = ()
    done_marker: str | None = None
    validator: str = ""
    validators: tuple[str, ...] = ()
    note: str = ""


def _variant_value(variant: StepVariant | None, name: str, base: Any) -> Any:
    if variant is None:
        return base
    value = getattr(variant, name)
    return base if value is None else value


def _resolve_spec(spec: StepRecoverySpec, scenario: str) -> ResolvedStep:
    if scenario not in INPUT_SCENARIOS:
        raise ValueError(f"未知输入场景：{scenario!r}（只支持 {', '.join(INPUT_SCENARIOS)}）")
    declared = spec.scenarios or INPUT_SCENARIOS
    if scenario not in declared:
        raise ValueError(f"步骤 {spec.step_id} 未声明输入场景 {scenario!r}")
    variant = spec.variants.get(scenario)
    skipped = bool(variant is not None and variant.skipped)
    required = () if skipped else _variant_value(variant, "required_outputs", spec.required_outputs)
    optional = () if skipped else _variant_value(variant, "optional_outputs", spec.optional_outputs)
    return ResolvedStep(
        step_id=spec.step_id,
        label=spec.label,
        calls=spec.calls,
        scenario=scenario,
        skipped=skipped,
        required_outputs=tuple(required),
        optional_outputs=tuple(optional),
        conditional_outputs=tuple(_variant_value(variant, "conditional_outputs", spec.conditional_outputs)),
        input_deps=tuple(_variant_value(variant, "input_deps", spec.input_deps)),
        config_deps=tuple(_variant_value(variant, "config_deps", spec.config_deps)),
        conditional_config_deps=dict(spec.conditional_config_deps),
        cleanup_paths=tuple(_variant_value(variant, "cleanup_paths", spec.cleanup_paths)),
        atomic_output_groups=tuple(_variant_value(variant, "atomic_output_groups", spec.atomic_output_groups)),
        shared_rewrites=tuple(spec.shared_rewrites),
        cache_rules=tuple(_variant_value(variant, "cache_rules", spec.cache_rules)),
        alignment=tuple(spec.alignment),
        invalidates=tuple(spec.invalidates),
        done_marker=spec.done_marker,
        validator=spec.validator,
        validators=tuple(spec.validators),
        note=(variant.note if variant is not None and variant.note else ""),
    )


def resolve_specs(
    stage: str = "subtitles",
    dubbing: bool = False,
    scenario: str = "video",
) -> tuple[ResolvedStep, ...]:
    """The steps of ``stage`` as they really run for one input scenario.

    ``stage="subtitles"`` still contains the recognition and sentence splitting
    steps, because ``core/pipeline.py:14-24`` starts the subtitle plan with
    them.  A user supplied SRT makes step 1 own the three import files and marks
    step 2 as skipped.
    """
    if stage not in _STAGES:
        raise ValueError(f"未知 stage：{stage!r}（只支持 {', '.join(_STAGES)}）")
    if scenario not in INPUT_SCENARIOS:
        raise ValueError(f"未知输入场景：{scenario!r}（只支持 {', '.join(INPUT_SCENARIOS)}）")
    return tuple(_resolve_spec(spec, scenario) for spec in _specs_for(RECOVERY_SPECS, stage, dubbing))


def _config_truthy(config: Mapping[str, Any], path: str) -> bool:
    value = _config_lookup(config, path)
    return bool(value) if value is not _MISSING else False


def expand_required_outputs(
    step: ResolvedStep,
    config: Mapping[str, Any] | None = None,
) -> tuple[str, ...]:
    """``step.required_outputs`` plus the conditional outputs that config turns on.

    Only ``demucs`` is conditional upstream (``core/_2_asr.py:27-35``); pass the
    parsed config.yaml mapping (or just ``{"demucs": True}``) to expand it.
    """
    outputs = list(step.required_outputs)
    for extra in step.conditional_outputs:
        if config is not None and _config_truthy(config, extra.condition_path):
            outputs.extend(extra.outputs)
    return tuple(outputs)


# -- invalidation closure ---------------------------------------------------


def _plan_index(step_id: str) -> int:
    if step_id in MAX_PLAN:
        return MAX_PLAN.index(step_id)
    anchor = AUXILIARY_PLAN_POSITIONS.get(step_id)
    if anchor is None:
        raise ValueError(f"未知步骤：{step_id!r}（不在最大执行计划中）")
    return MAX_PLAN.index(anchor)


def invalidation_closure(step_id: str) -> tuple[str, ...]:
    """Every step after ``step_id`` in :data:`MAX_PLAN`, in plan order.

    ``core/pipeline.py:160-163`` only clears a stage's done marker in its first
    step and ``core/_8_1_audio_task.py:135`` returns as soon as the old task
    table exists, so a rerun of any step must invalidate *all* later steps of
    both groups, finalize markers included.
    """
    return MAX_PLAN[_plan_index(step_id) + 1:]


def downstream_done_markers(step_id: str) -> tuple[str, ...]:
    """The done markers a rerun of ``step_id`` has to remove, in plan order."""
    markers: list[str] = []
    for downstream in invalidation_closure(step_id):
        spec = _SPECS_BY_ID.get(downstream)
        if spec is not None and spec.done_marker:
            markers.append(spec.done_marker)
    return tuple(markers)


# -- a minimal, read-only config.yaml reader ---------------------------------

_MISSING = object()


def _strip_yaml_comment(line: str) -> str:
    quote = ""
    for index, char in enumerate(line):
        if quote:
            if char == quote:
                quote = ""
            continue
        if char in ("'", '"'):
            quote = char
            continue
        if char == "#" and (index == 0 or line[index - 1] in " \t"):
            return line[:index]
    return line


def _split_yaml_key(text: str) -> tuple[str, str] | None:
    quote = ""
    for index, char in enumerate(text):
        if quote:
            if char == quote:
                quote = ""
            continue
        if char in ("'", '"'):
            quote = char
            continue
        if char == ":" and (index + 1 == len(text) or text[index + 1] == " "):
            return text[:index].strip(), text[index + 1:].strip()
    return None


def _yaml_scalar(text: str) -> Any:
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        return text[1:-1]
    lowered = text.lower()
    if lowered in ("true", "yes", "on"):
        return True
    if lowered in ("false", "no", "off"):
        return False
    if lowered in ("", "null", "~"):
        return None
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text)
    return text


def _parse_yaml_sequence(
    entries: list[tuple[int, str]], index: int, indent: int,
) -> tuple[list[Any], int]:
    items: list[Any] = []
    while index < len(entries):
        level, text = entries[index]
        if level != indent or not text.startswith("- "):
            break
        items.append(_yaml_scalar(text[2:]))
        index += 1
    return items, index


def _parse_yaml_mapping(
    entries: list[tuple[int, str]], index: int, indent: int,
) -> tuple[dict[str, Any], int]:
    result: dict[str, Any] = {}
    while index < len(entries):
        level, text = entries[index]
        if level < indent:
            break
        if level > indent:
            raise PipelineContractError(f"config.yaml 缩进异常：{text!r}")
        if text.startswith("- "):
            break
        split = _split_yaml_key(text)
        if split is None:
            raise PipelineContractError(f"config.yaml 无法解析的行：{text!r}")
        key, rest = split
        key = key.strip("'\"")
        if rest:
            result[key] = _yaml_scalar(rest)
            index += 1
            continue
        following = index + 1
        if following < len(entries) and entries[following][1].startswith("- ") and entries[following][0] >= indent:
            items, index = _parse_yaml_sequence(entries, following, entries[following][0])
            result[key] = items
        elif following < len(entries) and entries[following][0] > indent:
            nested, index = _parse_yaml_mapping(entries, following, entries[following][0])
            result[key] = nested
        else:
            result[key] = None
            index += 1
    return result, index


def parse_config_text(text: str) -> dict[str, Any]:
    """Read the block-style subset of YAML that ``config.yaml`` uses.

    Only standard library code, so the contract check runs in an environment
    where the upstream YAML stack is not installed; it supports nested
    mappings, ``- item`` sequences, quoted scalars and inline comments, and it
    refuses anything else instead of guessing.
    """
    entries: list[tuple[int, str]] = []
    for raw in text.splitlines():
        content = _strip_yaml_comment(raw).rstrip()
        if not content.strip():
            continue
        entries.append((len(content) - len(content.lstrip(" ")), content.strip()))
    if not entries:
        return {}
    if entries[0][0] != 0:
        raise PipelineContractError(f"config.yaml 首行缩进异常：{entries[0][1]!r}")
    parsed, index = _parse_yaml_mapping(entries, 0, 0)
    if index != len(entries):
        raise PipelineContractError(f"config.yaml 无法解析的行：{entries[index][1]!r}")
    return parsed


def _config_lookup(config: Mapping[str, Any], path: str) -> Any:
    value: Any = config
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return _MISSING
        value = value[part]
    return value


# -- contract report --------------------------------------------------------


@dataclass(frozen=True)
class RecoveryContractReport:
    """Result of :func:`validate_recovery_contract`.

    ``errors`` is the flat list of everything that disagrees with the upstream
    source; an empty list means ``ok``.
    """

    ok: bool
    errors: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    checked: int = 0

    def render(self) -> str:
        lines = [
            f"步骤恢复契约：{'通过' if self.ok else '失败'}",
            f"  检查项: {self.checked}",
            f"  errors: {len(self.errors)}",
        ]
        lines.extend(f"  - {error}" for error in self.errors)
        lines.extend(f"  说明: {note}" for note in self.notes)
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - convenience only
        return self.render()


#: ``compat`` path constant -> the ``core/utils/models.py`` name it mirrors.
_PATH_EXPECTATIONS: Mapping[str, str] = {
    "_CLEANED_CHUNKS": "_2_CLEANED_CHUNKS",
    "_NLP_SPLIT": "_3_1_SPLIT_BY_NLP",
    "_MEANING_SPLIT": "_3_2_SPLIT_BY_MEANING",
    "_TERMINOLOGY": "_4_1_TERMINOLOGY",
    "_TRANSLATION": "_4_2_TRANSLATION",
    "_SPLIT_SUB": "_5_SPLIT_SUB",
    "_REMERGED": "_5_REMERGED",
    "_AUDIO_TASK": "_8_1_AUDIO_TASK",
    "_DUB_TRUNCATED": "_10_DUB_TRUNCATED",
    "_RAW_AUDIO": "_RAW_AUDIO_FILE",
    "_VOCAL_AUDIO": "_VOCAL_AUDIO_FILE",
    "_BACKGROUND_AUDIO": "_BACKGROUND_AUDIO_FILE",
    "_REFERS_DIR": "_AUDIO_REFERS_DIR",
    "_SEGS_DIR": "_AUDIO_SEGS_DIR",
    "_AUDIO_TMP_DIR": "_AUDIO_TMP_DIR",
    "_TEXT_DONE_MARKER": "_TEXT_DONE_MARKER",
    "_AUDIO_DONE_MARKER": "_AUDIO_DONE_MARKER",
}


def _module_string_literals(path: Path) -> dict[str, str]:
    """``{name: str}`` for every top level string constant of one module."""
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    values: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [target for target in node.targets if isinstance(target, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            targets = [node.target]
        else:
            continue
        try:
            value = ast.literal_eval(node.value)
        except (ValueError, TypeError, SyntaxError):
            continue
        if isinstance(value, str):
            for target in targets:
                values[target.id] = value
    return values


def _module_literal(path: Path, name: str) -> Any:
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [target for target in node.targets if isinstance(target, ast.Name)]
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            targets = [node.target]
        else:
            continue
        if any(target.id == name for target in targets):
            try:
                return ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError) as exc:
                raise PipelineContractError(f"{path.name} 的 {name} 不是字面量：{exc}") from exc
    raise PipelineContractError(f"{path.name} 中找不到常量 {name}")


def _upstream_alignment(root: Path) -> dict[str, tuple[tuple[str, ...], str, str]]:
    """``{srt path: (columns, source excel, row source)}`` from the upstream tables."""
    models = _module_string_literals(root / "core" / "utils" / "models.py")
    gen_sub = root / "core" / "_6_gen_sub.py"
    display = _module_literal(gen_sub, "SUBTITLE_OUTPUT_CONFIGS")
    audio = _module_literal(gen_sub, "AUDIO_SUBTITLE_OUTPUT_CONFIGS")
    expected: dict[str, tuple[tuple[str, ...], str, str]] = {}
    for directory, configs, excel, row_source in (
        (models["_OUTPUT_DIR"], display, _SPLIT_SUB, "translation"),
        (models["_AUDIO_DIR"], audio, _REMERGED, "remerged"),
    ):
        for filename, columns in configs:
            expected[f"{directory}/{filename}"] = (tuple(columns), excel, row_source)
    return expected


def _known_artifact_paths(root: Path) -> frozenset[str]:
    models = _module_string_literals(root / "core" / "utils" / "models.py")
    known = {value for value in models.values() if value.startswith("output")}
    known.update(_SIX_SRTS)
    known.update({_GPT_LOG_DIR, _SUB_VIDEO, _DUB_VIDEO, _DUB_AUDIO, _DUB_SRT, _DUB_SRC_SRT})
    return frozenset(known)


def _is_known_artifact(path: str, known: frozenset[str]) -> bool:
    if path in known:
        return True
    return any(path.startswith(option.rstrip("/") + "/") for option in known)


def _tts_methods(root: Path) -> frozenset[str]:
    """The ``tts_method`` values ``core/tts_backend/tts_main.py`` dispatches on."""
    path = root / "core" / "tts_backend" / "tts_main.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    methods: set[str] = set()
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Compare)
            and isinstance(node.left, ast.Name)
            and node.left.id == "TTS_METHOD"
        ):
            continue
        for operator, comparator in zip(node.ops, node.comparators):
            if (
                isinstance(operator, ast.Eq)
                and isinstance(comparator, ast.Constant)
                and isinstance(comparator.value, str)
            ):
                methods.add(comparator.value)
    return frozenset(methods)


def _call_name(node: ast.Call) -> str:
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return ""


def _ask_gpt_modules(root: Path) -> frozenset[str]:
    """Upstream modules under ``core/`` that call ``ask_gpt(...)`` themselves."""
    modules: set[str] = set()
    for path in sorted((root / "core").rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "ask_gpt(" not in text:
            continue
        try:
            tree = ast.parse(text, str(path))
        except SyntaxError:  # pragma: no cover - upstream always parses
            continue
        if not any(isinstance(node, ast.Call) and _call_name(node) == "ask_gpt" for node in ast.walk(tree)):
            continue
        modules.add(".".join(path.relative_to(root / "core").with_suffix("").parts))
    return frozenset(modules)


def _specs_by_id(specs: Mapping[str, tuple[StepRecoverySpec, ...]]) -> dict[str, StepRecoverySpec]:
    resolved: dict[str, StepRecoverySpec] = {}
    for group in specs.values():
        for spec in group:
            resolved.setdefault(spec.step_id, spec)
    return resolved


def _check_paths(specs_by_id: Mapping[str, StepRecoverySpec], root: Path, errors: list[str]) -> int:
    checks = 0
    models = _module_string_literals(root / "core" / "utils" / "models.py")
    for name, mirror in _PATH_EXPECTATIONS.items():
        checks += 1
        value = globals()[name]
        if models.get(mirror) != value:
            errors.append(
                f"路径常量 {name}={value!r} 与 core/utils/models.py 的 {mirror}={models.get(mirror)!r} 不一致"
            )
    try:
        expected = _upstream_alignment(root)
    except (OSError, SyntaxError, PipelineContractError, KeyError) as exc:
        errors.append(f"无法读取 core/_6_gen_sub.py 的字幕输出表：{type(exc).__name__}: {exc}")
        return checks
    split = specs_by_id.get("split_subtitles")
    if split is None:
        errors.append("缺少 split_subtitles 步骤描述")
        return checks
    checks += 1
    rules = {rule.srt_path: rule for rule in split.alignment}
    if len(rules) != len(split.alignment):
        errors.append("alignment 中存在重复的 srt_path")
    if set(rules) != set(expected):
        errors.append(
            f"六份 SRT 与 core/_6_gen_sub.py:11-21 不一致：多出 {sorted(set(rules) - set(expected))}，"
            f"缺少 {sorted(set(expected) - set(rules))}"
        )
    for path, (columns, excel, row_source) in expected.items():
        checks += 1
        rule = rules.get(path)
        if rule is None:
            errors.append(f"SRT {path} 没有对齐规则（来源 {excel} {columns}）")
            continue
        if rule.columns != columns:
            errors.append(f"SRT {path} 的列 {rule.columns} 与上游 {columns} 不一致")
        if rule.source_excel != excel:
            errors.append(f"SRT {path} 的来源表 {rule.source_excel} 应为 {excel}")
        if rule.row_source != row_source:
            errors.append(f"SRT {path} 的 row_source {rule.row_source} 应为 {row_source}")
        if path not in split.required_outputs:
            errors.append(f"SRT {path} 有对齐规则却不在 split_subtitles.required_outputs 中")
    for path in split.required_outputs:
        if path in _SIX_SRTS and path not in rules:
            errors.append(f"必需输出 {path} 没有对齐规则")
    return checks


def _check_invalidation(specs_by_id: Mapping[str, StepRecoverySpec], errors: list[str]) -> int:
    checks = 0
    missing = [step_id for step_id in MAX_PLAN if step_id not in specs_by_id]
    if missing:
        errors.append(f"最大执行计划中的步骤缺少描述：{missing}")
    for step_id in MAX_PLAN:
        spec = specs_by_id.get(step_id)
        if spec is None:
            continue
        checks += 1
        expected = invalidation_closure(step_id)
        if tuple(spec.invalidates) != expected:
            errors.append(
                f"{step_id}.invalidates={tuple(spec.invalidates)} 与失效闭包 {expected} 不一致"
            )
    for step_id in specs_by_id:
        if step_id not in MAX_PLAN and step_id not in AUXILIARY_PLAN_POSITIONS:
            errors.append(f"{step_id} 不在最大执行计划 {MAX_PLAN} 中")
    for step_id, anchor in AUXILIARY_PLAN_POSITIONS.items():
        spec = specs_by_id.get(step_id)
        if spec is None:
            errors.append(f"最大执行计划的辅助步骤 {step_id} 缺少描述")
            continue
        checks += 1
        if anchor not in MAX_PLAN:
            errors.append(f"辅助步骤 {step_id} 的锚点 {anchor!r} 不在最大执行计划中")
        expected = invalidation_closure(step_id)
        if tuple(spec.invalidates) != expected:
            errors.append(
                f"{step_id}.invalidates={tuple(spec.invalidates)} 与失效闭包 {expected} 不一致"
            )
    return checks


def _check_scenarios(
    specs: Mapping[str, tuple[StepRecoverySpec, ...]],
    errors: list[str],
) -> int:
    checks = 0
    shared_paths = {
        rule.path
        for group in specs.values()
        for spec in group
        for rule in spec.shared_rewrites
    }
    for spec in _specs_by_id(specs).values():
        declared = spec.scenarios or INPUT_SCENARIOS
        checks += 1
        if not set(declared) <= set(INPUT_SCENARIOS):
            errors.append(f"{spec.step_id}.scenarios 含未知场景：{sorted(set(declared) - set(INPUT_SCENARIOS))}")
        unknown = sorted(set(spec.variants) - set(declared))
        if unknown:
            errors.append(f"{spec.step_id}.variants 含未声明场景：{unknown}")
        for scenario, variant in spec.variants.items():
            if variant.skipped and variant.required_outputs:
                errors.append(
                    f"{spec.step_id} 在场景 {scenario} 标记 skipped 却仍声明必需输出 {variant.required_outputs}"
                )
    for stage in _STAGES:
        for dubbing in (False, True):
            for scenario in INPUT_SCENARIOS:
                checks += 1
                resolved = tuple(
                    _resolve_spec(spec, scenario) for spec in _specs_for(specs, stage, dubbing)
                )
                owners: dict[str, str] = {}
                for step in resolved:
                    for group in step.atomic_output_groups:
                        missing = [path for path in group.outputs if path not in step.required_outputs]
                        if missing and not step.skipped:
                            errors.append(
                                f"{step.step_id}（{scenario}）的原子输出组需要整组重建，"
                                f"但 required_outputs 缺少 {missing}"
                            )
                    if step.skipped:
                        continue
                    for path in step.required_outputs:
                        if path in shared_paths:
                            continue
                        previous = owners.get(path)
                        if previous is not None and previous != step.step_id:
                            errors.append(
                                f"{stage}/{scenario}：{path} 同时被 {previous} 与 {step.step_id} 声明为必需输出"
                            )
                        owners[path] = step.step_id
    return checks


def _check_input_deps(
    specs_by_id: Mapping[str, StepRecoverySpec],
    root: Path,
    errors: list[str],
) -> int:
    checks = 0
    known = _known_artifact_paths(root)
    for spec in specs_by_id.values():
        for scenario in spec.scenarios or INPUT_SCENARIOS:
            resolved = _resolve_spec(spec, scenario)
            checks += len(resolved.input_deps)
            for dep in resolved.input_deps:
                if dep.startswith("input:"):
                    if dep not in INPUT_SYMBOLS:
                        errors.append(f"{spec.step_id}（{scenario}）的输入依赖含未知符号 {dep!r}")
                    continue
                if dep.startswith("output/"):
                    if not _is_known_artifact(dep, known):
                        errors.append(f"{spec.step_id}（{scenario}）的输入产物 {dep!r} 不是已知的上游路径")
                    continue
                if not (root / dep).is_file():
                    errors.append(f"{spec.step_id}（{scenario}）的输入依赖 {dep!r} 在仓库中不存在")
    return checks


def _check_config_deps(
    specs_by_id: Mapping[str, StepRecoverySpec],
    config: Mapping[str, Any],
    errors: list[str],
) -> int:
    checks = 0
    for spec in specs_by_id.values():
        for key in spec.config_deps:
            checks += 1
            if _config_lookup(config, key) is _MISSING:
                errors.append(f"{spec.step_id}.config_deps 的 {key!r} 不存在于 config.yaml")
        for scenario, variant in spec.variants.items():
            for key in variant.config_deps or ():
                checks += 1
                if _config_lookup(config, key) is _MISSING:
                    errors.append(
                        f"{spec.step_id} 在 {scenario!r} 变体下依赖的 {key!r} 不存在于 config.yaml"
                    )
        for condition, keys in spec.conditional_config_deps.items():
            for key in keys:
                checks += 1
                if _config_lookup(config, key) is _MISSING:
                    errors.append(
                        f"{spec.step_id} 在 {condition!r} 下依赖的 {key!r} 不存在于 config.yaml"
                    )
    return checks


def _check_shared_rewrites(
    specs_by_id: Mapping[str, StepRecoverySpec],
    errors: list[str],
) -> int:
    checks = 0
    for spec in specs_by_id.values():
        for rule in spec.shared_rewrites:
            checks += 1
            owner = specs_by_id.get(rule.owner_step)
            fallback = specs_by_id.get(rule.fallback_step)
            rewriter = specs_by_id.get(rule.rewriter_step)
            if owner is None:
                errors.append(f"{spec.step_id} 的共享改写 owner {rule.owner_step!r} 不是已知步骤")
                continue
            if rewriter is None:
                errors.append(f"{spec.step_id} 的共享改写 rewriter {rule.rewriter_step!r} 不是已知步骤")
                continue
            if fallback is None:
                errors.append(f"{spec.step_id} 的共享改写 fallback {rule.fallback_step!r} 不是已知步骤")
            if rule.path not in owner.required_outputs:
                errors.append(f"共享改写 {rule.path} 不在 owner {rule.owner_step} 的必需输出中")
            if rule.path not in rewriter.required_outputs:
                errors.append(f"共享改写 {rule.path} 不在 rewriter {rule.rewriter_step} 的必需输出中")
            if not rule.snapshot_path.startswith(_SNAPSHOT_ROOT.rstrip("/") + "/"):
                errors.append(f"共享改写 {rule.path} 的快照 {rule.snapshot_path} 不在 {_SNAPSHOT_ROOT}/ 下")
            if not rule.snapshot_path.endswith((".xlsx", ".json", ".txt", ".srt")):
                errors.append(f"共享改写 {rule.path} 的快照 {rule.snapshot_path} 缺少文件扩展名")
            if rule.path in rewriter.cleanup_paths:
                errors.append(f"共享改写 {rule.path} 不允许出现在 rewriter {rule.rewriter_step} 的清理清单中")
    return checks


def _check_cache_rules(
    specs_by_id: Mapping[str, StepRecoverySpec],
    config: Mapping[str, Any],
    root: Path,
    errors: list[str],
) -> int:
    checks = 0
    used = _ask_gpt_modules(root)
    for spec in specs_by_id.values():
        modules = {call.split(".", 1)[0] for call in spec.calls if "." in call}
        uses_ask_gpt = bool(modules & used)
        seen_rules: set[tuple[str, str, bool, tuple[str, ...]]] = set()
        for scenario in spec.scenarios or INPUT_SCENARIOS:
            try:
                resolved = _resolve_spec(spec, scenario)
            except ValueError:
                continue
            for rule in resolved.cache_rules:
                checks += 1
                identity = (rule.path, rule.validator, rule.quarantine, tuple(rule.invalidate_on_config))
                if identity in seen_rules:
                    continue
                seen_rules.add(identity)
                if not rule.path.startswith(_GPT_LOG_DIR):
                    errors.append(f"{spec.step_id} 的缓存路径 {rule.path!r} 不在 {_GPT_LOG_DIR} 下")
                if not rule.validator.startswith("json:"):
                    errors.append(f"{spec.step_id} 的缓存校验器 {rule.validator!r} 必须以 json: 开头")
                if not rule.quarantine:
                    errors.append(f"{spec.step_id} 的缓存 {rule.path} 必须隔离半写文件（quarantine=True）")
                for key in rule.invalidate_on_config:
                    checks += 1
                    if _config_lookup(config, key) is _MISSING:
                        errors.append(f"{spec.step_id} 的缓存失效键 {key!r} 不存在于 config.yaml")
            if resolved.skipped:
                continue
            if resolved.cache_rules:
                api_declared = "api" in resolved.config_deps or any(
                    "api" in keys for keys in resolved.conditional_config_deps.values()
                )
                if not api_declared:
                    errors.append(
                        f"{spec.step_id} 在 {scenario!r} 场景使用 LLM 缓存却没有声明 api 配置依赖"
                    )
            elif uses_ask_gpt:
                checks += 1
                errors.append(
                    f"{spec.step_id} 在 {scenario!r} 场景调用了会使用 ask_gpt 的模块 "
                    f"{sorted(modules & used)}，却没有声明 gpt_log 缓存规则"
                )
    return checks


def _check_tts_methods(
    specs_by_id: Mapping[str, StepRecoverySpec],
    root: Path,
    errors: list[str],
) -> int:
    checks = 0
    real = _tts_methods(root)
    for spec in specs_by_id.values():
        if not spec.conditional_config_deps:
            continue
        checks += 1
        declared = set(spec.conditional_config_deps)
        if declared - real:
            errors.append(f"{spec.step_id}.conditional_config_deps 含 tts_main.py 不派发的方法：{sorted(declared - real)}")
        if real - declared:
            errors.append(f"{spec.step_id}.conditional_config_deps 缺少 tts_main.py 派发的方法：{sorted(real - declared)}")
    return checks


def validate_recovery_contract(
    *,
    specs: Mapping[str, tuple[StepRecoverySpec, ...]] | None = None,
    config_text: str | None = None,
    pipeline_source: str | None = None,
    repo: Path | None = None,
) -> RecoveryContractReport:
    """Check every recovery description against the real upstream source.

    ``specs``, ``config_text`` and ``pipeline_source`` exist so that tests can
    inject a single wrong description (a missing SRT, a missing snapshot rule, a
    config.yaml without ``openai_tts.voice``, a rewritten ``get_steps``) and see
    the contract fail; nothing here is imported from ``core``.
    """
    root = repo or repo_root()
    errors: list[str] = []
    notes: list[str] = []
    checks = 0
    configured = dict(specs or RECOVERY_SPECS)

    unknown_stage = sorted(set(configured) - set(_STAGES))
    if unknown_stage:
        errors.append(f"未知 stage：{unknown_stage}")
    for stage in _STAGES:
        if stage not in configured:
            errors.append(f"缺少 stage {stage!r} 的步骤描述")

    by_id = _specs_by_id(configured)
    group_sizes = {stage: len(group) for stage, group in configured.items()}
    checks += 1
    if group_sizes.get("subtitles") != 6 or group_sizes.get("dubbing") != 6:
        errors.append(f"subtitles/dubbing 各应有 6 步（含 finalize），实际 {group_sizes}")

    checks += _check_paths(by_id, root, errors)
    checks += _check_invalidation(by_id, errors)
    checks += _check_scenarios(configured, errors)
    checks += _check_input_deps(by_id, root, errors)

    try:
        text = config_text if config_text is not None else (root / "config.yaml").read_text(encoding="utf-8")
        config = parse_config_text(text)
    except (OSError, PipelineContractError) as exc:
        errors.append(f"无法读取 config.yaml：{type(exc).__name__}: {exc}")
        config = {}
    checks += _check_config_deps(by_id, config, errors)
    checks += _check_shared_rewrites(by_id, errors)
    checks += _check_cache_rules(by_id, config, root, errors)
    try:
        checks += _check_tts_methods(by_id, root, errors)
    except (OSError, SyntaxError) as exc:
        errors.append(f"无法读取 core/tts_backend/tts_main.py：{type(exc).__name__}: {exc}")

    coverage = validate_all_stages(source=pipeline_source, specs=configured)
    checks += 1
    if not coverage.ok:
        for key, report in coverage.reports.items():
            for note in report.notes:
                errors.append(f"pipeline 覆盖 {key}: {note}")
            for label in report.uncovered:
                errors.append(f"pipeline 覆盖 {key}: 未覆盖的步骤 {label!r}")
            for step_id in report.unknown_specs:
                errors.append(f"pipeline 覆盖 {key}: 源码中不存在的 spec {step_id!r}")
        if not coverage.reports:
            notes.append("pipeline 覆盖没有产出任何组合")

    return RecoveryContractReport(
        ok=not errors,
        errors=errors,
        notes=notes,
        checked=checks,
    )


# ---------------------------------------------------------------------------
# Pipeline coverage: a restricted interpreter for the real ``get_steps()``
# ---------------------------------------------------------------------------

_STAGES = ("transcribe", "subtitles", "dubbing", "all")
_PIPELINE_STEP_CONSTANTS = ("SUBTITLE_STEPS", "TRANSCRIBE_STEPS", "DUBBING_STEPS")
_MARKER_CONSTANTS = ("_TEXT_DONE_MARKER", "_AUDIO_DONE_MARKER")
_StepPair = tuple[str, tuple[str, ...]]

#: Every ``(stage, dubbing)`` combination ``get_steps`` can be called with.
_PLAN_COMBINATIONS: tuple[tuple[str, bool], ...] = (
    ("transcribe", False),
    ("transcribe", True),
    ("subtitles", False),
    ("subtitles", True),
    ("dubbing", False),
    ("dubbing", True),
    ("all", False),
    ("all", True),
)


@dataclass(frozen=True)
class StepDescriptor:
    """One step as the simulated ``get_steps()`` builds it.

    ``calls`` are the upstream ``module.function`` names; the finalize steps
    carry ``done_marker`` instead and ``clear_marker`` is the stage marker
    ``core/pipeline.py:133-135`` deletes on the first step of a group.
    """

    label: str
    calls: tuple[str, ...] = ()
    done_marker: str | None = None
    clear_marker: str | None = None


@dataclass(frozen=True)
class _Partial:
    """A ``partial(_execute, ...)`` / ``partial(_finish, ...)`` call, not executed."""

    func: str
    args: tuple[Any, ...] = ()


class _PlanReturn(Exception):
    """Internal control flow of the ``return`` statement of ``get_steps``."""

    def __init__(self, value: Any) -> None:
        self.value = value


def _pipeline_path() -> Path:
    return repo_root() / "core" / "pipeline.py"


def _models_path() -> Path:
    return repo_root() / "core" / "utils" / "models.py"


def _eval_step_node(node: ast.AST, names: Mapping[str, Any]) -> Any:
    """A tiny evaluator for the literal subset used by the step constants.

    ``ast.literal_eval`` handles ``SUBTITLE_STEPS`` and ``DUBBING_STEPS`` but
    not ``TRANSCRIBE_STEPS = SUBTITLE_STEPS[:2] + [...]``.  This evaluator adds
    Name lookups, slices and ``+`` only; it never executes upstream code.
    """
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        pass
    if isinstance(node, ast.Name):
        if node.id not in names:
            raise KeyError(node.id)
        return names[node.id]
    if isinstance(node, ast.List):
        return [_eval_step_node(element, names) for element in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_step_node(element, names) for element in node.elts)
    if isinstance(node, ast.Subscript):
        value = _eval_step_node(node.value, names)
        slice_node = node.slice
        if isinstance(slice_node, ast.Slice):
            lower = _eval_step_node(slice_node.lower, names) if slice_node.lower is not None else None
            upper = _eval_step_node(slice_node.upper, names) if slice_node.upper is not None else None
            if slice_node.step is not None:
                raise ValueError("步骤常量切片不支持 step")
            return value[lower:upper]
        index = _eval_step_node(slice_node, names)
        return value[index]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _eval_step_node(node.left, names) + _eval_step_node(node.right, names)
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue) and value.format_spec is None:
                parts.append(str(_eval_step_node(value.value, names)))
            else:
                raise ValueError("f-string 只支持简单插值")
        return "".join(parts)
    raise ValueError(f"无法静态求值的节点：{type(node).__name__}")


def _normalize_steps(name: str, raw: Any) -> tuple[_StepPair, ...]:
    if not isinstance(raw, (list, tuple)):
        raise PipelineContractError(f"{name} 不是步骤序列：{type(raw).__name__}")
    steps: list[_StepPair] = []
    for item in raw:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise PipelineContractError(f"{name} 中存在不是 (label, calls) 的步骤：{item!r}")
        label, calls = item
        if not isinstance(label, str):
            raise PipelineContractError(f"{name} 的步骤 label 不是字符串：{label!r}")
        if isinstance(calls, str):
            calls = (calls,)
        if not isinstance(calls, (tuple, list)) or not all(isinstance(call, str) for call in calls):
            raise PipelineContractError(f"{name}.{label} 的 calls 不是字符串序列：{calls!r}")
        steps.append((label, tuple(calls)))
    return tuple(steps)


def _read_step_literals(
    source: str | Path,
    overrides: Mapping[str, Sequence[Sequence[Any]]] | None = None,
) -> dict[str, tuple[_StepPair, ...]]:
    """Read the three step constants of ``core/pipeline.py`` without importing it.

    ``source`` is the file or its text; ``overrides`` injects a fake literal
    (used by the counterexample tests) before the dependent constants are
    evaluated, exactly as if the source had changed.  Only known step constant
    names are accepted.
    """
    text = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
    tree = ast.parse(text)
    nodes: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in _PIPELINE_STEP_CONSTANTS:
                    nodes[target.id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in _PIPELINE_STEP_CONSTANTS and node.value is not None:
                nodes[node.target.id] = node.value

    values: dict[str, Any] = {}
    if overrides:
        unknown = set(overrides) - set(_PIPELINE_STEP_CONSTANTS)
        if unknown:
            raise PipelineContractError(f"steps 覆盖包含未知步骤常量：{sorted(unknown)}")
        for name in _PIPELINE_STEP_CONSTANTS:
            if name in overrides:
                # Keep a list so that ``SUBTITLE_STEPS[:2] + [...]`` behaves as
                # in the source (Python forbids tuple + list).
                values[name] = list(_normalize_steps(name, overrides[name]))

    pending = {name: node for name, node in nodes.items() if name not in values}
    while pending:
        progressed = False
        for name in list(pending):
            try:
                raw = _eval_step_node(pending[name], values)
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            values[name] = raw
            del pending[name]
            progressed = True
        if not progressed:
            break
    if pending:
        raise PipelineContractError(
            f"无法静态解析步骤常量：{', '.join(sorted(pending))}"
        )
    missing = [name for name in _PIPELINE_STEP_CONSTANTS if name not in values]
    if missing:
        raise PipelineContractError(f"缺少步骤常量：{', '.join(missing)}")
    return {name: _normalize_steps(name, values[name]) for name in _PIPELINE_STEP_CONSTANTS}


def _read_marker_values() -> dict[str, str]:
    tree = ast.parse(_models_path().read_text(encoding="utf-8"), str(_models_path()))
    values: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in _MARKER_CONSTANTS:
                    try:
                        value = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        continue
                    if isinstance(value, str):
                        values[target.id] = value
    return values


class _PlanExecutor:
    """Execute the statement shapes ``get_steps()`` really uses, nothing else.

    Every unrecognised statement, expression or call raises
    :class:`PipelineContractError`: a plan this interpreter cannot read must
    make the coverage check fail instead of being silently skipped.
    """

    def __init__(self, env: Mapping[str, Any]) -> None:
        self.env: dict[str, Any] = dict(env)

    # -- statements --------------------------------------------------------

    def run(self, function: ast.FunctionDef) -> list[StepDescriptor]:
        try:
            for statement in function.body:
                self._exec(statement)
        except _PlanReturn as returned:
            return self._descriptors(returned.value)
        raise PipelineContractError(f"{function.name}() 没有 return 语句")

    def _descriptors(self, value: Any) -> list[StepDescriptor]:
        if not isinstance(value, (list, tuple)):
            raise PipelineContractError(f"get_steps 返回了 {type(value).__name__}，应为步骤列表")
        steps: list[StepDescriptor] = []
        for item in value:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise PipelineContractError(f"get_steps 返回了不是 (label, call) 的步骤：{item!r}")
            steps.append(_descriptor(item[0], item[1]))
        return steps

    def _exec(self, statement: ast.stmt) -> None:
        if isinstance(statement, ast.Expr):
            value = statement.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                return
            if isinstance(value, ast.Call):
                self._exec_call(value)
                return
            raise PipelineContractError(f"get_steps 中有无法识别的表达式语句：{ast.unparse(statement)}")
        if isinstance(statement, ast.Assign):
            if len(statement.targets) != 1:
                raise PipelineContractError(f"get_steps 中有多目标赋值：{ast.unparse(statement)}")
            self._bind(statement.targets[0], self._eval(statement.value))
            return
        if isinstance(statement, ast.AnnAssign):
            if statement.value is None:
                raise PipelineContractError(f"get_steps 中有无值的类型声明：{ast.unparse(statement)}")
            self._bind(statement.target, self._eval(statement.value))
            return
        if isinstance(statement, ast.If):
            branch = statement.body if self._eval(statement.test) else statement.orelse
            for child in branch:
                self._exec(child)
            return
        if isinstance(statement, ast.Raise):
            raise PipelineContractError(f"get_steps 拒绝了当前参数：{ast.unparse(statement)}")
        if isinstance(statement, ast.For):
            for item in self._eval(statement.iter):
                self._bind(statement.target, item)
                for child in statement.body:
                    self._exec(child)
            return
        if isinstance(statement, ast.Return):
            raise _PlanReturn(self._eval(statement.value))
        raise PipelineContractError(f"get_steps 中有无法识别的语句：{ast.unparse(statement)}")

    def _exec_call(self, call: ast.Call) -> None:
        if not isinstance(call.func, ast.Attribute) or not isinstance(call.func.value, ast.Name):
            raise PipelineContractError(f"get_steps 中有无法识别的调用：{ast.unparse(call)}")
        name = call.func.value.id
        method = call.func.attr
        target = self.env.get(name)
        if not isinstance(target, list):
            raise PipelineContractError(f"get_steps 对未定义的列表 {name!r} 调用 {method}()")
        if len(call.args) != 1 or call.keywords:
            raise PipelineContractError(f"get_steps 的 {name}.{method}() 只支持一个位置参数")
        if method == "append":
            target.append(self._eval(call.args[0]))
            return
        if method == "extend":
            produced = self._eval(call.args[0])
            if not isinstance(produced, (list, tuple)):
                raise PipelineContractError(f"get_steps 的 {name}.extend() 参数不是序列：{produced!r}")
            target.extend(produced)
            return
        raise PipelineContractError(f"get_steps 使用了无法静态解释的方法 {name}.{method}()")

    # -- expressions -------------------------------------------------------

    def _eval(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise PipelineContractError(f"get_steps 引用了未登记的名字 {node.id!r}")
            return self.env[node.id]
        if isinstance(node, ast.Tuple):
            return tuple(self._eval(element) for element in node.elts)
        if isinstance(node, ast.List):
            return [self._eval(element) for element in node.elts]
        if isinstance(node, ast.Set):
            return {self._eval(element) for element in node.elts}
        if isinstance(node, ast.Dict):
            return {
                self._eval(key): self._eval(value)
                for key, value in zip(node.keys, node.values)
            }
        if isinstance(node, ast.IfExp):
            return self._eval(node.body) if self._eval(node.test) else self._eval(node.orelse)
        if isinstance(node, ast.BoolOp):
            result: Any = None
            for value in node.values:
                result = self._eval(value)
                if isinstance(node.op, ast.And) and not result:
                    return result
                if isinstance(node.op, ast.Or) and result:
                    return result
            return result
        if isinstance(node, ast.Compare):
            return self._eval_compare(node)
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            return self._eval_comprehension(node)
        if isinstance(node, ast.Call):
            return self._eval_call(node)
        raise PipelineContractError(f"get_steps 中有无法静态求值的表达式：{ast.unparse(node)}")

    def _eval_compare(self, node: ast.Compare) -> bool:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise PipelineContractError(f"get_steps 的比较无法静态求值：{ast.unparse(node)}")
        left = self._eval(node.left)
        right = self._eval(node.comparators[0])
        operator = node.ops[0]
        if isinstance(operator, ast.Eq):
            return left == right
        if isinstance(operator, ast.NotEq):
            return left != right
        if isinstance(operator, ast.In):
            return left in right
        if isinstance(operator, ast.NotIn):
            return left not in right
        raise PipelineContractError(f"get_steps 的比较无法静态求值：{ast.unparse(node)}")

    def _eval_call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name):
            raise PipelineContractError(f"get_steps 调用了无法静态解释的对象：{ast.unparse(node)}")
        if node.keywords:
            raise PipelineContractError(f"get_steps 的调用使用了关键字参数：{ast.unparse(node)}")
        name = node.func.id
        if name == "partial":
            if not node.args or not isinstance(node.args[0], ast.Name):
                raise PipelineContractError(f"get_steps 的 partial() 缺少函数名：{ast.unparse(node)}")
            return _Partial(node.args[0].id, tuple(self._eval(argument) for argument in node.args[1:]))
        if name == "enumerate":
            if len(node.args) != 1:
                raise PipelineContractError(f"get_steps 的 enumerate() 参数个数不对：{ast.unparse(node)}")
            return list(enumerate(self._eval(node.args[0])))
        raise PipelineContractError(f"get_steps 调用了无法静态解释的函数：{ast.unparse(node)}")

    def _eval_comprehension(self, node: ast.ListComp | ast.GeneratorExp) -> list[Any]:
        if len(node.generators) != 1:
            raise PipelineContractError("get_steps 的推导式只能有一个 for 子句")
        generator = node.generators[0]
        if generator.is_async or generator.ifs:
            raise PipelineContractError("get_steps 的推导式不支持 async 或 if 子句")
        source = self._eval(generator.iter)
        names = _target_names(generator.target)
        saved = {name: self.env.get(name, _MISSING) for name in names}
        produced: list[Any] = []
        try:
            for item in source:
                self._bind(generator.target, item)
                produced.append(self._eval(node.elt))
        finally:
            for name, previous in saved.items():
                if previous is _MISSING:
                    self.env.pop(name, None)
                else:
                    self.env[name] = previous
        return produced

    def _bind(self, target: ast.AST, value: Any) -> None:
        if isinstance(target, ast.Name):
            self.env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(value, (tuple, list)) or len(value) != len(target.elts):
                raise PipelineContractError(f"get_steps 的解包失败：{ast.unparse(target)} = {value!r}")
            for child, item in zip(target.elts, value):
                self._bind(child, item)
            return
        raise PipelineContractError(f"get_steps 的赋值目标无法静态解释：{ast.unparse(target)}")


def _target_names(target: ast.AST) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        names: list[str] = []
        for child in target.elts:
            names.extend(_target_names(child))
        return names
    return []


def _descriptor(label: Any, value: Any) -> StepDescriptor:
    if not isinstance(label, str):
        raise PipelineContractError(f"get_steps 的步骤 label 不是字符串：{label!r}")
    if not isinstance(value, _Partial):
        raise PipelineContractError(f"get_steps 的步骤 {label!r} 不是 partial(...)：{value!r}")
    if value.func == "_execute":
        if not value.args:
            raise PipelineContractError(f"get_steps 的步骤 {label!r} 的 partial(_execute) 没有 calls")
        calls = value.args[0]
        if isinstance(calls, str):
            calls = (calls,)
        if not isinstance(calls, (tuple, list)) or not all(isinstance(call, str) for call in calls):
            raise PipelineContractError(f"get_steps 的步骤 {label!r} 的 calls 不是字符串序列：{calls!r}")
        clear = value.args[1] if len(value.args) > 1 else None
        return StepDescriptor(label, tuple(calls), None, clear if isinstance(clear, str) else None)
    if value.func == "_finish":
        if len(value.args) != 1 or not isinstance(value.args[0], str):
            raise PipelineContractError(f"get_steps 的 finalize 步骤 {label!r} 的 marker 不是字符串")
        return StepDescriptor(label, (), value.args[0], None)
    raise PipelineContractError(f"get_steps 的步骤 {label!r} 使用了未知执行函数 partial({value.func}, ...)")


def _find_function(tree: ast.Module, name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise PipelineContractError(f"core/pipeline.py 中找不到函数 {name}()")


def _parameter_values(function: ast.FunctionDef) -> dict[str, Any]:
    """The literal defaults of ``get_steps``; ``stage``/``dubbing`` are bound later."""
    arguments = function.args
    if arguments.vararg or arguments.kwarg:
        raise PipelineContractError("get_steps 的签名出现 *args/**kwargs，需要人工复核")
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults: list[ast.AST | None] = [None] * (len(positional) - len(arguments.defaults))
    defaults.extend(arguments.defaults)
    values: dict[str, Any] = {}
    for parameter, default in zip(positional, defaults):
        if default is None:
            raise PipelineContractError(f"get_steps 的形参 {parameter.arg!r} 没有默认值")
        try:
            values[parameter.arg] = ast.literal_eval(default)
        except (ValueError, TypeError):
            raise PipelineContractError(
                f"get_steps 的形参默认值不是字面量：{parameter.arg}={ast.unparse(default)}"
            ) from None
    for parameter, default in zip(arguments.kwonlyargs, arguments.kw_defaults):
        if default is None:
            raise PipelineContractError(f"get_steps 的关键字形参 {parameter.arg!r} 没有默认值")
        values[parameter.arg] = ast.literal_eval(default)
    return values


def _simulate_get_steps(
    source_text: str,
    overrides: Mapping[str, Sequence[Sequence[Any]]] | None = None,
) -> dict[tuple[str, bool], tuple[StepDescriptor, ...]]:
    """Run the real ``get_steps()`` body as a restricted AST program.

    Returns the plan for all eight ``(stage, dubbing)`` combinations, including
    the three where ``dubbing=True`` is ignored by ``get_steps()`` for a
    non-``all`` stage.  Any statement shape this interpreter does not know (an
    inline ``build_steps()``, a new helper, a condition it cannot evaluate)
    raises :class:`PipelineContractError` instead of being skipped.
    """
    tree = ast.parse(source_text)
    literals = _read_step_literals(source_text, overrides)
    markers = _read_marker_values()
    function = _find_function(tree, "get_steps")
    defaults = _parameter_values(function)
    plans: dict[tuple[str, bool], tuple[StepDescriptor, ...]] = {}
    for stage, dubbing in _PLAN_COMBINATIONS:
        env: dict[str, Any] = dict(literals)
        env.update(markers)
        env.update(defaults)
        env["stage"] = stage
        env["dubbing"] = dubbing
        executor = _PlanExecutor(env)
        try:
            steps = executor.run(function)
        except PipelineContractError as exc:
            raise PipelineContractError(
                f"get_steps(stage={stage!r}, dubbing={dubbing}) 无法静态解释：{exc}"
            ) from exc
        plans[(stage, dubbing)] = tuple(steps)
    return plans


def _specs_for(
    specs: Mapping[str, tuple[StepRecoverySpec, ...]],
    stage: str,
    dubbing: bool,
) -> tuple[StepRecoverySpec, ...]:
    if stage == "all":
        # get_steps("all", dubbing=False) omits the dubbing branch entirely.
        return specs["all"] if dubbing else specs["subtitles"]
    return specs[stage]


@dataclass(frozen=True)
class CoverageReport:
    """Result of :func:`validate_pipeline_coverage`.

    ``uncovered`` holds upstream labels that have no matching spec (this is
    the "new upstream step without a recovery description" case, which must
    make ``ok`` False).  ``unknown_specs`` holds spec ``step_id`` values that
    the current upstream plan no longer contains.  ``marker_specs`` lists the
    finalize step ids found in the spec.
    """

    ok: bool
    stage: str
    uncovered: list[str] = field(default_factory=list)
    unknown_specs: list[str] = field(default_factory=list)
    marker_specs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            f"pipeline 恢复覆盖（stage={self.stage}）",
            f"  结果: {'通过' if self.ok else '失败'}",
            f"  uncovered: {len(self.uncovered)}",
            f"  unknown_specs: {len(self.unknown_specs)}",
            f"  marker_specs: {', '.join(self.marker_specs) if self.marker_specs else '(none)'}",
        ]
        for title, entries in (("未覆盖步骤", self.uncovered), ("多余 spec", self.unknown_specs)):
            if entries:
                lines.append(f"{title}:")
                lines.extend(f"  - {entry}" for entry in entries)
        if self.notes:
            lines.append("说明:")
            lines.extend(f"  - {note}" for note in self.notes)
        return "\n".join(lines)


@dataclass(frozen=True)
class AllStagesCoverageReport:
    """Aggregate of :func:`validate_pipeline_coverage` for every stage."""

    ok: bool
    reports: Mapping[str, CoverageReport]

    def render(self) -> str:
        lines = [f"全部 stage 恢复覆盖：{'通过' if self.ok else '失败'}"]
        for key, report in self.reports.items():
            lines.append(f"[{key}] ok={report.ok}")
            lines.append(report.render())
        return "\n".join(lines)


def validate_pipeline_coverage(
    stage: str = "subtitles",
    dubbing: bool = False,
    source: str | None = None,
    *,
    steps: Mapping[str, Sequence[Sequence[Any]]] | None = None,
    specs: Mapping[str, tuple[StepRecoverySpec, ...]] | None = None,
) -> CoverageReport:
    """Cross-check :data:`RECOVERY_SPECS` against the real ``get_steps()``.

    ``source`` replaces the ``core/pipeline.py`` text and ``steps`` one or more
    step constants, so a test can show that an injected upstream step or a
    changed plan makes the report fail.
    """
    if stage not in _STAGES:
        raise ValueError(f"未知 stage：{stage!r}（只支持 {', '.join(_STAGES)}）")

    recovery = dict(specs or RECOVERY_SPECS)
    try:
        source_text = source if source is not None else _pipeline_path().read_text(encoding="utf-8")
        plans = _simulate_get_steps(source_text, steps)
    except (OSError, SyntaxError, PipelineContractError) as exc:
        return CoverageReport(
            ok=False,
            stage=stage,
            notes=[f"无法读取上游步骤契约：{type(exc).__name__}: {exc}"],
        )

    expected = plans.get((stage, bool(dubbing)))
    if expected is None:
        return CoverageReport(
            ok=False,
            stage=stage,
            notes=[f"get_steps 没有为 (stage={stage!r}, dubbing={bool(dubbing)}) 生成步骤"],
        )

    notes: list[str] = []
    specs_group = _specs_for(recovery, stage, dubbing) if stage in recovery else ()
    by_label: dict[str, StepRecoverySpec] = {}
    duplicate_label = False
    for spec in specs_group:
        if spec.label in by_label:
            duplicate_label = True
            notes.append(f"spec label 重复：{spec.label!r}（step_id={spec.step_id}）")
        by_label[spec.label] = spec

    uncovered: list[str] = []
    expected_labels = [step.label for step in expected]
    expected_label_set = set(expected_labels)
    for step in expected:
        spec = by_label.get(step.label)
        if spec is None:
            uncovered.append(step.label)
            continue
        if spec.calls != step.calls:
            uncovered.append(f"{step.label}（calls）")
            notes.append(
                f"步骤 {step.label!r} 的 calls 与源码不一致：源码 {step.calls}，spec {spec.calls}"
            )
        if step.done_marker is not None and spec.done_marker != step.done_marker:
            uncovered.append(f"{step.label}（done_marker）")
            notes.append(
                f"finalize 步骤 {step.label!r} 的 done_marker：源码 {step.done_marker!r}，"
                f"spec {spec.done_marker!r}"
            )
        if step.done_marker is None and spec.done_marker is not None:
            notes.append(f"普通步骤 {step.label!r} 在 spec 中带有 done_marker={spec.done_marker!r}")

    unknown_specs = [
        spec.step_id for spec in specs_group if spec.label not in expected_label_set
    ]
    spec_order = [spec.label for spec in specs_group if spec.label in expected_label_set]
    expected_order = [label for label in expected_labels if label in by_label]
    if spec_order != expected_order:
        uncovered.append("（步骤顺序）")
        notes.append(f"spec 顺序与源码不一致：源码 {expected_order}，spec {spec_order}")

    marker_specs = [spec.step_id for spec in specs_group if spec.done_marker is not None]
    if not marker_specs and stage != "transcribe":
        notes.append("spec 中没有 finalize marker 步骤")
    if stage != "transcribe" and not any(step.done_marker is not None for step in expected):
        uncovered.append("（finalize marker）")
        notes.append(
            "源码计划里没有 finalize 步骤：core/pipeline.py:163 的 "
            "steps.append((final_label, partial(_finish, marker))) 缺失或被改写"
        )

    return CoverageReport(
        ok=not uncovered and not unknown_specs and not duplicate_label,
        stage=stage,
        uncovered=uncovered,
        unknown_specs=unknown_specs,
        marker_specs=marker_specs,
        notes=notes,
    )


def validate_all_stages(
    source: str | None = None,
    *,
    steps: Mapping[str, Sequence[Sequence[Any]]] | None = None,
    specs: Mapping[str, tuple[StepRecoverySpec, ...]] | None = None,
) -> AllStagesCoverageReport:
    """Run :func:`validate_pipeline_coverage` for every ``(stage, dubbing)`` pair."""
    cases: tuple[tuple[str, str, bool], ...] = (
        ("transcribe", "transcribe", False),
        ("subtitles", "subtitles", False),
        ("dubbing", "dubbing", False),
        ("all:dubbing=true", "all", True),
        ("all:dubbing=false", "all", False),
    )
    reports: dict[str, CoverageReport] = {}
    for key, stage, dubbing in cases:
        try:
            reports[key] = validate_pipeline_coverage(
                stage, dubbing=dubbing, steps=steps, source=source, specs=specs
            )
        except (OSError, SyntaxError, PipelineContractError) as exc:
            reports[key] = CoverageReport(
                ok=False,
                stage=stage,
                notes=[f"无法读取上游步骤契约：{type(exc).__name__}: {exc}"],
            )
    return AllStagesCoverageReport(ok=all(report.ok for report in reports.values()), reports=reports)
