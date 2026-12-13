"""Contract tests for :mod:`vl_server.compat`.

Everything here is offline: the static checker parses ``core/**.py`` with
``ast``, and no ``core.*`` module is imported (which would need torch, whisper,
demucs, rich, streamlit and so on).
"""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from vl_server import compat  # noqa: E402

PIPELINE = REPO / "core" / "pipeline.py"
MODELS = REPO / "core" / "utils" / "models.py"
CONFIG = REPO / "config.yaml"
GEN_SUB = REPO / "core" / "_6_gen_sub.py"

#: The six generated SRTs of ``core/_6_gen_sub.py:11-21,176-190``.
SIX_SRTS = (
    "output/src.srt",
    "output/trans.srt",
    "output/src_trans.srt",
    "output/trans_src.srt",
    "output/audio/src_subs_for_audio.srt",
    "output/audio/trans_subs_for_audio.srt",
)


def _source_path(module: str) -> Path:
    return REPO / (module.replace(".", "/") + ".py")


def _literal_assignments(path: Path, names: set[str]) -> dict[str, object]:
    tree = ast.parse(path.read_text(encoding="utf-8"), str(path))
    values: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    values[target.id] = ast.literal_eval(node.value)
    return values


def _module_strings(path: Path) -> dict[str, str]:
    """Every top level string constant of one module, f-strings of names included."""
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
            value = compat._eval_step_node(node.value, values)
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(value, str):
            for target in targets:
                values[target.id] = value
    return values


def _source_params(module: str, function: str) -> tuple[str, ...]:
    tree = ast.parse(_source_path(module).read_text(encoding="utf-8"), str(_source_path(module)))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function:
            args = node.args
            return tuple(
                argument.arg
                for argument in (*args.posonlyargs, *args.args, *args.kwonlyargs)
            )
    raise AssertionError(f"{module}.{function} 不在源码顶层")


def _function_info(source: str, function: str) -> compat._FunctionInfo:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == function:
            return compat._function_params(node)
    raise AssertionError(f"{function} 不在源码顶层")


def _symbol(module: str, name: str) -> compat.UpstreamSymbol:
    by_key = {(symbol.module, symbol.name): symbol for symbol in compat.UPSTREAM_SYMBOLS}
    return by_key[(module, name)]


def _steps(stage: str, scenario: str = "video", dubbing: bool = False) -> dict[str, compat.ResolvedStep]:
    return {step.step_id: step for step in compat.resolve_specs(stage, dubbing, scenario)}


def _replace_spec(
    target: compat.StepRecoverySpec,
    replacement: compat.StepRecoverySpec,
) -> dict[str, tuple[compat.StepRecoverySpec, ...]]:
    """A full spec mapping with one step description replaced (for failure tests)."""
    return {
        stage: tuple(
            replacement if spec.step_id == target.step_id else spec for spec in group
        )
        for stage, group in compat.RECOVERY_SPECS.items()
    }


def _contract_errors(**kwargs) -> list[str]:
    report = compat.validate_recovery_contract(**kwargs)
    assert report.ok is False
    assert report.errors
    return report.errors


def _subprocess_env() -> dict[str, str]:
    import os

    env = {key: value for key, value in os.environ.items() if key != "VL_API_TOKEN"}
    env["VL_SERVER_NO_REEXEC"] = "1"
    return env


def _core_modules() -> set[str]:
    return {name for name in sys.modules if name == "core" or name.startswith("core.")}


def test_importing_compat_never_imports_core_or_reads_config():
    """Import in a fresh interpreter while every config.yaml open would explode."""
    script = r"""
import builtins
import json
import sys

real_open = builtins.open
config_reads = []


def guarded(file, *args, **kwargs):
    try:
        name = str(file).replace("\\", "/")
    except Exception:  # pragma: no cover - file objects still work below
        name = ""
    if name == "config.yaml" or name.endswith("/config.yaml"):
        config_reads.append(name)
        raise AssertionError("vl_server.compat 顶层读取了 config.yaml")
    return real_open(file, *args, **kwargs)


builtins.open = guarded
try:
    import vl_server.compat  # noqa: F401
finally:
    builtins.open = real_open

core_modules = sorted(name for name in sys.modules if name == "core" or name.startswith("core."))
print(json.dumps({"core": core_modules, "config_reads": config_reads}))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=120,
        env=_subprocess_env(),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    assert payload["core"] == []
    assert payload["config_reads"] == []


def test_compat_top_level_imports_are_stdlib_only():
    tree = ast.parse((REPO / "vl_server" / "compat.py").read_text(encoding="utf-8"))
    imported: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.append(node.module or "")
    assert imported, "compat.py 顶层应当有标准库导入"
    assert all(not name.startswith("core") for name in imported), imported


def test_static_symbol_report_is_ok_and_covers_the_contract():
    assert _core_modules() == set()
    report = compat.verify_symbols("static")
    assert _core_modules() == set()
    assert report.ok, report.render()
    assert report.missing == []
    assert report.signature_mismatches == []
    assert report.unavailable == []
    assert report.mode == "static"
    assert report.checked == len(compat.UPSTREAM_SYMBOLS) >= 45

    inventory = {(symbol.module, symbol.name) for symbol in compat.UPSTREAM_SYMBOLS}
    assert len(inventory) == len(compat.UPSTREAM_SYMBOLS)
    assert len({symbol.module for symbol in compat.UPSTREAM_SYMBOLS}) == 12

    for symbol in compat.UPSTREAM_SYMBOLS:
        assert (symbol.module, symbol.name) in inventory
        assert symbol.kind in {"function", "class", "constant"}
        assert _source_path(symbol.module).is_file()


def test_static_signatures_match_source_exactly():
    first = compat.verify_symbols("static")
    second = compat.verify_symbols("static")
    assert (first.ok, first.checked, first.missing, first.signature_mismatches) == (
        second.ok,
        second.checked,
        second.missing,
        second.signature_mismatches,
    )

    by_key = {(symbol.module, symbol.name): symbol for symbol in compat.UPSTREAM_SYMBOLS}
    checked = (
        ("core.pipeline", "get_steps"),
        ("core.pipeline", "translation_error"),
        ("core._1_ytdlp", "is_audio_only_input"),
        ("core._1_ytdlp", "sanitize_filename"),
        ("core._1_ytdlp", "write_input_manifest"),
        ("core.utils.config_utils", "update_key"),
    )
    for module, name in checked:
        assert by_key[(module, name)].params == _source_params(module, name)

    assert by_key[("core.pipeline", "get_steps")].params == ("stage", "dubbing")
    assert by_key[("core.pipeline", "translation_error")].params == ("source", "translation")
    assert by_key[("core._1_ytdlp", "write_input_manifest")].params == (
        "media_file",
        "media_type",
        "save_path",
        "subtitle_file",
    )
    assert by_key[("core._1_ytdlp", "sanitize_filename")].params == ("filename",)
    assert by_key[("core._1_ytdlp", "is_audio_only_input")].params == ("save_path",)
    assert all(symbol.keyword_only == () for symbol in compat.UPSTREAM_SYMBOLS)


def test_accessor_signatures_mirror_the_upstream_symbols():
    by_key = {(symbol.module, symbol.name): symbol for symbol in compat.UPSTREAM_SYMBOLS}
    wrappers = {
        ("core.pipeline", "get_steps"): compat.get_steps,
        ("core.pipeline", "translation_error"): compat.translation_error,
        ("core.utils.decorator", "check_file_exists"): compat.check_file_exists,
        ("core.utils.config_utils", "update_key"): compat.update_key,
        ("core._1_ytdlp", "download_video_ytdlp"): compat.download_video_ytdlp,
        ("core._1_ytdlp", "write_input_manifest"): compat.write_input_manifest,
        ("core._2_import_subtitles", "add_input_subtitles"): compat.add_input_subtitles,
        ("core.st_utils.tts_settings", "configured_keys"): compat.configured_keys,
        ("core.utils.subtitle_style", "to_hex_color"): compat.to_hex_color,
        ("core.utils.onekeycleanup", "cleanup"): compat.cleanup,
    }
    for key, wrapper in wrappers.items():
        signature_names = tuple(
            parameter.name for parameter in inspect.signature(wrapper).parameters.values()
        )
        assert signature_names == by_key[key].params, key


def test_recovery_specs_follow_the_real_pipeline_labels_and_markers():
    assert _core_modules() == set()
    report = compat.validate_all_stages()
    assert _core_modules() == set()
    assert report.ok, report.render()

    literals = _literal_assignments(PIPELINE, {"SUBTITLE_STEPS", "DUBBING_STEPS"})
    models = _literal_assignments(
        MODELS,
        {
            "_2_CLEANED_CHUNKS",
            "_RAW_AUDIO_FILE",
            "_3_1_SPLIT_BY_NLP",
            "_3_2_SPLIT_BY_MEANING",
            "_TEXT_DONE_MARKER",
            "_AUDIO_DONE_MARKER",
        },
    )

    subtitles = compat.RECOVERY_SPECS["subtitles"]
    assert len(subtitles) == 6 == len(literals["SUBTITLE_STEPS"]) + 1
    assert [spec.label for spec in subtitles][:5] == [
        label for label, _ in literals["SUBTITLE_STEPS"]
    ]
    assert [spec.calls for spec in subtitles][:5] == [
        tuple(calls) for _, calls in literals["SUBTITLE_STEPS"]
    ]
    assert subtitles[-1].label == "Finalize subtitle outputs"
    assert subtitles[-1].calls == ()
    assert subtitles[-1].done_marker == models["_TEXT_DONE_MARKER"]
    assert subtitles[0].required_outputs == (
        models["_2_CLEANED_CHUNKS"],
        models["_RAW_AUDIO_FILE"],
    )
    assert subtitles[1].required_outputs == (
        models["_3_1_SPLIT_BY_NLP"],
        models["_3_2_SPLIT_BY_MEANING"],
    )

    dubbing = compat.RECOVERY_SPECS["dubbing"]
    assert len(dubbing) == 6 == len(literals["DUBBING_STEPS"]) + 1
    assert [spec.label for spec in dubbing][:5] == [
        label for label, _ in literals["DUBBING_STEPS"]
    ]
    assert [spec.calls for spec in dubbing][:5] == [
        tuple(calls) for _, calls in literals["DUBBING_STEPS"]
    ]
    assert dubbing[-1].label == "Finalize dubbing outputs"
    assert dubbing[-1].calls == ()
    assert dubbing[-1].done_marker == models["_AUDIO_DONE_MARKER"]

    assert [spec.label for spec in compat.RECOVERY_SPECS["transcribe"]] == [
        label for label, _ in literals["SUBTITLE_STEPS"][:2]
    ] + ["Generate subtitle files"]
    assert len(compat.RECOVERY_SPECS["all"]) == 12


def test_a_new_upstream_step_is_not_silently_accepted():
    literals = _literal_assignments(PIPELINE, {"SUBTITLE_STEPS", "DUBBING_STEPS"})
    fake_subtitles = [
        *literals["SUBTITLE_STEPS"],
        ("A brand new upstream step", ("_99_new_module.new_step",)),
    ]
    report = compat.validate_pipeline_coverage(
        "subtitles", steps={"SUBTITLE_STEPS": fake_subtitles}
    )
    assert report.ok is False
    assert "A brand new upstream step" in report.uncovered
    assert "finalize_subtitles" in report.marker_specs

    fake_dubbing = [
        *literals["DUBBING_STEPS"],
        ("A brand new dubbing step", ("_99_new_module.new_dub_step",)),
    ]
    dubbing_report = compat.validate_pipeline_coverage(
        "dubbing", steps={"DUBBING_STEPS": fake_dubbing}
    )
    assert dubbing_report.ok is False
    assert "A brand new dubbing step" in dubbing_report.uncovered


def test_missing_symbol_raises_compat_import_error(monkeypatch):
    fake_name = "vl_compat_fake_upstream_module"
    fake_module = types.ModuleType(fake_name)
    fake_module.present = object()
    monkeypatch.setitem(sys.modules, fake_name, fake_module)

    with pytest.raises(compat.CompatImportError) as caught:
        compat._symbol(fake_name, "absent_symbol")

    message = str(caught.value)
    assert fake_name in message
    assert "absent_symbol" in message
    assert caught.value.module == fake_name
    assert caught.value.symbol == "absent_symbol"
    assert isinstance(caught.value.cause, AttributeError)

    with pytest.raises(compat.CompatImportError) as missing_module:
        compat._upstream_module("vl_compat_definitely_missing_module")
    assert isinstance(missing_module.value.cause, ImportError)
    assert "vl_compat_definitely_missing_module" in str(missing_module.value)

    with pytest.raises(compat.CompatImportError) as missing_symbol_in_module:
        compat._symbol("vl_compat_definitely_missing_module", "wanted_symbol")
    assert isinstance(missing_symbol_in_module.value.cause, ImportError)
    assert "vl_compat_definitely_missing_module.wanted_symbol" in str(
        missing_symbol_in_module.value
    )


# ---------------------------------------------------------------------------
# 1. The six SRTs are required outputs with an alignment rule each
# ---------------------------------------------------------------------------


def test_six_srt_outputs_are_required_and_aligned():
    split = compat._S_SPLIT_SUBTITLES
    assert compat._SPLIT_SUB in split.required_outputs
    assert compat._REMERGED in split.required_outputs
    assert set(SIX_SRTS) <= set(split.required_outputs)
    assert not (set(SIX_SRTS) & set(split.optional_outputs))
    assert len(split.alignment) == 6
    assert {rule.srt_path for rule in split.alignment} == set(SIX_SRTS)
    steps = _steps("subtitles")
    assert set(SIX_SRTS) <= set(steps["split_subtitles"].required_outputs)


def test_alignment_rules_match_the_gen_sub_output_tables():
    display = _literal_assignments(GEN_SUB, {"SUBTITLE_OUTPUT_CONFIGS"})["SUBTITLE_OUTPUT_CONFIGS"]
    audio = _literal_assignments(GEN_SUB, {"AUDIO_SUBTITLE_OUTPUT_CONFIGS"})["AUDIO_SUBTITLE_OUTPUT_CONFIGS"]
    models = _literal_assignments(MODELS, {"_OUTPUT_DIR", "_AUDIO_DIR", "_5_SPLIT_SUB", "_5_REMERGED"})
    rules = {rule.srt_path: rule for rule in compat._S_SPLIT_SUBTITLES.alignment}
    assert len(rules) == len(compat._S_SPLIT_SUBTITLES.alignment)

    for directory, configs, excel, row_source in (
        (models["_OUTPUT_DIR"], display, models["_5_SPLIT_SUB"], "translation"),
        (models["_AUDIO_DIR"], audio, models["_5_REMERGED"], "remerged"),
    ):
        for filename, columns in configs:
            path = f"{directory}/{filename}"
            rule = rules[path]
            assert rule.columns == tuple(columns), path
            assert rule.source_excel == excel, path
            assert rule.row_source == row_source, path
    assert len(display) + len(audio) == 6


@pytest.mark.parametrize("srt", SIX_SRTS)
def test_removing_one_srt_from_required_fails_the_contract(srt):
    split = compat._S_SPLIT_SUBTITLES
    weakened = dataclasses.replace(
        split,
        required_outputs=tuple(path for path in split.required_outputs if path != srt),
    )
    errors = _contract_errors(specs=_replace_spec(split, weakened))
    assert any(srt in error for error in errors), errors


def test_downstream_srt_readers_are_covered_by_required_outputs():
    readers: set[str] = set()
    for module, names in (
        ("core/_7_sub_into_vid.py", {"SRC_SRT", "TRANS_SRT"}),
        ("core/_8_1_audio_task.py", {"TRANS_SUBS_FOR_AUDIO_FILE", "SRC_SUBS_FOR_AUDIO_FILE"}),
        ("core/_8_2_dub_chunks.py", {"SRC_SRT", "TRANS_SRT"}),
    ):
        found = _module_strings(REPO / module)
        for name in names:
            assert name in found, (module, name)
            readers.add(found[name])
    assert readers == {
        "output/src.srt",
        "output/trans.srt",
        "output/audio/src_subs_for_audio.srt",
        "output/audio/trans_subs_for_audio.srt",
    }
    # The two bilingual display SRTs are read by the user, not by a step.
    assert readers < set(SIX_SRTS)
    split = _steps("subtitles")["split_subtitles"]
    assert readers <= set(split.required_outputs)


# ---------------------------------------------------------------------------
# 2. The invalidation closure spans both stages and the done markers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("step_id", compat.MAX_PLAN)
def test_every_step_invalidates_exactly_its_downstream_closure(step_id):
    spec = compat._SPECS_BY_ID[step_id]
    assert tuple(spec.invalidates) == compat.invalidation_closure(step_id)


def test_the_transcribe_only_step_shares_the_split_subtitles_tier():
    assert len(compat.MAX_PLAN) == 12
    assert "gen_source_subtitles" not in compat.MAX_PLAN
    source = compat._S_GEN_SOURCE
    assert tuple(source.invalidates) == compat.invalidation_closure("gen_source_subtitles")
    assert compat.invalidation_closure("gen_source_subtitles") == (
        "merge_subtitles",
        "finalize_subtitles",
        "audio_tasks",
        "refer_audio",
        "gen_audio",
        "merge_audio",
        "dub_video",
        "finalize_dubbing",
    )


def test_subtitle_steps_invalidate_dubbing_and_both_finalize_steps():
    for step_id in ("transcribe", "split_sentences", "translate", "split_subtitles", "merge_subtitles"):
        closure = compat.invalidation_closure(step_id)
        for downstream in ("audio_tasks", "gen_audio", "finalize_dubbing", "finalize_subtitles"):
            assert downstream in closure, (step_id, downstream)


def test_merge_subtitles_closure_starts_at_the_subtitle_finalize():
    closure = compat.invalidation_closure("merge_subtitles")
    assert closure == (
        "finalize_subtitles",
        "audio_tasks",
        "refer_audio",
        "gen_audio",
        "merge_audio",
        "dub_video",
        "finalize_dubbing",
    )
    for earlier in ("transcribe", "split_sentences", "translate", "split_subtitles"):
        assert earlier not in closure


def test_done_marker_closure_masks_both_stage_markers():
    assert compat.downstream_done_markers("split_subtitles") == (
        compat._TEXT_DONE_MARKER,
        compat._AUDIO_DONE_MARKER,
    )
    assert compat.downstream_done_markers("finalize_subtitles") == (compat._AUDIO_DONE_MARKER,)
    assert compat.downstream_done_markers("finalize_dubbing") == ()
    assert compat.invalidation_closure("dub_video") == ("finalize_dubbing",)


def test_a_shortened_invalidation_list_fails_the_contract():
    split = compat._S_SPLIT_SUBTITLES
    weakened = dataclasses.replace(split, invalidates=("merge_subtitles",))
    errors = _contract_errors(specs=_replace_spec(split, weakened))
    assert any("失效闭包" in error for error in errors), errors


# ---------------------------------------------------------------------------
# 3. A user SRT makes step 1 own three files and skips step 2
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", ["subtitle", "video+srt", "audio+srt"])
def test_user_srt_scenarios_import_three_files_and_skip_sentence_split(scenario):
    steps = _steps("subtitles", scenario)
    transcribe = steps["transcribe"]
    expected = {compat._CLEANED_CHUNKS, compat._NLP_SPLIT, compat._MEANING_SPLIT}
    if scenario == "video+srt":
        expected.add(compat._RAW_AUDIO)
    assert set(transcribe.required_outputs) == expected
    assert len(transcribe.atomic_output_groups) == 1
    group = transcribe.atomic_output_groups[0]
    assert group.outputs == (compat._CLEANED_CHUNKS, compat._NLP_SPLIT, compat._MEANING_SPLIT)
    assert group.reason
    assert set(group.outputs) <= set(transcribe.cleanup_paths)
    assert steps["split_sentences"].skipped is True
    assert steps["split_sentences"].required_outputs == ()
    assert steps["split_sentences"].cleanup_paths == ()


@pytest.mark.parametrize("scenario", ["video", "audio"])
def test_asr_scenarios_keep_the_sentence_split_step(scenario):
    steps = _steps("subtitles", scenario)
    transcribe = steps["transcribe"]
    assert compat._CLEANED_CHUNKS in transcribe.required_outputs
    assert compat._NLP_SPLIT not in transcribe.required_outputs
    assert transcribe.atomic_output_groups == ()
    assert steps["split_sentences"].skipped is False
    assert steps["split_sentences"].required_outputs == (compat._NLP_SPLIT, compat._MEANING_SPLIT)


def test_a_missing_import_file_requires_the_whole_group():
    transcribe = compat._S_TRANSCRIBE
    variant = transcribe.variants["video+srt"]
    weakened_variant = dataclasses.replace(
        variant,
        required_outputs=tuple(path for path in variant.required_outputs if path != compat._NLP_SPLIT),
    )
    weakened = dataclasses.replace(
        transcribe,
        variants={**transcribe.variants, "video+srt": weakened_variant},
    )
    errors = _contract_errors(specs=_replace_spec(transcribe, weakened))
    assert any("整组" in error and compat._NLP_SPLIT in error for error in errors), errors


def test_resolve_specs_rejects_unknown_scenarios_and_stages():
    with pytest.raises(ValueError):
        compat.resolve_specs("subtitles", scenario="vdio")
    with pytest.raises(ValueError):
        compat.resolve_specs("non-existing-stage")
    assert compat.INPUT_SCENARIOS == ("video", "audio", "subtitle", "video+srt", "audio+srt")
    for scenario in compat.INPUT_SCENARIOS:
        assert len(compat.resolve_specs("subtitles", scenario=scenario)) == 6
        assert len(compat.resolve_specs("dubbing", scenario=scenario)) == 6
        assert len(compat.resolve_specs("all", dubbing=True, scenario=scenario)) == 12


# ---------------------------------------------------------------------------
# 4. Explicit input dependencies and the conditional config dependencies
# ---------------------------------------------------------------------------


def test_input_dependencies_are_explicit_per_scenario():
    for scenario in ("video", "audio"):
        steps = _steps("subtitles", scenario)
        assert steps["transcribe"].input_deps == ("input:media", "input:subtitle")
        assert steps["split_sentences"].input_deps == (compat._CLEANED_CHUNKS,)
    for scenario in ("subtitle", "video+srt", "audio+srt"):
        steps = _steps("subtitles", scenario)
        assert steps["transcribe"].input_deps == ("input:media", "input:subtitle")
        assert steps["split_sentences"].input_deps == ()
    for scenario in compat.INPUT_SCENARIOS:
        steps = _steps("subtitles", scenario)
        assert steps["translate"].input_deps == (compat._MEANING_SPLIT, "custom_terms.xlsx")
        assert steps["split_subtitles"].input_deps == (compat._TRANSLATION, "input:subtitle")
        assert steps["merge_subtitles"].input_deps == (
            "input:media",
            compat._SRC_SRT,
            compat._TRANS_SRT,
        )
        dubbing = _steps("dubbing", scenario)
        assert "input:media" in dubbing["dub_video"].input_deps
        assert compat._AUDIO_TASK in dubbing["gen_audio"].input_deps


def test_gen_source_config_deps_depend_on_a_user_srt():
    config = compat.parse_config_text(CONFIG.read_text(encoding="utf-8"))
    for scenario in ("video", "audio"):
        step = _steps("transcribe", scenario)["gen_source_subtitles"]
        assert set(step.config_deps) == {"whisper", "subtitle.max_length", "max_workers", "api"}
        for key in step.config_deps:
            assert compat._config_lookup(config, key) is not compat._MISSING, key
    for scenario in ("subtitle", "video+srt", "audio+srt"):
        step = _steps("transcribe", scenario)["gen_source_subtitles"]
        assert step.config_deps == ("whisper",)
        assert "input:subtitle" in step.input_deps


def test_input_symbols_and_artifact_paths_are_known():
    assert set(compat.INPUT_SYMBOLS) == {"input:media", "input:subtitle"}
    contract = compat.validate_recovery_contract()
    assert contract.ok, contract.render()
    for scenario in compat.INPUT_SCENARIOS:
        for step in compat.resolve_specs("all", True, scenario):
            for dep in step.input_deps:
                if dep.startswith("input:"):
                    assert dep in compat.INPUT_SYMBOLS, dep
                elif dep.startswith("output/"):
                    assert compat._is_known_artifact(dep, compat._known_artifact_paths(REPO)), dep
                else:
                    assert (REPO / dep).is_file(), dep


# ---------------------------------------------------------------------------
# 5. Media-type and demucs dependent audio outputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("demucs", [False, True])
@pytest.mark.parametrize("scenario", compat.INPUT_SCENARIOS)
def test_audio_output_matrix_by_media_type_and_demucs(scenario, demucs):
    step = _steps("transcribe", scenario)["transcribe"]
    outputs = set(compat.expand_required_outputs(step, {"demucs": demucs}))
    assert compat._CLEANED_CHUNKS in outputs
    if scenario in ("subtitle", "audio+srt"):
        # core/_2_import_subtitles.py:96-99 only prepares the audio for a video input.
        assert compat._RAW_AUDIO not in outputs
        assert compat._VOCAL_AUDIO not in outputs
        assert compat._BACKGROUND_AUDIO not in outputs
    else:
        assert compat._RAW_AUDIO in outputs
        assert (compat._VOCAL_AUDIO in outputs) is demucs
        assert (compat._BACKGROUND_AUDIO in outputs) is demucs
    if scenario in ("subtitle", "video+srt", "audio+srt"):
        assert compat._NLP_SPLIT in outputs
        assert compat._MEANING_SPLIT in outputs


@pytest.mark.parametrize("scenario", ["video", "video+srt", "audio"])
def test_dubbing_audio_readers_are_required_in_media_scenarios(scenario):
    step = _steps("transcribe", scenario)["transcribe"]
    outputs = set(compat.expand_required_outputs(step, {"demucs": True}))
    # core/_8_2_dub_chunks.py:70 reads raw.mp3, core/_9_refer_audio.py:27-37
    # picks vocal.mp3 when demucs is installed and raw.mp3 otherwise.
    assert compat._RAW_AUDIO in outputs
    assert compat._VOCAL_AUDIO in outputs
    assert compat._BACKGROUND_AUDIO in outputs


def test_transcribe_no_longer_calls_its_audio_outputs_optional():
    for scenario in compat.INPUT_SCENARIOS:
        step = _steps("transcribe", scenario)["transcribe"]
        assert not (set(step.optional_outputs) & {
            compat._RAW_AUDIO, compat._VOCAL_AUDIO, compat._BACKGROUND_AUDIO,
        })


# ---------------------------------------------------------------------------
# 6. Dubbing temp WAVs and the real TTS config dependencies
# ---------------------------------------------------------------------------


def test_gen_audio_cleans_the_tmp_wavs_and_validates_both_wav_sets():
    spec = compat._S_GEN_AUDIO
    assert compat._AUDIO_TMP_DIR in spec.cleanup_paths
    assert compat._SEGS_DIR in spec.required_outputs
    assert spec.validator == "wav_set:segs"
    assert "wav_set:audio_tmp" in spec.validators
    assert "wav_set:segs" in spec.validators
    step = _steps("dubbing")["gen_audio"]
    assert compat._AUDIO_TMP_DIR in step.cleanup_paths
    # core/_10_gen_audio.py:22,86-88 writes output/audio/tmp/{number}_{line}_temp.wav
    # and core/tts_backend/tts_main.py:35-36 returns as soon as that file exists.
    assert "TEMP_FILE_TEMPLATE" in (REPO / "core" / "_10_gen_audio.py").read_text(encoding="utf-8")
    assert "os.path.exists(save_as)" in (REPO / "core" / "tts_backend" / "tts_main.py").read_text(encoding="utf-8")


def test_every_tts_method_config_dependency_exists_in_config_yaml():
    config = compat.parse_config_text(CONFIG.read_text(encoding="utf-8"))
    methods = compat._tts_methods(REPO)
    assert set(compat._TTS_CONFIG_DEPS) == set(methods)
    assert methods == {
        "openai_tts", "gpt_sovits", "fish_audio", "sf_fish_tts",
        "edge_tts", "custom_tts", "sf_cosyvoice2", "f5tts",
    }
    assert set(compat._TTS_SHARED_CONFIG_DEPS) == {
        "tts_method", "max_workers", "api",
        "speed_factor.min", "speed_factor.accept", "speed_factor.max",
        "min_subtitle_duration", "min_trim_duration", "tolerance",
    }
    for key in compat._TTS_SHARED_CONFIG_DEPS:
        assert compat._config_lookup(config, key) is not compat._MISSING, key
    for method, keys in compat._TTS_CONFIG_DEPS.items():
        for key in keys:
            assert compat._config_lookup(config, key) is not compat._MISSING, (method, key)
    assert compat._S_GEN_AUDIO.conditional_config_deps == compat._TTS_CONFIG_DEPS


def test_missing_voice_key_is_reported():
    text = CONFIG.read_text(encoding="utf-8")
    weakened = "\n".join(
        line for line in text.splitlines() if line.strip() != "voice: 'alloy'"
    )
    assert weakened != text
    errors = _contract_errors(config_text=weakened)
    assert any("openai_tts.voice" in error for error in errors), errors


def test_an_invented_tts_method_is_reported():
    spec = compat._S_GEN_AUDIO
    weakened = dataclasses.replace(
        spec,
        conditional_config_deps={**spec.conditional_config_deps, "not_a_tts_method": ()},
    )
    errors = _contract_errors(specs=_replace_spec(spec, weakened))
    assert any("not_a_tts_method" in error for error in errors), errors


def test_config_reader_handles_the_real_quoted_and_nested_values():
    config = compat.parse_config_text(CONFIG.read_text(encoding="utf-8"))
    assert config["api"]["model"] == "gpt-6-luna"
    assert config["tts_method"] == "edge_tts"
    assert config["demucs"] is False
    assert config["allowed_video_formats"][0] == "mp4"
    assert list(config["fish_audio"]["voices"])[0] == "语彤 Yutong (中文, female)"
    assert config["subtitle"]["style"]["translation"]["margin_v"] == 27
    assert config["gpt_sovits"]["refer_mode"] == 3
    assert config["audio"]["raw_bitrate"] == "128k"
    assert compat._config_lookup(config, "api.llm_support_json") is False
    assert compat._config_lookup(config, "api.absent") is compat._MISSING
    assert compat._config_lookup(config, "subtitle") is config["subtitle"]


def test_config_deps_declared_in_variants_are_checked():
    # subtitle.max_length is only declared by the ASR variants of
    # gen_source_subtitles (core/_6_gen_sub.py:165 -> _5_split_sub.py:124-144),
    # so weakening config.yaml must fail even though the base spec never lists it.
    text = CONFIG.read_text(encoding="utf-8")
    weakened = "\n".join(
        line for line in text.splitlines() if line.strip() != "max_length: 80"
    )
    assert weakened != text
    errors = _contract_errors(config_text=weakened)
    assert any(
        "gen_source_subtitles" in error
        and "subtitle.max_length" in error
        and "'video'" in error
        for error in errors
    ), errors


def test_coverage_accepts_every_stage_and_dubbing_combination():
    # get_steps() accepts dubbing=True for transcribe/subtitles/dubbing too; it
    # only changes the plan for stage="all".  validate_pipeline_coverage() must
    # not report a missing (stage, dubbing) pair for those three.
    for stage in ("transcribe", "subtitles", "dubbing", "all"):
        for dubbing in (False, True):
            report = compat.validate_pipeline_coverage(stage, dubbing=dubbing)
            assert report.ok, (stage, dubbing, report.render())
    for stage in ("transcribe", "subtitles", "dubbing"):
        assert (
            compat.validate_pipeline_coverage(stage, dubbing=True).ok
            and compat.validate_pipeline_coverage(stage, dubbing=False).ok
        )


# ---------------------------------------------------------------------------
# 7. tts_tasks.xlsx is rewritten in place by gen_audio
# ---------------------------------------------------------------------------


def test_shared_rewrite_keeps_the_initial_tts_tasks_version():
    spec = compat._S_GEN_AUDIO
    assert len(spec.shared_rewrites) == 1
    rule = spec.shared_rewrites[0]
    assert rule.path == compat._AUDIO_TASK
    assert rule.owner_step == "audio_tasks"
    assert rule.rewriter_step == "gen_audio"
    assert rule.fallback_step == "audio_tasks"
    assert rule.snapshot_path.startswith("checkpoints/snapshots/")
    assert rule.snapshot_path.endswith(".xlsx")
    assert "_10_gen_audio.py" in rule.reason
    assert rule.path in compat._S_AUDIO_TASKS.required_outputs
    assert rule.path in spec.required_outputs
    assert rule.path not in spec.cleanup_paths


def test_gen_audio_cleanup_keeps_the_task_table_so_the_snapshot_survives():
    spec = compat._S_GEN_AUDIO
    assert compat._AUDIO_TASK not in spec.cleanup_paths
    assert compat._AUDIO_TASK in compat._S_AUDIO_TASKS.required_outputs


def test_missing_snapshot_rule_fails_the_contract():
    weakened = dataclasses.replace(compat._S_GEN_AUDIO, shared_rewrites=())
    errors = _contract_errors(specs=_replace_spec(compat._S_GEN_AUDIO, weakened))
    assert any(compat._AUDIO_TASK in error for error in errors), errors


def test_snapshot_outside_the_checkpoints_folder_fails_the_contract():
    spec = compat._S_GEN_AUDIO
    rule = spec.shared_rewrites[0]
    weakened_rule = dataclasses.replace(rule, snapshot_path="output/tts_tasks.initial.xlsx")
    errors = _contract_errors(
        specs=_replace_spec(spec, dataclasses.replace(spec, shared_rewrites=(weakened_rule,)))
    )
    assert any("checkpoints/snapshots" in error for error in errors), errors


# ---------------------------------------------------------------------------
# 8. The LLM content cache in output/gpt_log
# ---------------------------------------------------------------------------


def test_every_ask_gpt_step_declares_the_gpt_log_cache():
    expected = ("translate", "split_sentences", "split_subtitles", "audio_tasks", "gen_audio")
    for step_id in expected:
        spec = compat._SPECS_BY_ID[step_id]
        assert len(spec.cache_rules) == 1, step_id
        rule = spec.cache_rules[0]
        assert rule.path == compat._GPT_LOG_DIR
        assert "api" in spec.config_deps, step_id
    rules = {rule for spec in compat._SPECS_BY_ID.values() for rule in spec.cache_rules}
    assert len(rules) == 1
    rule = next(iter(rules))
    assert rule.validator == "json:gpt_log"
    assert rule.quarantine is True
    assert rule.invalidate_on_config == ("api.model", "api.base_url", "api.key")


def test_ask_gpt_modules_are_mapped_to_the_steps_that_declare_the_cache():
    modules = compat._ask_gpt_modules(REPO)
    assert modules
    for step_id, spec in compat._SPECS_BY_ID.items():
        used = {call.split(".", 1)[0] for call in spec.calls} & set(modules)
        if used:
            assert spec.cache_rules, (step_id, sorted(used))
    # gen_audio reaches ask_gpt through core/tts_backend/tts_main.py:46, so it
    # declares the same cache even though its own module does not call ask_gpt.
    assert compat._SPECS_BY_ID["gen_audio"].cache_rules


def test_a_step_without_a_cache_rule_is_reported():
    translate = compat._S_TRANSLATE
    errors = _contract_errors(
        specs=_replace_spec(translate, dataclasses.replace(translate, cache_rules=()))
    )
    assert any("translate" in error and "gpt_log" in error for error in errors), errors


def test_a_cache_rule_without_quarantine_fails_the_contract():
    translate = compat._S_TRANSLATE
    rule = dataclasses.replace(translate.cache_rules[0], quarantine=False)
    errors = _contract_errors(
        specs=_replace_spec(translate, dataclasses.replace(translate, cache_rules=(rule,)))
    )
    assert any("quarantine" in error for error in errors), errors


def test_gen_source_declares_the_llm_cache_in_asr_scenarios():
    # core/_6_gen_sub.py:165 -> core/_5_split_sub.py:124-135 split_source_lines
    # -> core/_3_2_split_meaning.py:87 split_sentence(ask_gpt, log_title=
    # 'split_by_meaning') writes output/gpt_log/split_by_meaning.json.
    for scenario in ("video", "audio"):
        step = _steps("transcribe", scenario)["gen_source_subtitles"]
        assert step.cache_rules == (compat._GPT_LOG_RULE,), scenario
        assert "api" in step.config_deps, scenario
    for scenario in ("subtitle", "video+srt", "audio+srt"):
        step = _steps("transcribe", scenario)["gen_source_subtitles"]
        assert step.cache_rules == (), scenario


def test_a_variant_cache_rule_without_the_api_dependency_is_reported():
    spec = compat._S_GEN_SOURCE
    variant = spec.variants["video"]
    weakened_variant = dataclasses.replace(
        variant, config_deps=("whisper", "subtitle.max_length", "max_workers")
    )
    weakened = dataclasses.replace(
        spec, variants={**spec.variants, "video": weakened_variant}
    )
    errors = _contract_errors(specs=_replace_spec(spec, weakened))
    assert any(
        "gen_source_subtitles" in error and "'video'" in error and "api" in error
        for error in errors
    ), errors


def test_a_variant_that_clears_the_cache_rules_is_rejected():
    # The effective rules of the resolved scenario count, not the base spec:
    # keeping the base rule but clearing it in the "audio" scenario leaves the
    # real audio run without a gpt_log cache rule and must be reported.
    spec = compat._S_TRANSLATE
    assert spec.cache_rules
    cleared = dataclasses.replace(
        spec, variants={**spec.variants, "audio": compat.StepVariant(cache_rules=())}
    )
    errors = _contract_errors(specs=_replace_spec(spec, cleared))
    assert any(
        "translate" in error and "'audio'" in error and "gpt_log" in error
        for error in errors
    ), errors


def test_the_same_rule_declared_per_scenario_is_accepted():
    # The inverse case: no base rule, but every scenario declares the same
    # effective rule, so each real run is covered.
    spec = compat._S_TRANSLATE
    rule = spec.cache_rules[0]
    variants = {}
    for scenario in compat.INPUT_SCENARIOS:
        existing = spec.variants.get(scenario) or compat.StepVariant()
        variants[scenario] = dataclasses.replace(existing, cache_rules=(rule,))
    per_scenario = dataclasses.replace(spec, cache_rules=(), variants=variants)
    report = compat.validate_recovery_contract(specs=_replace_spec(spec, per_scenario))
    assert report.ok, report.errors




# ---------------------------------------------------------------------------
# 9. The coverage check is bound to the real get_steps() assembly
# ---------------------------------------------------------------------------


def test_the_simulation_matches_the_real_get_steps_for_every_combination():
    source = PIPELINE.read_text(encoding="utf-8")
    plans = compat._simulate_get_steps(source)
    assert set(plans) == {
        ("transcribe", False),
        ("transcribe", True),
        ("subtitles", False),
        ("subtitles", True),
        ("dubbing", False),
        ("dubbing", True),
        ("all", False),
        ("all", True),
    }
    assert len(plans[("transcribe", False)]) == 3
    assert len(plans[("subtitles", False)]) == 6
    assert len(plans[("dubbing", False)]) == 6
    assert len(plans[("all", True)]) == 12
    assert plans[("all", False)] == plans[("subtitles", False)]
    # get_steps() ignores dubbing=True for every non-"all" stage, so the
    # simulated plan must be identical to the dubbing=False one.
    assert plans[("transcribe", True)] == plans[("transcribe", False)]
    assert plans[("subtitles", True)] == plans[("subtitles", False)]
    assert plans[("dubbing", True)] == plans[("dubbing", False)]
    assert plans[("transcribe", False)][-1].label == "Generate subtitle files"
    assert plans[("subtitles", False)][0].clear_marker == compat._TEXT_DONE_MARKER
    assert plans[("subtitles", False)][-1].done_marker == compat._TEXT_DONE_MARKER
    assert plans[("dubbing", False)][0].clear_marker == compat._AUDIO_DONE_MARKER
    assert plans[("all", True)][-1].done_marker == compat._AUDIO_DONE_MARKER
    report = compat.validate_all_stages(source=source)
    assert report.ok, report.render()


def test_an_inline_step_in_the_transcribe_return_is_reported():
    source = PIPELINE.read_text(encoding="utf-8")
    changed = source.replace(
        '    ("Generate subtitle files", ("_6_gen_sub.gen_source_subtitles",)),\n]',
        '    ("Generate subtitle files", ("_6_gen_sub.gen_source_subtitles",)),\n'
        '    ("An unregistered inline step", ("_99_new_module.new_step",)),\n]',
    )
    assert changed != source
    report = compat.validate_all_stages(source=changed)
    assert report.ok is False
    assert "An unregistered inline step" in report.reports["transcribe"].uncovered
    assert report.reports["transcribe"].ok is False


def test_a_deleted_finalize_append_is_reported():
    source = PIPELINE.read_text(encoding="utf-8")
    changed = source.replace(
        "        steps.append((final_label, partial(_finish, marker)))\n", ""
    )
    assert changed != source
    report = compat.validate_all_stages(source=changed)
    assert report.ok is False
    subtitles = report.reports["subtitles"]
    assert subtitles.ok is False
    assert "finalize_subtitles" in subtitles.unknown_specs
    assert "（finalize marker）" in subtitles.uncovered
    errors = _contract_errors(pipeline_source=changed)
    assert any("finalize" in error for error in errors), errors


def test_an_uninterpretable_finalize_append_is_an_error():
    source = PIPELINE.read_text(encoding="utf-8")
    changed = source.replace(
        "        steps.append((final_label, partial(_finish, marker)))\n",
        "        steps.append(build_x())\n",
    )
    assert changed != source
    report = compat.validate_all_stages(source=changed)
    assert report.ok is False
    assert report.reports["subtitles"].notes
    assert "无法静态解释" in report.reports["subtitles"].notes[0]
    errors = _contract_errors(pipeline_source=changed)
    assert any("无法静态解释" in error for error in errors), errors


def test_an_unknown_helper_in_get_steps_is_rejected():
    source = PIPELINE.read_text(encoding="utf-8")
    changed = source.replace(
        "        steps.extend((label, partial(_execute, calls, marker if i == 0 else None))\n"
        "                     for i, (label, calls) in enumerate(definitions))\n",
        "        steps.extend(build_steps(definitions, marker))\n",
    )
    assert changed != source
    with pytest.raises(compat.PipelineContractError):
        compat._simulate_get_steps(changed)
    report = compat.validate_all_stages(source=changed)
    assert report.ok is False


def test_a_container_stage_typo_is_rejected():
    source = PIPELINE.read_text(encoding="utf-8")
    changed = source.replace(
        '    if stage not in {"transcribe", "subtitles", "dubbing", "all"}:',
        '    if stage not in {"transcribe", "subtitles", "dubbing"}:',
    )
    assert changed != source
    with pytest.raises(compat.PipelineContractError):
        compat._simulate_get_steps(changed)


# ---------------------------------------------------------------------------
# 10. Parameter kinds and defaults of the upstream signatures
# ---------------------------------------------------------------------------


def test_upstream_symbols_record_kinds_and_required_parameters():
    for symbol in compat.UPSTREAM_SYMBOLS:
        if symbol.kind != "function" or symbol.params is None:
            continue
        declared = compat._declared_function_info(symbol)
        assert declared.params == symbol.params, symbol.name
        assert set(symbol.required) <= set(symbol.params), symbol.name
        assert symbol.positional_only == (), symbol.name
        assert symbol.varargs is None and symbol.varkw is None, symbol.name
    assert _symbol("core.pipeline", "get_steps").required == ()
    assert _symbol("core.asr_backend.mai_asr", "detect_region").required == ("api_key",)
    assert _symbol("core._1_ytdlp", "write_input_manifest").required == (
        "media_file",
        "media_type",
    )
    assert compat.verify_symbols("static").ok


def test_positional_only_change_is_detected_offline():
    source = PIPELINE.read_text(encoding="utf-8")
    symbol = _symbol("core.pipeline", "get_steps")
    assert compat._signature_mismatches(symbol, _function_info(source, "get_steps")) == []

    changed = source.replace(
        'def get_steps(stage="subtitles", dubbing=False):',
        "def get_steps(stage, dubbing, /):",
    )
    assert changed != source
    problems = compat._signature_mismatches(symbol, _function_info(changed, "get_steps"))
    assert problems
    assert any("仅限位置形参" in problem for problem in problems)
    assert any("必填形参" in problem for problem in problems)


def test_a_required_parameter_change_is_detected_offline():
    mai = REPO / "core" / "asr_backend" / "mai_asr.py"
    source = mai.read_text(encoding="utf-8")
    symbol = _symbol("core.asr_backend.mai_asr", "detect_region")
    assert compat._signature_mismatches(symbol, _function_info(source, "detect_region")) == []

    changed = source.replace(
        "def detect_region(api_key, regions=REGIONS, timeout=10):",
        "def detect_region(api_key, regions, timeout=10):",
    )
    assert changed != source
    problems = compat._signature_mismatches(symbol, _function_info(changed, "detect_region"))
    assert any("必填形参" in problem for problem in problems), problems


def test_runtime_signature_check_notices_kind_and_default_changes():
    def matches(a, b):
        return None

    def positional_only(a, /, b):
        return None

    def with_default(a, b=None):
        return None

    def keyword_only(a, b, *, c=1):
        return None

    def varargs(a, *rest, **extra):
        return None

    symbol = compat.UpstreamSymbol("fake.module", "f", "function", ("a", "b"), required=("a", "b"))
    assert compat._signature_mismatches(symbol, compat._runtime_function_info(matches)) == []
    assert compat._signature_mismatches(symbol, compat._runtime_function_info(positional_only))
    assert compat._signature_mismatches(symbol, compat._runtime_function_info(with_default))
    assert compat._signature_mismatches(symbol, compat._runtime_function_info(keyword_only))
    mismatch = compat._signature_mismatches(symbol, compat._runtime_function_info(varargs))
    assert any("*args/**kwargs" in problem for problem in mismatch), mismatch


# ---------------------------------------------------------------------------
# 15. translation_error converts sequences to lists for the upstream
# ---------------------------------------------------------------------------


def test_translation_error_passes_lists_to_the_upstream(monkeypatch):
    recorded: dict[str, object] = {}
    module = types.ModuleType("core.pipeline")

    def fake_translation_error(source, translation):
        recorded["args"] = (source, translation)
        return None

    module.translation_error = fake_translation_error
    monkeypatch.setitem(sys.modules, "core.pipeline", module)
    compat._upstream_module.cache_clear()
    try:
        assert compat.translation_error(("Hello", "World"), ("你好", "世界")) is None
    finally:
        compat._upstream_module.cache_clear()

    source, translation = recorded["args"]  # type: ignore[misc]
    assert isinstance(source, list)
    assert isinstance(translation, list)
    assert source == ["Hello", "World"]
    assert translation == ["你好", "世界"]


def test_translation_error_accepts_tuples_with_the_real_upstream_semantics(monkeypatch):
    """``core/pipeline.py:82,91`` compares a ``list`` with ``!=``."""
    edited_source = ["Hello", "World"]
    module = types.ModuleType("core.pipeline")

    def upstream_like_translation_error(source, translation):
        if edited_source != source:
            return "the rows or the `Source` column have changed"
        return None

    module.translation_error = upstream_like_translation_error
    monkeypatch.setitem(sys.modules, "core.pipeline", module)
    compat._upstream_module.cache_clear()
    try:
        # A tuple of equal content used to be reported as a changed Source column.
        assert ("Hello", "World") != edited_source
        assert compat.translation_error(("Hello", "World"), ("你好", "世界")) is None
        assert compat.translation_error(["Hello", "World"], ["你好", "世界"]) is None
    finally:
        compat._upstream_module.cache_clear()
