import ast
import base64
import gzip
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = REPO_ROOT / "Rclone.ipynb"


def load_notebook() -> dict[str, Any]:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def get_cell(cell_id: str) -> dict[str, Any]:
    nb = load_notebook()
    for cell in nb["cells"]:
        if cell.get("metadata", {}).get("id") == cell_id:
            return cell
    raise KeyError(f"Cell with id {cell_id!r} not found in Rclone.ipynb")


def get_cell_source(cell_id: str) -> str:
    return "".join(get_cell(cell_id).get("source", []))


def _is_pure_constant(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_pure_constant(elt) for elt in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (k is None or _is_pure_constant(k)) and _is_pure_constant(v)
            for k, v in zip(node.keys, node.values)
        )
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "re"
        and node.func.attr == "compile"
    ):
        return True
    return False


def load_cell_namespace(cell_id: str) -> dict[str, Any]:
    """Extract and execute pure imports, constant defaults, and functions from a notebook cell."""
    source = get_cell_source(cell_id)
    cleaned_lines: list[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("!") or stripped.startswith("%"):
            indent = line[: len(line) - len(stripped)]
            cleaned_lines.append(f"{indent}pass")
        else:
            cleaned_lines.append(line)

    tree = ast.parse("\n".join(cleaned_lines), filename=f"Rclone.ipynb#{cell_id}")
    keep_nodes: list[ast.stmt] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("google.colab"):
            continue
        if isinstance(node, ast.Import) and any(alias.name.startswith("google.colab") for alias in node.names):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            keep_nodes.append(node)
        elif isinstance(node, ast.Assign) and _is_pure_constant(node.value):
            keep_nodes.append(node)
        elif isinstance(node, ast.AnnAssign) and node.value is not None and _is_pure_constant(node.value):
            keep_nodes.append(node)

    module = ast.Module(body=keep_nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace: dict[str, Any] = {}
    exec(compile(module, filename=f"Rclone.ipynb#{cell_id}", mode="exec"), namespace)
    return namespace


def test_notebook_structure_and_fork_badge() -> None:
    nb = load_notebook()
    assert nb["nbformat"] >= 4
    assert len(nb["cells"]) == 45
    assert nb["cells"][1]["metadata"]["id"] == "quick-pipeline-md"
    assert nb["cells"][2]["metadata"]["id"] == "quick-pipeline-code"

    badge = get_cell_source("view-in-github")
    assert "https://colab.research.google.com/github/xandytjp/Multi-Cloud-Transfer-Tool/blob/main/Rclone.ipynb" in badge
    assert "TheCaduceus/Multi-Cloud-Transfer-Tool" not in badge


def test_notebook_has_no_embedded_personal_credentials() -> None:
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "refresh_token" not in raw
    assert "access_token" not in raw
    assert "onedrive.alexandremoraes.jw" not in raw
    assert "gdrive.alexandremoraes.jw" not in raw


SAMPLE_CONF = """[onedrive_demo]
type = onedrive
token = {"access_token":"dummy"}

[gdrive_demo]
type = drive
token = {"access_token":"dummy2"}
"""


def test_cell11_defaults_to_colab_secret() -> None:
    ns = load_cell_namespace("PUyDrhZ5mi2F")
    assert ns["CONFIG_SOURCE"] == "Colab Secret"
    assert ns["SECRET_NAME"] == "RCLONE_CONF"


def test_cell11_decode_raw_escaped_and_base64_ini() -> None:
    ns = load_cell_namespace("PUyDrhZ5mi2F")
    decode = ns["decode_rclone_conf"]
    parse_remotes = ns["parse_rclone_remotes"]

    # Raw INI with CRLF
    raw_crlf = SAMPLE_CONF.replace("\n", "\r\n")
    decoded = decode(raw_crlf)
    assert parse_remotes(decoded) == ["onedrive_demo", "gdrive_demo"]

    # Single-line escaped \n INI
    escaped = SAMPLE_CONF.replace("\n", "\\n")
    assert parse_remotes(decode(escaped)) == ["onedrive_demo", "gdrive_demo"]

    # Single-line Base64
    b64 = base64.b64encode(SAMPLE_CONF.encode("utf-8")).decode("ascii")
    assert parse_remotes(decode(b64)) == ["onedrive_demo", "gdrive_demo"]

    # Wrapped multiline Base64
    wrapped = "\n".join(b64[i : i + 24] for i in range(0, len(b64), 24))
    assert parse_remotes(decode(wrapped)) == ["onedrive_demo", "gdrive_demo"]


def test_cell11_rejects_invalid_and_missing_secret(tmp_path: Path) -> None:
    ns = load_cell_namespace("PUyDrhZ5mi2F")
    decode = ns["decode_rclone_conf"]
    load_secret = ns["load_config_from_secret"]

    with pytest.raises(ValueError):
        decode("")
    with pytest.raises(ValueError):
        decode("not valid ini and not base64!!!")
    with pytest.raises(ValueError):
        decode(base64.b64encode(b"plain text without sections").decode("ascii"))

    def missing_getter(name: str) -> str:
        raise RuntimeError(f"Secret {name} does not exist")

    with pytest.raises(ValueError, match="RCLONE_CONF"):
        load_secret("RCLONE_CONF", missing_getter, target_path=tmp_path / "rclone.conf")


def test_cell11_load_config_from_secret_writes_file_without_drive_mount(tmp_path: Path) -> None:
    ns = load_cell_namespace("PUyDrhZ5mi2F")
    load_secret = ns["load_config_from_secret"]

    b64 = base64.b64encode(SAMPLE_CONF.encode("utf-8")).decode("ascii")
    target = tmp_path / "nested" / "rclone.conf"
    out_path, remotes = load_secret("RCLONE_CONF", lambda name: b64 if name == "RCLONE_CONF" else "", target_path=target)

    assert out_path == target
    assert target.exists()
    assert remotes == ["onedrive_demo", "gdrive_demo"]
    assert "[onedrive_demo]" in target.read_text(encoding="utf-8")


def test_cell23_colab_safe_profile_defaults() -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    assert ns["ALLOW_FUSE_PATHS"] is False
    assert ns["TRANSFERS"] == 4
    assert ns["CHECKERS"] == 8
    assert ns["BUFFER_SIZE"] == "16M"
    assert ns["DRIVE_CHUNK_SIZE"] == "32M"
    assert ns["TPS_LIMIT"] == 10
    assert ns["TPS_BURST"] == 10
    assert ns["BW_LIMIT"] == "8M"
    assert ns["LOG_LEVEL"] == "ERROR"
    assert ns["STATS_INTERVAL"] == "5s"
    assert ns["LIVE_PROGRESS_BAR"] is True
    assert ns["STOP_ON_UPLOAD_LIMIT"] is True
    assert ns["LOG_FILE"] == "/content/rclone.log"
    assert ns["DEBUG_LOG_FILE"] == "/content/rclone_debug.log"
    assert ns["DEBUG_LOG_REMOTE"] == "auto"
    assert ns["DEBUG_SYNC_INTERVAL"] == "30s"


def test_cell23_direct_remote_transfer_and_fuse_auto_conversion() -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    build = ns["build_rclone_command"]
    conf_types = ns["parse_rclone_conf_types"](SAMPLE_CONF)

    cmd, warnings, log_file = build(
        "copy",
        "/content/drives/onedrive_demo/Cursos",
        "gdrive_demo:03_Resources",
        conf_types=conf_types,
    )
    assert "onedrive_demo:Cursos" in cmd
    assert "gdrive_demo:03_Resources" in cmd
    assert "-v" not in cmd
    assert "--log-level" in cmd and cmd[cmd.index("--log-level") + 1] == "ERROR"
    assert "--transfers" in cmd and cmd[cmd.index("--transfers") + 1] == "4"
    assert "--buffer-size" in cmd and cmd[cmd.index("--buffer-size") + 1] == "16M"
    assert "--drive-stop-on-upload-limit" in cmd
    assert log_file == "/content/rclone.log"
    assert any("Converted SOURCE" in w for w in warnings)


def test_cell23_blocks_gdrive_fuse_path_with_suggestions_unless_opted_in() -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    build = ns["build_rclone_command"]
    conf_types = {
        "onedrive_demo": "onedrive",
        "gdrive_work": "drive",
        "gdrive_personal": "drive",
    }

    with pytest.raises(ValueError) as exc_info:
        build(
            "copy",
            "onedrive_demo:Cursos",
            "/content/drive/MyDrive/03_Resources",
            allow_fuse_paths=False,
            conf_types=conf_types,
        )
    msg = str(exc_info.value)
    assert "gdrive_work:03_Resources" in msg
    assert "gdrive_personal:03_Resources" in msg
    assert "ALLOW_FUSE_PATHS=True" in msg

    cmd, warnings, _ = build(
        "copy",
        "onedrive_demo:Cursos",
        "/content/drive/MyDrive/03_Resources",
        allow_fuse_paths=True,
        conf_types=conf_types,
    )
    assert "/content/drive/MyDrive/03_Resources" in cmd
    assert any("DriveFS" in w for w in warnings)


def test_cell23_arguments_override_and_conflict_sanitization() -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    build = ns["build_rclone_command"]

    # Override --transfers and --log-level without duplicating defaults
    cmd, warnings, _ = build(
        "copy",
        "onedrive_demo:Cursos",
        "gdrive_demo:03_Resources",
        arguments="--transfers 2 --buffer-size=8M --log-level INFO",
    )
    assert cmd.count("--transfers") == 1
    assert cmd[cmd.index("--transfers") + 1] == "2"
    assert "--buffer-size=8M" in cmd
    assert "--buffer-size" not in cmd
    assert cmd.count("--log-level") == 1
    assert cmd[cmd.index("--log-level") + 1] == "INFO"
    assert warnings == []

    # User passes -v alone -> omit default --log-level to avoid rclone error
    cmd_v, warnings_v, _ = build(
        "copy",
        "onedrive_demo:Cursos",
        "gdrive_demo:03_Resources",
        arguments="-v",
    )
    assert "-v" in cmd_v
    assert "--log-level" not in cmd_v
    assert warnings_v == []

    # User passes both -v and --log-level -> strip -v and warn
    cmd_both, warnings_both, _ = build(
        "copy",
        "onedrive_demo:Cursos",
        "gdrive_demo:03_Resources",
        arguments="-v --log-level DEBUG",
    )
    assert "-v" not in cmd_both
    assert "--log-level" in cmd_both and cmd_both[cmd_both.index("--log-level") + 1] == "DEBUG"
    assert any("rejects both flags" in w for w in warnings_both)


def test_cell23_dry_run_redirects_to_log_and_summarizes_compactly(tmp_path: Path) -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    build = ns["build_rclone_command"]
    summarize = ns["summarize_dry_run_log"]

    log_path = tmp_path / "dryrun.log"
    cmd, _, effective_log = build(
        "copy",
        "onedrive_demo:Cursos",
        "gdrive_demo:03_Resources",
        dry_run=True,
        log_file=str(log_path),
    )
    assert "--dry-run" in cmd
    assert "--log-level" in cmd and cmd[cmd.index("--log-level") + 1] == "NOTICE"
    assert "--log-file" in cmd and cmd[cmd.index("--log-file") + 1] == str(log_path)
    assert effective_log == str(log_path)

    # Simulate 2000 NOTICE lines + 2 ERROR lines
    entries = [
        f"2026/12/19 23:46:25 NOTICE: Curso/aula_{i:04d}.mp4: Skipped copy as --dry-run is set (size 10Mi)"
        for i in range(2000)
    ]
    entries.append("2026/12/19 23:46:26 ERROR : Curso/broken.mp4: Failed to copy")
    entries.append("2026/12/19 23:46:26 ERROR : Curso/broken2.mp4: Failed to copy")
    log_path.write_text("\n".join(entries) + "\n", encoding="utf-8")

    summary = summarize(log_path, max_samples=5)
    assert "NOTICE: 2000" in summary
    assert "Planned/Skipped actions: 2000" in summary
    assert "ERRORS: 2" in summary
    assert summary.count("aula_") == 5
    assert len(summary) < 2500


def test_cell20_safe_mount_defaults_and_command() -> None:
    ns = load_cell_namespace("Rgu4rSMi2NMr")
    assert ns["BUFFER_SIZE"] == "16M"
    assert ns["TRANSFERS"] == 4
    assert ns["VFS_READ_CHUNK_SIZE"] == "64M"
    assert ns["VFS_CACHE_MAX_SIZE"] == "10G"

    cmd = ns["build_rclone_mount_command"](
        "onedrive_demo",
        "/content/drives/onedrive_demo",
        "/content/temp/Rclone",
    )
    assert cmd[:4] == ["rclone", "mount", "onedrive_demo:", "/content/drives/onedrive_demo"]
    assert cmd[cmd.index("--buffer-size") + 1] == "16M"
    assert cmd[cmd.index("--transfers") + 1] == "4"
    assert cmd[cmd.index("--vfs-read-chunk-size") + 1] == "64M"
    assert cmd[cmd.index("--vfs-cache-max-size") + 1] == "10G"
    assert "256M" not in cmd
    assert "50G" not in cmd

    md = get_cell_source("yvyL2d3y56My")
    assert "optional" in md.lower()
    assert "Direct Remote Transfers" in md


def test_cell20_validate_mount_directory_fixes_file_not_dir_bug(tmp_path: Path) -> None:
    ns = load_cell_namespace("Rgu4rSMi2NMr")
    validate = ns["validate_mount_directory"]

    assert validate(str(tmp_path), "Cache Directory Path") == tmp_path

    with pytest.raises(ValueError, match="empty"):
        validate("", "Cache Directory Path")

    with pytest.raises(ValueError, match="not found"):
        validate(str(tmp_path / "does-not-exist"), "Cache Directory Path")

    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid directory"):
        validate(str(file_path), "Cache Directory Path")


def test_cell25_supports_rclone_remotes_and_local_paths(tmp_path: Path) -> None:
    ns = load_cell_namespace("ba5oxu8T5fwt")
    validate = ns["validate_delete_target"]
    build_cmd = ns["build_delete_command"]

    kind, target = validate("gdrive_demo:OldFolder/file.zip", known_remotes={"gdrive_demo", "onedrive_demo"})
    assert kind == "remote"
    assert target == "gdrive_demo:OldFolder/file.zip"

    with pytest.raises(ValueError, match="not found in rclone.conf"):
        validate("unknown_remote:Folder", known_remotes={"gdrive_demo"})

    existing_file = tmp_path / "sample.txt"
    existing_file.write_text("x", encoding="utf-8")
    kind_local, target_local = validate(str(existing_file), known_remotes={"gdrive_demo"})
    assert kind_local == "local"
    assert target_local == str(existing_file)

    with pytest.raises(ValueError, match="does not exist locally"):
        validate(str(tmp_path / "missing.txt"), known_remotes={"gdrive_demo"})

    with pytest.raises(ValueError, match="empty"):
        validate("", known_remotes={"gdrive_demo"})

    cmd = build_cmd("purge", "gdrive_demo:OldFolder", "--dry-run --log-level ERROR")
    assert cmd == ["rclone", "purge", "gdrive_demo:OldFolder", "--dry-run", "--log-level", "ERROR"]

    with pytest.raises(ValueError, match="Unsupported action"):
        build_cmd("copy", "gdrive_demo:OldFolder")


def test_cell11_supports_upload_file_option_in_param() -> None:
    src = get_cell_source("PUyDrhZ5mi2F")
    assert 'CONFIG_SOURCE = "Colab Secret" #@param ["Colab Secret", "Upload File", "Google Drive"]' in src


def test_cell11_decode_gzip_and_zip_payloads() -> None:
    ns = load_cell_namespace("PUyDrhZ5mi2F")
    decode = ns["decode_rclone_conf"]
    parse_remotes = ns["parse_rclone_remotes"]

    # gzip + Base64
    gz_bytes = gzip.compress(SAMPLE_CONF.encode("utf-8"))
    gz_b64 = base64.b64encode(gz_bytes).decode("ascii")
    assert parse_remotes(decode(gz_b64)) == ["onedrive_demo", "gdrive_demo"]
    assert parse_remotes(decode(gz_bytes)) == ["onedrive_demo", "gdrive_demo"]

    # zip + Base64 containing rclone.conf
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("notes.txt", "ignore me")
        zf.writestr("nested/rclone.conf", SAMPLE_CONF)
    zip_bytes = zip_buf.getvalue()
    zip_b64 = base64.b64encode(zip_bytes).decode("ascii")
    assert parse_remotes(decode(zip_b64)) == ["onedrive_demo", "gdrive_demo"]
    assert parse_remotes(decode(zip_bytes)) == ["onedrive_demo", "gdrive_demo"]

    # zip containing custom .conf name
    zip_custom_buf = io.BytesIO()
    with zipfile.ZipFile(zip_custom_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("my-backup.conf", SAMPLE_CONF)
    assert parse_remotes(decode(zip_custom_buf.getvalue())) == ["onedrive_demo", "gdrive_demo"]


def test_cell11_rejects_empty_corrupt_and_non_ini_zips() -> None:
    ns = load_cell_namespace("PUyDrhZ5mi2F")
    decode = ns["decode_rclone_conf"]

    # Empty zip
    empty_buf = io.BytesIO()
    with zipfile.ZipFile(empty_buf, "w"):
        pass
    with pytest.raises(ValueError, match="empty"):
        decode(empty_buf.getvalue())

    # Corrupt zip (PK header + junk)
    with pytest.raises(ValueError, match="Invalid ZIP"):
        decode(b"PK\x03\x04not-a-real-zip")

    # Zip with non-INI content
    non_ini_buf = io.BytesIO()
    with zipfile.ZipFile(non_ini_buf, "w") as zf:
        zf.writestr("rclone.conf", "hello world without sections")
    with pytest.raises(ValueError, match="Rclone Remote sections"):
        decode(non_ini_buf.getvalue())


def test_cell11_load_config_from_upload_raw_and_zip(tmp_path: Path) -> None:
    ns = load_cell_namespace("PUyDrhZ5mi2F")
    load_upload = ns["load_config_from_upload"]

    with pytest.raises(ValueError, match="No file was uploaded"):
        load_upload({}, target_path=tmp_path / "rclone.conf")

    # Raw rclone.conf upload
    raw_target = tmp_path / "raw" / "rclone.conf"
    out_path, remotes = load_upload(
        {"other.txt": b"ignore", "rclone.conf": SAMPLE_CONF.encode("utf-8")},
        target_path=raw_target,
    )
    assert out_path == raw_target
    assert raw_target.exists()
    assert remotes == ["onedrive_demo", "gdrive_demo"]

    # Zip upload
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("rclone.conf", SAMPLE_CONF)
    zip_target = tmp_path / "zip" / "rclone.conf"
    out_zip, remotes_zip = load_upload({"backup.zip": zip_buf.getvalue()}, target_path=zip_target)
    assert out_zip == zip_target
    assert zip_target.exists()
    assert remotes_zip == ["onedrive_demo", "gdrive_demo"]


def test_no_end_calls_inside_except_valueerror_blocks() -> None:
    for cid in ("quick-pipeline-code", "PUyDrhZ5mi2F", "Rgu4rSMi2NMr", "KdX4-pL86jyw", "ba5oxu8T5fwt"):
        src = get_cell_source(cid)
        assert "end(str(err))" not in src
        assert 'end(f"Configuration Error: {err}")' not in src
        assert 'end(f"Config Secret Error: {err}")' not in src


def test_cell23_stats_log_level_matches_log_level_and_allows_override() -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    build = ns["build_rclone_command"]

    cmd, _, _ = build("copy", "onedrive_demo:A", "gdrive_demo:B")
    assert "--stats" in cmd and cmd[cmd.index("--stats") + 1] == "5s"
    assert "--stats-log-level" in cmd and cmd[cmd.index("--stats-log-level") + 1] == "ERROR"

    cmd_dry, _, _ = build("copy", "onedrive_demo:A", "gdrive_demo:B", dry_run=True)
    assert "--stats-log-level" in cmd_dry and cmd_dry[cmd_dry.index("--stats-log-level") + 1] == "NOTICE"

    cmd_ovr, _, _ = build("copy", "onedrive_demo:A", "gdrive_demo:B", arguments="--stats-log-level INFO")
    assert cmd_ovr.count("--stats-log-level") == 1
    assert cmd_ovr[cmd_ovr.index("--stats-log-level") + 1] == "INFO"


def test_cell23_parse_stats_interval_seconds() -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    parse_sec = ns["parse_stats_interval_seconds"]
    assert parse_sec("5s") == 5.0
    assert parse_sec("1m") == 60.0
    assert parse_sec("500ms") == 1.0  # clamped to >= 1.0
    assert parse_sec("10m") == 300.0  # clamped to <= 300.0
    assert parse_sec("invalid", default=5.0) == 5.0


def test_cell23_parse_rclone_stats_line_and_render_single_line_bar() -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    parse_stats = ns["parse_rclone_stats_line"]
    render = ns["render_single_line_bar"]

    s1 = parse_stats("2026/12/21 12:00:00 ERROR :   12.500 GiB / 25.000 GiB, 50%, 100.5 MiB/s, ETA 2m5s (xfr#12/24)")
    assert s1 is not None
    assert s1["percent"] == 50.0
    assert s1["transferred"] == "12.500 GiB"
    assert s1["total"] == "25.000 GiB"
    assert s1["speed"] == "100.5 MiB/s"
    assert s1["eta"] == "2m5s"
    assert s1["extra"] == "xfr#12/24"

    s2 = parse_stats("2026/12/21 12:00:05 ERROR :   120 MiB / -, -, 20 MiB/s, ETA -")
    assert s2 is not None
    assert s2["percent"] is None
    assert s2["total"] == "-"

    assert parse_stats("2026/12/21 12:00:06 ERROR : folder/file.mp4: Failed to copy: 429 Too Many Requests") is None

    line = render(s1, width=20, ram_summary="3.2/12.7G (25%)", disk_summary="80.1G free", errors=1, status="RUNNING", updated_at="12:00:00")
    assert "\n" not in line
    assert "█" * 10 + "░" * 10 in line
    assert "50%" in line
    assert "RAM 3.2/12.7G (25%)" in line
    assert "Disk 80.1G free" in line
    assert "Err 1" in line

    scanning = render(None, width=10, status="RUNNING")
    assert "\n" not in scanning
    assert "Scanning" in scanning


def test_cell23_extract_log_delta_ignores_stats_lines_as_errors(tmp_path: Path) -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    extract = ns["extract_log_delta"]

    log_path = tmp_path / "rclone.log"
    log_path.write_text(
        "2026/12/21 12:00:00 ERROR :   1.000 GiB / 10.000 GiB, 10%, 50.0 MiB/s, ETA 3m0s\n",
        encoding="utf-8",
    )
    offset, stats, errs = extract(log_path, 0)
    assert stats is not None and stats["percent"] == 10.0
    assert errs == []

    # Append a real error and a newer stats line
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("2026/12/21 12:00:05 ERROR : Curso/video.mp4: Failed to copy: 429 Too Many Requests\n")
        handle.write("2026/12/21 12:00:05 ERROR :   2.000 GiB / 10.000 GiB, 20%, 60.0 MiB/s, ETA 2m10s\n")

    offset2, stats2, errs2 = extract(log_path, offset)
    assert offset2 > offset
    assert stats2 is not None and stats2["percent"] == 20.0
    assert len(errs2) == 1
    assert "429 Too Many Requests" in errs2[0]


def test_cell23_diagnose_exit_and_append_debug_event(tmp_path: Path) -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    diagnose = ns["diagnose_exit"]
    append_evt = ns["append_debug_event"]

    assert diagnose(-9, {}, []).startswith("OOM_OR_SIGKILL")
    assert diagnose(137, {}, []).startswith("OOM_OR_SIGKILL")
    assert diagnose(1, {"cgroup_oom_kills": 2}, []).startswith("OOM_OR_SIGKILL")
    assert diagnose(-15, {}, []).startswith("SIGTERM")
    assert diagnose(1, {"disk_free_gb": 0.4}, []).startswith("DISK_EXHAUSTION")
    assert diagnose(1, {"disk_free_gb": 50.0}, ["ERROR : 429 Too Many Requests"]).startswith("API_RATE_LIMIT")
    assert diagnose(1, {"disk_free_gb": 50.0}, ["ERROR : quotaExceeded 750GB"]).startswith("QUOTA_OR_PERMISSION")
    assert diagnose(0, {}, []).startswith("OK")

    dbg_path = tmp_path / "rclone_debug.log"
    append_evt(dbg_path, "start", pid=1234, mode="copy")
    append_evt(dbg_path, "heartbeat", error_count=0)
    lines = dbg_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    ev0 = json.loads(lines[0])
    ev1 = json.loads(lines[1])
    assert ev0["event"] == "start" and ev0["pid"] == 1234
    assert ev1["event"] == "heartbeat" and ev1["error_count"] == 0


def test_cell23_debug_log_remote_resolution_and_targets(tmp_path: Path) -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    extract_remote = ns["extract_remote_name"]
    resolve_remote = ns["resolve_debug_log_remote"]
    build_targets = ns["build_debug_log_sync_targets"]
    render = ns["render_single_line_bar"]

    assert extract_remote("gdrive_demo:03_Resources/Cursos") == "gdrive_demo"
    assert extract_remote("onedrive_demo:") == "onedrive_demo"
    assert extract_remote("/content/drive/MyDrive") == ""
    assert extract_remote(r"C:\Users\demo\file.txt") == ""

    assert resolve_remote("auto", "onedrive_demo:A", "gdrive_demo:B") == "gdrive_demo:_rclone_debug_logs"
    assert resolve_remote("auto", "onedrive_demo:A", "/tmp/local") == "onedrive_demo:_rclone_debug_logs"
    assert resolve_remote("auto", "/tmp/src", "/tmp/dst") == ""
    assert resolve_remote("off", "onedrive_demo:A", "gdrive_demo:B") == ""
    assert resolve_remote("", "onedrive_demo:A", "gdrive_demo:B") == ""
    assert resolve_remote("custom_remote:logs/", "onedrive_demo:A", "gdrive_demo:B") == "custom_remote:logs"

    dbg = tmp_path / "rclone_debug.log"
    targets = build_targets(dbg, "gdrive_demo:_rclone_debug_logs", "20261221_140500")
    assert targets == [
        (dbg, "gdrive_demo:_rclone_debug_logs/rclone_debug_latest.jsonl"),
        (dbg, "gdrive_demo:_rclone_debug_logs/rclone_debug_20261221_140500.jsonl"),
    ]
    root_targets = build_targets(dbg, "gdrive_demo:", "20261221_140500")
    assert root_targets == [
        (dbg, "gdrive_demo:rclone_debug_latest.jsonl"),
        (dbg, "gdrive_demo:rclone_debug_20261221_140500.jsonl"),
    ]

    bar = render(None, width=10, status="RUNNING", log_sync="Sync OK 14:05:30")
    assert "\n" not in bar
    assert "Sync OK 14:05:30" in bar


def test_cell23_captures_critical_errors_and_validates_remote_typos(tmp_path: Path) -> None:
    ns = load_cell_namespace("KdX4-pL86jyw")
    extract = ns["extract_log_delta"]
    summarize = ns["summarize_dry_run_log"]
    diagnose = ns["diagnose_exit"]
    build = ns["build_rclone_command"]

    log_path = tmp_path / "rclone.log"
    crit_line = '2026/12/21 17:17:29 CRITICAL: Failed to create file system for "bad_remote:Cursos": didn\'t find section in config file ("bad_remote")'
    log_path.write_text(crit_line + "\n", encoding="utf-8")

    _, stats, errs = extract(log_path, 0)
    assert stats is None
    assert len(errs) == 1
    assert "CRITICAL:" in errs[0]

    summary = summarize(log_path)
    assert "ERRORS: 1" in summary
    assert "CRITICAL:" in summary

    verdict = diagnose(1, {}, errs)
    assert "CRITICAL:" in verdict

    conf_types = {"onedrive_demo": "onedrive", "gdrive_demo": "drive"}
    with pytest.raises(ValueError, match="unknown Rclone Remote 'onedrv_demo'.*gdrive_demo.*onedrive_demo"):
        build("copy", "onedrv_demo:Cursos", "gdrive_demo:Dest", conf_types=conf_types)

    with pytest.raises(ValueError, match="unknown Rclone Remote 'gdrv_demo'"):
        build("copy", "onedrive_demo:Cursos", "gdrv_demo:Dest", conf_types=conf_types)


def test_quick_pipeline_defaults_and_helpers() -> None:
    ns = load_cell_namespace("quick-pipeline-code")
    assert ns["FORCE_SETUP_RCLONE"] is True
    assert ns["CONFIG_SOURCE"] == "Colab Secret"
    assert ns["SECRET_NAME"] == "RCLONE_CONF"
    assert ns["PRESET_SECRET_NAME"] == "RCLONE_TRANSFER"
    assert ns["DEBUG_LOG_REMOTE"] == "auto"
    assert ns["STATS_INTERVAL"] == "5s"
    assert ns["LIVE_PROGRESS_BAR"] is True

    # Setup commands & exit code semantics (3 = latest version already installed)
    stable_cmd = ns["build_setup_rclone_command"]("Stable")
    assert stable_cmd[0] == "bash" and "install.sh" in stable_cmd[2] and "-s beta" not in stable_cmd[2]
    beta_cmd = ns["build_setup_rclone_command"]("Beta")
    assert "-s beta" in beta_cmd[2]
    with pytest.raises(ValueError, match="Unsupported RCLONE_FLAVOR"):
        ns["build_setup_rclone_command"]("Nightly")
    assert ns["is_setup_rclone_success"](0) is True
    assert ns["is_setup_rclone_success"](3) is True
    assert ns["is_setup_rclone_success"](1) is False
    assert ns["is_setup_rclone_success"](2) is False

    # Preset parsing
    parse_preset = ns["parse_transfer_preset"]
    assert parse_preset('{"source":"onedrive_demo:Cursos","destination":"gdrive_demo:Dest"}') == (
        "onedrive_demo:Cursos",
        "gdrive_demo:Dest",
    )
    assert parse_preset("onedrive_demo:Cursos\ngdrive_demo:Dest\n") == (
        "onedrive_demo:Cursos",
        "gdrive_demo:Dest",
    )
    with pytest.raises(ValueError):
        parse_preset("only-one-line")
    with pytest.raises(ValueError):
        parse_preset("{bad json")

    # Endpoint resolution
    resolve_ep = ns["resolve_pipeline_endpoints"]
    called = {"count": 0}

    def fake_getter(name: str) -> str:
        called["count"] += 1
        assert name == "RCLONE_TRANSFER"
        return '{"source":"onedrive_demo:Cursos","destination":"gdrive_demo:Dest"}'

    # Form values override preset without calling getter
    assert resolve_ep("a:1", "b:2", "RCLONE_TRANSFER", fake_getter) == ("a:1", "b:2")
    assert called["count"] == 0

    # Blank form falls back to preset secret
    assert resolve_ep("", "", "RCLONE_TRANSFER", fake_getter) == ("onedrive_demo:Cursos", "gdrive_demo:Dest")
    assert called["count"] == 1

    # Missing both raises actionable ValueError
    with pytest.raises(ValueError, match="SOURCE and DESTINATION are required"):
        resolve_ep("", "", "", None)

    # Embedded gzip+Base64 decoder works self-contained
    gz_b64 = base64.b64encode(gzip.compress(SAMPLE_CONF.encode("utf-8"))).decode("ascii")
    assert ns["parse_rclone_remotes"](ns["decode_rclone_conf"](gz_b64)) == ["onedrive_demo", "gdrive_demo"]

    # Pre-flight unknown-remote validation inside pipeline cell
    with pytest.raises(ValueError, match="unknown Rclone Remote"):
        ns["build_rclone_command"](
            "copy",
            "typo_remote:Cursos",
            "gdrive_demo:Dest",
            conf_types={"onedrive_demo": "onedrive", "gdrive_demo": "drive"},
        )


def test_bw_limit_default_disable_and_override() -> None:
    for cid in ("KdX4-pL86jyw", "quick-pipeline-code"):
        ns = load_cell_namespace(cid)
        assert ns["BW_LIMIT"] == "8M"
        build = ns["build_rclone_command"]

        cmd_default, _, _ = build("copy", "onedrive_demo:A", "gdrive_demo:B")
        assert "--bwlimit" in cmd_default
        assert cmd_default[cmd_default.index("--bwlimit") + 1] == "8M"

        for off_val in ("", "off", "OFF", "none", "0"):
            cmd_off, _, _ = build("copy", "onedrive_demo:A", "gdrive_demo:B", bw_limit=off_val)
            assert "--bwlimit" not in cmd_off

        cmd_ovr, _, _ = build("copy", "onedrive_demo:A", "gdrive_demo:B", arguments="--bwlimit 12M")
        assert cmd_ovr.count("--bwlimit") == 1
        assert cmd_ovr[cmd_ovr.index("--bwlimit") + 1] == "12M"
