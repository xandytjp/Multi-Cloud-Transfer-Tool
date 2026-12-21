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
    assert len(nb["cells"]) == 43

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
    assert ns["LOG_LEVEL"] == "ERROR"
    assert ns["STATS_INTERVAL"] == "30s"
    assert ns["STOP_ON_UPLOAD_LIMIT"] is True
    assert ns["LOG_FILE"] == "/content/rclone.log"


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
    for cid in ("PUyDrhZ5mi2F", "Rgu4rSMi2NMr", "KdX4-pL86jyw", "ba5oxu8T5fwt"):
        src = get_cell_source(cid)
        assert "end(str(err))" not in src
        assert 'end(f"Configuration Error: {err}")' not in src
        assert 'end(f"Config Secret Error: {err}")' not in src
