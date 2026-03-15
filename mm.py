#!/usr/bin/env python3
"""mm — Manage llama.cpp and HuggingFace cached models."""

import fnmatch
import json
import re
import shutil
import sys
from pathlib import Path

import click
import requests
from rich.console import Console
from rich.progress import (
    BarColumn,
    DownloadColumn,
    Progress,
    TextColumn,
    TimeRemainingColumn,
    TransferSpeedColumn,
)
from rich.table import Table

LLAMA_CACHE = Path.home() / ".cache" / "llama.cpp"
HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"

console = Console()


# ── Helpers ───────────────────────────────────────────────────────────────────


def fmt_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def dir_size(path: Path) -> int:
    """Disk usage of a directory (real files, not symlinks)."""
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


# ── llama.cpp cache ───────────────────────────────────────────────────────────


def _rfilename_to_prefix(owner: str, repo: str, rfilename: str) -> str:
    """Build the local filename stem prefix from an HF rfilename.

    llama.cpp names cached files: {owner}_{repo}_{rfilename_with_/→_}
    For sharded files we strip the -00001-of-00003 suffix so we can
    glob all shards.
    """
    local = rfilename.replace("/", "_")
    stem = re.sub(r"-\d{5}-of-\d{5}\.gguf$", "", local)
    if stem == local:
        stem = re.sub(r"\.gguf$", "", local)
    return f"{owner}_{repo}_{stem}"


def _is_duplicate_manifest(mf: Path) -> bool:
    """True if this is the underscore-format duplicate of a canonical = manifest.

    llama.cpp sometimes writes both:
      manifest=ggml-org=gpt-oss-20b-GGUF=latest.json  (canonical)
      manifest=ggml-org_gpt-oss-20b-GGUF=latest.json  (duplicate)
    We skip duplicates to avoid double-counting.
    """
    name = mf.name[len("manifest=") : -len(".json")]
    parts = name.split("=")
    if len(parts) < 2:
        return False
    owner = parts[0]
    # The canonical form has owner with no underscores
    # The duplicate has owner_repo as the first segment
    return "_" in owner


def get_llama_models() -> dict:
    """Return {model_id: {"owner", "repo", "variants": {tag: [Path]}, "extras": [Path]}}."""
    result: dict = {}
    if not LLAMA_CACHE.exists():
        return result

    accounted: set[Path] = set()

    for mf in sorted(LLAMA_CACHE.iterdir()):
        if not (mf.name.startswith("manifest=") and mf.name.endswith(".json")):
            continue
        if _is_duplicate_manifest(mf):
            continue

        name = mf.name[len("manifest=") : -len(".json")]
        parts = name.split("=")
        if len(parts) < 2:
            continue
        owner, repo = parts[0], parts[1]
        tag = parts[2] if len(parts) > 2 else "latest"
        mid = f"{owner}/{repo}"

        try:
            data = json.loads(mf.read_text())
        except Exception:
            continue

        rfilename = (data.get("ggufFile") or {}).get("rfilename", "")
        if rfilename:
            prefix = _rfilename_to_prefix(owner, repo, rfilename)
            files = sorted(
                f
                for f in LLAMA_CACHE.iterdir()
                if f.name.startswith(prefix) and f.suffix == ".gguf"
            )
        else:
            files = []

        if mid not in result:
            result[mid] = {"owner": owner, "repo": repo, "variants": {}, "extras": []}
        result[mid]["variants"][tag] = files
        accounted.update(files)

    # Collect GGUF files not claimed by any manifest (e.g. mmproj files)
    for f in LLAMA_CACHE.iterdir():
        if f.suffix != ".gguf" or f in accounted:
            continue
        parts = f.name.split("_", 2)
        if len(parts) >= 2:
            owner, repo = parts[0], parts[1]
            mid = f"{owner}/{repo}"
            if mid not in result:
                result[mid] = {"owner": owner, "repo": repo, "variants": {}, "extras": []}
            result[mid]["extras"].append(f)

    return result


def llama_model_files(m: dict) -> list[Path]:
    return [f for files in m["variants"].values() for f in files] + m["extras"]


def llama_model_size(m: dict) -> int:
    seen: set[Path] = set()
    total = 0
    for f in llama_model_files(m):
        if f not in seen and f.exists():
            seen.add(f)
            total += f.stat().st_size
    return total


# ── HuggingFace cache ─────────────────────────────────────────────────────────


def get_hf_models() -> list[dict]:
    """Return [{id, owner, repo, path}] for each models-- directory."""
    models = []
    if not HF_CACHE.exists():
        return models
    for d in sorted(HF_CACHE.iterdir()):
        if not d.is_dir() or not d.name.startswith("models--"):
            continue
        tail = d.name[len("models--") :]
        parts = tail.split("--", 1)
        if len(parts) != 2:
            continue
        owner, repo = parts
        models.append({"id": f"{owner}/{repo}", "owner": owner, "repo": repo, "path": d})
    return models


# ── Commands ──────────────────────────────────────────────────────────────────


@click.group()
def cli():
    """Manage llama.cpp and HuggingFace cached models."""


# ── list ──────────────────────────────────────────────────────────────────────


@cli.command("list")
@click.argument("model", required=False, default=None)
@click.option(
    "--source",
    "-s",
    type=click.Choice(["all", "llama", "hf"]),
    default="all",
    show_default=True,
    help="Which cache(s) to list.",
)
def cmd_list(model, source):
    """List downloaded models and disk usage.

    Optionally pass MODEL (owner/repo) to see a detailed breakdown of that model.
    """
    if model:
        _show_model_detail(model, source)
        return
    if source in ("all", "llama"):
        _show_llama_table()
    if source in ("all", "hf"):
        _show_hf_table()


def _show_llama_table():
    models = get_llama_models()
    if not models:
        console.print("[dim]No llama.cpp models found.[/dim]")
        return

    console.print(
        "\n[bold cyan]llama.cpp cache[/bold cyan]  "
        "[dim]~/.cache/llama.cpp[/dim]"
    )
    t = Table(show_header=True, header_style="bold", border_style="dim")
    t.add_column("Model", style="cyan", no_wrap=True)
    t.add_column("Variants / Quants", style="yellow")
    t.add_column("Files", justify="right", min_width=5)
    t.add_column("Size", justify="right", style="green", min_width=9)

    for mid, m in sorted(models.items()):
        all_files = llama_model_files(m)
        seen: set[Path] = set()
        total = 0
        for f in all_files:
            if f not in seen and f.exists():
                seen.add(f)
                total += f.stat().st_size

        variants = sorted(m["variants"])
        extra_str = f"  +{len(m['extras'])} extra" if m["extras"] else ""
        t.add_row(mid, (", ".join(variants) or "—") + extra_str, str(len(seen)), fmt_size(total))

    console.print(t)

    total_cache = sum(
        f.stat().st_size
        for f in LLAMA_CACHE.iterdir()
        if f.is_file() and not f.is_symlink()
    )
    console.print(f"  [dim]Total: {fmt_size(total_cache)}[/dim]")


def _show_hf_table():
    models = get_hf_models()
    if not models:
        console.print("[dim]No HuggingFace models found.[/dim]")
        return

    console.print(
        "\n[bold magenta]HuggingFace cache[/bold magenta]  "
        "[dim]~/.cache/huggingface/hub[/dim]"
    )
    t = Table(show_header=True, header_style="bold", border_style="dim")
    t.add_column("Model", style="magenta", no_wrap=True)
    t.add_column("Size", justify="right", style="green")

    grand_total = 0
    for m in models:
        sz = dir_size(m["path"])
        grand_total += sz
        t.add_row(m["id"], fmt_size(sz))

    console.print(t)
    console.print(f"  [dim]Total: {fmt_size(grand_total)}[/dim]")


def _show_model_detail(model_id: str, source: str):
    found = False

    if source in ("all", "llama"):
        llama_models = get_llama_models()
        if model_id in llama_models:
            found = True
            m = llama_models[model_id]
            console.print(f"\n[bold cyan]llama.cpp[/bold cyan]  [cyan]{model_id}[/cyan]")

            t = Table(show_header=True, header_style="bold", border_style="dim")
            t.add_column("Variant / File", style="yellow", no_wrap=True)
            t.add_column("Files", justify="right", min_width=5)
            t.add_column("Size", justify="right", style="green", min_width=9)

            for tag, files in sorted(m["variants"].items()):
                size = sum(f.stat().st_size for f in files if f.exists())
                t.add_row(tag, str(len(files)), fmt_size(size))

            for f in m["extras"]:
                label = f.name.split(f"{m['owner']}_{m['repo']}_", 1)[-1]
                size = f.stat().st_size if f.exists() else 0
                t.add_row(f"[dim]{label}[/dim]", "1", fmt_size(size))

            console.print(t)

    if source in ("all", "hf"):
        hf_models = get_hf_models()
        hf_match = next((x for x in hf_models if x["id"] == model_id), None)
        if hf_match:
            found = True
            sz = dir_size(hf_match["path"])
            console.print(f"\n[bold magenta]HuggingFace[/bold magenta]  [magenta]{model_id}[/magenta]")
            console.print(f"  {fmt_size(sz)}  ({hf_match['path']})")

            # Show snapshot revisions if multiple exist
            snapshots_dir = hf_match["path"] / "snapshots"
            if snapshots_dir.exists():
                revisions = sorted(snapshots_dir.iterdir())
                if revisions:
                    t = Table(show_header=True, header_style="bold", border_style="dim")
                    t.add_column("Revision", style="yellow", no_wrap=True)
                    t.add_column("Files", justify="right", min_width=5)
                    for rev in revisions:
                        files = list(rev.iterdir()) if rev.is_dir() else []
                        t.add_row(rev.name[:12], str(len(files)))
                    console.print(t)

    if not found:
        console.print(f"[yellow]Model '{model_id}' not found in cache.[/yellow]")


# ── delete ────────────────────────────────────────────────────────────────────


@cli.command("delete")
@click.argument("model")
@click.option(
    "--source",
    "-s",
    type=click.Choice(["all", "llama", "hf"]),
    default="all",
    show_default=True,
    help="Which cache(s) to delete from.",
)
@click.option(
    "--variant",
    "-v",
    default=None,
    help="Delete only a specific variant/quant (llama.cpp only, e.g. Q4_K_M).",
)
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
def cmd_delete(model, source, variant, yes):
    """Delete MODEL (owner/repo format) from cache.

    Examples:\n
      mm delete unsloth/Qwen3-Coder-Next-GGUF\n
      mm delete unsloth/Qwen3-Coder-Next-GGUF --variant Q6_K\n
      mm delete Qwen/Qwen2.5-Coder-7B-Instruct-AWQ --source hf
    """
    found = False
    if source in ("all", "llama"):
        found |= _delete_llama(model, variant, yes)
    if source in ("all", "hf"):
        found |= _delete_hf(model, yes)
    if not found:
        console.print(f"[yellow]No model '{model}' found in the selected cache(s).[/yellow]")


def _delete_llama(model_id: str, variant: str | None, yes: bool) -> bool:
    models = get_llama_models()
    if model_id not in models:
        return False

    m = models[model_id]
    owner, repo = m["owner"], m["repo"]

    if variant:
        if variant not in m["variants"]:
            console.print(
                f"[yellow]Variant '{variant}' not found in {model_id}.[/yellow]\n"
                f"Available: {', '.join(m['variants']) or '(none)'}"
            )
            return False
        target_variants = {variant: m["variants"][variant]}
        target_extras: list[Path] = []
    else:
        target_variants = m["variants"]
        target_extras = m["extras"]

    gguf_files = [f for files in target_variants.values() for f in files] + target_extras
    etag_files = [
        f.parent / (f.name + ".etag")
        for f in gguf_files
        if (f.parent / (f.name + ".etag")).exists()
    ]

    # Collect matching manifest files
    manifest_files: list[Path] = []
    for mf in LLAMA_CACHE.iterdir():
        if not (mf.name.startswith("manifest=") and mf.name.endswith(".json")):
            continue
        name = mf.name[len("manifest=") : -len(".json")]
        parts = name.split("=")
        if len(parts) < 2:
            continue
        mf_owner, mf_repo = parts[0].replace("_", "/").split("/")[0], parts[1]
        mf_tag = parts[2] if len(parts) > 2 else "latest"
        # Match both = and _ format manifest names
        canonical_owner = parts[0].split("_")[0] if "_" in parts[0] else parts[0]
        if f"{canonical_owner}/{mf_repo}" != model_id and f"{parts[0]}/{mf_repo}" != model_id:
            continue
        if variant and mf_tag != variant:
            continue
        manifest_files.append(mf)

    all_files = gguf_files + etag_files + manifest_files
    total_bytes = sum(f.stat().st_size for f in all_files if f.exists())

    label = f"[cyan]{model_id}[/cyan]" + (f" [yellow][{variant}][/yellow]" if variant else "")
    console.print(f"\n[bold]llama.cpp:[/bold] {label}")
    console.print(f"  {len(gguf_files)} GGUF file(s), {fmt_size(total_bytes)}")
    for f in sorted(gguf_files):
        console.print(f"  [dim]{f.name}[/dim]")

    if not yes and not click.confirm("Delete?"):
        return False

    for f in all_files:
        if f.exists():
            f.unlink()

    console.print(f"[green]✓ Deleted {model_id} from llama.cpp cache[/green]")
    return True


def _delete_hf(model_id: str, yes: bool) -> bool:
    models = get_hf_models()
    m = next((x for x in models if x["id"] == model_id), None)
    if not m:
        return False

    size = dir_size(m["path"])
    console.print(f"\n[bold]HuggingFace:[/bold] [magenta]{model_id}[/magenta]")
    console.print(f"  {fmt_size(size)}  ({m['path']})")

    if not yes and not click.confirm("Delete?"):
        return False

    shutil.rmtree(m["path"])
    console.print(f"[green]✓ Deleted {model_id} from HuggingFace cache[/green]")
    return True


# ── download ──────────────────────────────────────────────────────────────────


@cli.command("download")
@click.argument("repo")
@click.option(
    "--file",
    "-f",
    "filename",
    default=None,
    help="Filename or glob pattern within the repo (e.g. '*.Q4_K_M.gguf').",
)
@click.option(
    "--quant",
    "-q",
    default=None,
    help="Shorthand quant filter for GGUF repos (e.g. Q4_K_M, Q6_K, UD-Q4_K_XL).",
)
@click.option(
    "--revision",
    default="main",
    show_default=True,
    help="Branch, tag, or commit hash.",
)
@click.option(
    "--dest",
    "-d",
    type=click.Choice(["llama", "hf"]),
    default="llama",
    show_default=True,
    help=(
        "llama: save to ~/.cache/llama.cpp with llama.cpp naming. "
        "hf: save to ~/.cache/huggingface/hub."
    ),
)
@click.option(
    "--list-files",
    "-l",
    is_flag=True,
    help="List available files in the repo and exit.",
)
def cmd_download(repo, filename, quant, revision, dest, list_files):
    """Download a model from HuggingFace Hub.

    REPO is owner/repo (e.g. unsloth/Qwen3-Coder-Next-GGUF).

    \b
    Examples:
      mm download unsloth/Qwen3-Coder-Next-GGUF --quant Q6_K
      mm download unsloth/GLM-4.7-Flash-GGUF --file 'GLM-4.7-Flash-UD-Q8_K_XL.gguf'
      mm download Qwen/Qwen2.5-Coder-7B-Instruct-AWQ --dest hf
      mm download unsloth/Qwen3-Coder-Next-GGUF --list-files
    """
    if "/" not in repo:
        console.print("[red]REPO must be in owner/repo format.[/red]")
        sys.exit(1)

    all_files = _hf_list_files(repo, revision)

    if list_files:
        console.print(f"\n[bold]Files in [cyan]{repo}[/cyan] @ {revision}:[/bold]")
        for f in all_files:
            console.print(f"  {f}")
        return

    files_to_download = _filter_files(all_files, filename, quant, repo)
    if not files_to_download:
        sys.exit(1)

    owner, repo_name = repo.split("/", 1)
    console.print(
        f"\n[bold]Downloading[/bold] [cyan]{repo}[/cyan]  "
        f"({len(files_to_download)} file(s))"
    )

    for fname in files_to_download:
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{fname}"

        if dest == "llama":
            LLAMA_CACHE.mkdir(parents=True, exist_ok=True)
            local_name = f"{owner}_{repo_name}_{fname.replace('/', '_')}"
            out_path = LLAMA_CACHE / local_name
        else:
            hf_dir = HF_CACHE / f"models--{owner}--{repo_name}" / "snapshots" / revision
            hf_dir.mkdir(parents=True, exist_ok=True)
            out_path = hf_dir / Path(fname).name

        _download_file(url, out_path, label=fname)


def _hf_list_files(repo: str, revision: str) -> list[str]:
    url = f"https://huggingface.co/api/models/{repo}?revision={revision}"
    try:
        resp = requests.get(url, timeout=20)
        resp.raise_for_status()
    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 404:
            console.print(f"[red]Repository '{repo}' not found on HuggingFace.[/red]")
        else:
            console.print(f"[red]HuggingFace API error: {e}[/red]")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Failed to query HuggingFace API: {e}[/red]")
        sys.exit(1)

    data = resp.json()
    return [s["rfilename"] for s in data.get("siblings", [])]


def _filter_files(
    all_files: list[str], filename: str | None, quant: str | None, repo: str
) -> list[str]:
    if filename:
        matched = [
            f
            for f in all_files
            if fnmatch.fnmatch(Path(f).name, filename) or fnmatch.fnmatch(f, filename)
        ]
        if not matched:
            console.print(f"[yellow]No files in {repo} match '{filename}'.[/yellow]")
            _print_file_list(all_files)
        return matched

    if quant:
        matched = [f for f in all_files if quant in f and f.endswith(".gguf")]
        if not matched:
            console.print(f"[yellow]No GGUF files in {repo} match quant '{quant}'.[/yellow]")
            gguf = [f for f in all_files if f.endswith(".gguf")]
            if gguf:
                console.print("Available GGUF files:")
                _print_file_list(gguf)
        return matched

    # No filter — if there are GGUF files, require the user to narrow it down
    gguf = [f for f in all_files if f.endswith(".gguf")]
    if gguf:
        console.print(
            f"[yellow]This repo has {len(gguf)} GGUF file(s). "
            "Use --file or --quant to select specific files.[/yellow]\n"
            "Available GGUF files:"
        )
        _print_file_list(gguf)
        return []

    # Non-GGUF repo: download everything
    return all_files


def _print_file_list(files: list[str]):
    for f in files:
        console.print(f"  [dim]{f}[/dim]")


def _download_file(url: str, dest: Path, label: str = ""):
    """Stream-download a file with a Rich progress bar."""
    if dest.exists():
        console.print(f"  [dim]Already downloaded: {dest.name}[/dim]")
        return

    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
    except requests.HTTPError as e:
        console.print(f"[red]HTTP {e.response.status_code} for {label}[/red]")
        return
    except Exception as e:
        console.print(f"[red]Download error for {label}: {e}[/red]")
        return

    total = int(resp.headers.get("content-length", 0))

    with Progress(
        TextColumn(f"  [cyan]{label}[/cyan]"),
        BarColumn(),
        DownloadColumn(),
        TransferSpeedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("", total=total or None)
        try:
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    fh.write(chunk)
                    progress.update(task, advance=len(chunk))
        except Exception as e:
            tmp.unlink(missing_ok=True)
            console.print(f"[red]Download interrupted: {e}[/red]")
            return

    tmp.rename(dest)
    console.print(f"  [green]✓[/green] {dest}")


if __name__ == "__main__":
    cli()
