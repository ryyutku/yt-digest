# src/yt_digest/cli.py

"""Command-line interface: yt-digest <url> [options]."""
from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from yt_digest import __version__
from yt_digest.equations import plain, tidy
from yt_digest.pipeline import run

console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"yt-digest {__version__}")
        raise typer.Exit()


def cli(
    url: str = typer.Argument(..., help="YouTube video URL"),
    output_dir: Path | None = typer.Option(
        None, "--output", "-o", help="Output directory (default: ./output)"
    ),
    no_screenshots: bool = typer.Option(
        False, "--no-screenshots", help="Skip screenshot capture (faster, no VLM)"
    ),
    quick: bool = typer.Option(
        False, "--quick", "-q", help="Short summary only, in seconds (uses captions if available)"
    ),
    captions: bool = typer.Option(
        False, "--captions", help="Use YouTube captions instead of Whisper when available"
    ),
    refresh: bool = typer.Option(
        False, "--refresh", help="Ignore cached transcript and summary"
    ),
    whisper_model: str | None = typer.Option(
        None, "--whisper-model", help="Override WHISPER_MODEL from .env"
    ),
    llm_provider: str | None = typer.Option(
        None, "--llm-provider", help="Override LLM_PROVIDER"
    ),
    llm_model: str | None = typer.Option(
        None, "--llm-model", help="Override LLM_MODEL"
    ),
    vlm_provider: str | None = typer.Option(
        None, "--vlm-provider", help="Override VLM_PROVIDER"
    ),
    vlm_model: str | None = typer.Option(
        None, "--vlm-model", help="Override VLM_MODEL"
    ),
    _version: bool = typer.Option(
        False, "--version", callback=_version_callback, is_eager=True,
        help="Show version and exit.",
    ),
) -> None:
    """Download, transcribe, analyze, and screenshot a YouTube video."""
    import os

    # Apply CLI overrides to config
    if output_dir:
        os.environ["OUTPUT_DIR"] = str(output_dir)
        from yt_digest import config
        config.OUTPUT_DIR = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

    if whisper_model:
        os.environ["WHISPER_MODEL"] = whisper_model
        from yt_digest import config
        config.WHISPER_MODEL = whisper_model

    if llm_provider:
        os.environ["LLM_PROVIDER"] = llm_provider
        from yt_digest import config
        config.LLM_PROVIDER = llm_provider

    if llm_model:
        os.environ["LLM_MODEL"] = llm_model
        from yt_digest import config
        config.LLM_MODEL = llm_model

    if vlm_provider:
        os.environ["VLM_PROVIDER"] = vlm_provider
        from yt_digest import config
        config.VLM_PROVIDER = vlm_provider

    if vlm_model:
        os.environ["VLM_MODEL"] = vlm_model
        from yt_digest import config
        config.VLM_MODEL = vlm_model

    console.print(f"[bold]yt-digest[/bold] v{__version__}")
    console.print(f"URL: [cyan]{url}[/cyan]\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.percentage:>3.0f}%"),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task("Starting...", total=100)

        def on_progress(stage: str, frac: float) -> None:
            progress.update(
                task, completed=int(frac * 100), description=stage
            )

        try:
            result, output_path = run(
                url,
                progress_callback=on_progress,
                skip_screenshots=no_screenshots,
                quick=quick,
                captions=captions or None,
                refresh=refresh,
            )
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted by user[/yellow]")
            raise typer.Exit(130)
        except Exception as e:
            console.print(f"\n[red]Error:[/red] {type(e).__name__}: {escape(str(e))}")
            raise typer.Exit(1)

    console.print()
    if quick:
        console.print(Markdown(plain(tidy(result.analysis.summary))))
        console.print()
    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_row("Title:", result.ref.title or result.ref.video_id)
    table.add_row("Duration:", f"{result.transcript.duration:.0f}s")
    table.add_row("Segments:", str(len(result.transcript.segments)))
    table.add_row("Themes:", str(len(result.analysis.themes)))
    table.add_row("Key moments:", str(len(result.analysis.key_moments)))
    table.add_row("Screenshots:", str(len(result.screenshots)))
    console.print(table)

    console.print(f"\n[green]✓[/green] Output: [cyan]{output_path.resolve()}[/cyan]")

    for warning in result.warnings:
        console.print(f"[yellow]Warning:[/yellow] {escape(warning)}")

    pdf = output_path.with_suffix(".pdf")
    if pdf.exists() and not quick:
        console.print(f"[green]✓[/green] PDF:    [cyan]{pdf.resolve()}[/cyan]")


def main() -> None:
    """Entry point. Wraps `cli` in Typer's single-command runner."""
    # Windows gives redirected output an old encoding that can't hold "✓".
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8")
    typer.run(cli)


# Keep `app` for the existing entry point in pyproject.toml
app = main


if __name__ == "__main__":
    main()
