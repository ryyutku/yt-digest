# src/yt_digest/cli.py

"""Command-line interface: yt-digest <url> [options]."""
from __future__ import annotations

import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from yt_digest import __version__
from yt_digest.pipeline import run

app = typer.Typer(
    name="yt-digest",
    help="Turn YouTube videos into structured study documents.",
    add_completion=False,
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"yt-digest {__version__}")
        raise typer.Exit()


@app.command()
def init_config() -> None:
    """Write a .env.example template to the current directory."""
    from importlib.resources import files
    template = files("yt_digest").joinpath(".env.example").read_text()
    Path(".env.example").write_text(template)
    console.print("Wrote .env.example — copy it to .env and fill in your keys.")

@app.command()
def main(
    url: str = typer.Argument(..., help="YouTube video URL"),
    output_dir: Path | None = typer.Option(
        None, "--output", "-o", help="Output directory (default: ./output)"
    ),
    no_screenshots: bool = typer.Option(
        False, "--no-screenshots", help="Skip screenshot capture (faster, no VLM)"
    ),
    whisper_model: str | None = typer.Option(
        None, "--whisper-model", help="Override WHISPER_MODEL from .env"
    ),
    llm_provider: str | None = typer.Option(
        None, "--llm-provider", help="Override LLM_PROVIDER (groq|openai-compat|ollama)"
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
        False, "--version", callback=_version_callback, is_eager=True
    ),
) -> None:
    """Download, transcribe, analyze, and screenshot a YouTube video."""
    # Apply overrides to config before the pipeline reads it
    if output_dir:
        import os
        os.environ["OUTPUT_DIR"] = str(output_dir)
        from yt_digest import config
        config.OUTPUT_DIR = output_dir
        output_dir.mkdir(parents=True, exist_ok=True)

    if whisper_model:
        import os
        os.environ["WHISPER_MODEL"] = whisper_model
        from yt_digest import config
        config.WHISPER_MODEL = whisper_model

    if llm_provider:
        import os
        os.environ["LLM_PROVIDER"] = llm_provider
        from yt_digest import config
        config.LLM_PROVIDER = llm_provider

    if llm_model:
        import os
        os.environ["LLM_MODEL"] = llm_model
        from yt_digest import config
        config.LLM_MODEL = llm_model

    if vlm_provider:
        import os
        os.environ["VLM_PROVIDER"] = vlm_provider
        from yt_digest import config
        config.VLM_PROVIDER = vlm_provider

    if vlm_model:
        import os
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
            )
        except KeyboardInterrupt:
            console.print("\n[yellow]Interrupted by user[/yellow]")
            raise typer.Exit(130)
        except Exception as e:
            console.print(f"\n[red]Error:[/red] {type(e).__name__}: {e}")
            raise typer.Exit(1)

    # Summary table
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

    pdf = output_path.with_suffix(".pdf")
    if pdf.exists():
        console.print(f"[green]✓[/green] PDF:    [cyan]{pdf.resolve()}[/cyan]")


if __name__ == "__main__":
    app()