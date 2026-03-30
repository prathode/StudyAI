"""
Command-line interface for StudyAI.
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn
from rich.table import Table

from .config.settings import load_config, Config
from .llm.router import create_router
from .llm.cache import create_cache
from .pipeline.orchestrator import PipelineOrchestrator
from .output.pdf import PDFGenerator
from .utils.logger import setup_logging, get_logger

console = Console()
logger = get_logger(__name__)


@click.group()
@click.option('--config', '-c', type=click.Path(exists=True), help='Path to config file')
@click.option('--log-level', '-l', type=click.Choice(['DEBUG', 'INFO', 'WARNING', 'ERROR']), help='Log level')
@click.pass_context
def cli(ctx, config: Optional[str], log_level: Optional[str]):
    """
    StudyAI - Production-grade multi-agent system for exam preparation.

    Transform lecture transcripts and slides into comprehensive study notes
    using multiple LLM providers with intelligent routing.
    """
    # Ensure context object exists
    ctx.ensure_object(dict)

    # Load configuration
    try:
        cfg = load_config(config_path=Path(config) if config else None)

        # Override log level if specified
        if log_level:
            cfg.app.log_level = log_level
            cfg.logging.level = log_level

        # Setup logging
        setup_logging(
            level=cfg.logging.level,
            log_format=cfg.logging.format,
            log_file=cfg.logging.file,
            console=cfg.logging.console,
            max_size_mb=cfg.logging.max_size_mb,
            backup_count=cfg.logging.backup_count,
        )

        # Create necessary directories
        cfg.ensure_directories()

        ctx.obj['config'] = cfg
        ctx.obj['router'] = None
        ctx.obj['cache'] = None

        logger.info("cli_started", config_file=config or "default")

    except Exception as e:
        console.print(f"[red]Error loading configuration: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.option('--input', '-i', required=True, type=click.Path(exists=True), help='Input dataset JSON file')
@click.option('--output', '-o', type=click.Path(), help='Output directory (overrides config)')
@click.option('--parallel', '-p', type=int, help='Lecture parallelism (overrides config)')
@click.pass_context
def process(ctx, input: str, output: Optional[str], parallel: Optional[int]):
    """
    Process lectures through the complete pipeline.

    Reads dataset.json, processes each lecture through all agents,
    and generates final exam notes.
    """
    # Run async command
    asyncio.run(_process_async(ctx, input, output, parallel))


async def _process_async(ctx, input: str, output: Optional[str], parallel: Optional[int]):
    """Async implementation of process command."""
    cfg: Config = ctx.obj['config']

    # Override config with CLI args if provided
    if output:
        cfg.io.output_dir = output
    if parallel:
        cfg.processing.lecture_parallelism = parallel

    try:
        # Initialize cache
        cache = create_cache(cfg.cache)
        ctx.obj['cache'] = cache

        # Initialize router
        with console.status("[bold green]Initializing LLM providers...", spinner="dots"):
            router = await create_router(cfg, cache=cache)
            ctx.obj['router'] = router

        # Show provider info
        table = Table(title="LLM Providers")
        table.add_column("Provider", style="cyan")
        table.add_column("Models", style="magenta")
        table.add_column("Status", style="green")

        for provider_name, provider in router.providers.items():
            cfg = router.provider_configs.get(provider_name)
            model_count = len(cfg.models) if cfg else 0
            table.add_row(provider_name, str(model_count), "✓ Active")

        console.print(table)

        # Create orchestrator
        orchestrator = PipelineOrchestrator(
            config=cfg,
            router=router,
            cache=cache,
        )
        ctx.obj['orchestrator'] = orchestrator

        # Load dataset
        with console.status("[bold green]Loading dataset...", spinner="dots"):
            dataset = await orchestrator.load_dataset(input)

        console.print(f"[green]✓[/green] Loaded {len(dataset)} lectures")

        # Process lectures
        parallelism = cfg.processing.lecture_parallelism
        console.print(f"[blue]Processing with parallelism={parallelism}[/blue]")

        semaphore = asyncio.Semaphore(parallelism)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("[green]Processing lectures...", total=len(dataset))

            lecture_bundles = await orchestrator.process_lectures(dataset, semaphore)
            progress.update(task, completed=len(dataset))

        # Generate final notes
        if lecture_bundles:
            with console.status("[bold green]Generating final exam notes...", spinner="dots"):
                final_notes = await orchestrator.generate_final_notes(lecture_bundles)

            console.print("[green]✓[/green] Final exam notes generated")
        else:
            console.print("[yellow]⚠[/yellow] No lectures were processed successfully")

        # Print metrics
        orchestrator.print_metrics_summary()

        # Save metrics to file
        metrics_path = Path(cfg.io.output_dir) / "metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(orchestrator.get_metrics_summary(), f, indent=2, default=str)

        console.print(f"[dim]Metrics saved to {metrics_path}[/dim]")

    except Exception as e:
        logger.error("process_failed", error=str(e), exc_info=True)
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)

    finally:
        # Cleanup
        if 'router' in ctx.obj and ctx.obj['router']:
            for provider in ctx.obj['router'].providers.values():
                if hasattr(provider, 'close'):
                    await provider.close()


@cli.command()
@click.option('--input', '-i', required=True, type=click.Path(exists=True), help='Input directory with markdown files')
@click.option('--output', '-o', type=click.Path(), help='Output directory for PDFs')
@click.pass_context
def pdf(ctx, input: str, output: Optional[str]):
    """
    Convert markdown files to PDFs.

    Takes markdown files from input directory and generates PDFs
    with professional formatting.
    """
    cfg: Config = ctx.obj['config']

    if output:
        output_dir = Path(output)
    else:
        output_dir = Path(cfg.io.output_dir) / "pdfs"

    try:
        pdf_gen = PDFGenerator(cfg)

        input_dir = Path(input)
        output_dir.mkdir(parents=True, exist_ok=True)

        with console.status("[bold green]Converting markdown to PDF...", spinner="dots"):
            pdf_files = pdf_gen.convert_directory(input_dir, output_dir)

        console.print(f"[green]✓[/green] Generated {len(pdf_files)} PDF files")
        for pdf in pdf_files:
            console.print(f"  - {pdf.name}")

    except Exception as e:
        logger.error("pdf_conversion_failed", error=str(e))
        console.print(f"[red]Error: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.pass_context
def test_providers(ctx):
    """Test connectivity to all configured providers."""
    cfg: Config = ctx.obj['config']

    async def run_test():
        try:
            router = ctx.obj.get('router')
            if not router:
                with console.status("[bold green]Initializing providers...", spinner="dots"):
                    router = await create_router(cfg)
                    ctx.obj['router'] = router

            table = Table(title="Provider Connectivity Test")
            table.add_column("Provider", style="cyan")
            table.add_column("Models", style="magenta")
            table.add_column("Status", style="green")

            for provider_name, provider in router.providers.items():
                models = router.get_available_models()
                model_names = [m['name'] for m in models if m['provider'] == provider_name]
                table.add_row(provider_name, ", ".join(model_names[:3]) + (f" +{len(model_names)-3}" if len(model_names) > 3 else ""), "✓ Connected")

            console.print(table)

        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            sys.exit(1)

    asyncio.run(run_test())


@cli.command()
@click.pass_context
def validate_config(ctx):
    """Validate configuration and show effective settings."""
    cfg: Config = ctx.obj['config']

    table = Table(title="Effective Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("App Name", cfg.app.name)
    table.add_row("Version", cfg.app.version)
    table.add_row("Log Level", cfg.logging.level)
    table.add_row("Output Dir", cfg.io.output_dir)
    table.add_row("Lecture Parallelism", str(cfg.processing.lecture_parallelism))
    table.add_row("Cache Enabled", str(cfg.cache.enabled))
    table.add_row("Cache Type", cfg.cache.type)
    table.add_row("PDF Engine", cfg.pdf.engine)

    console.print(table)

    # Show enabled providers
    providers_table = Table(title="Enabled Providers")
    providers_table.add_column("Provider", style="cyan")
    providers_table.add_column("Models", style="magenta")

    for name, pcfg in cfg.providers.items():
        if pcfg.enabled:
            model_names = [m.name for m in pcfg.models]
            providers_table.add_row(name, ", ".join(model_names))

    console.print(providers_table)


def main():
    """Main entry point."""
    try:
        cli(obj={})
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted by user[/yellow]")
        sys.exit(130)
    except Exception as e:
        console.print(f"[red]Fatal error: {e}[/red]")
        logger.error("fatal_error", error=str(e), exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()