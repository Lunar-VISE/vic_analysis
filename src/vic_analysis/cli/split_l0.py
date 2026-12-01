from pathlib import Path

import click

from vic_analysis.read.lv_pipeline import split_l0_file_by_band


@click.command()
@click.argument("l0file", type=click.STRING)
@click.option("--output", "-o", type=click.STRING, default=None)
def main(l0file: str, output: str | None) -> None:
    if output is None:
        output = str(Path.cwd())
    split_l0_file_by_band(l0file, output)
