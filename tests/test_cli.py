import pathlib

from fabspc.cli import main

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "sample_ald_thickness.csv"
SITES = ",".join(f"site{i}" for i in range(1, 10))


def test_cli_column(capsys):
    assert main(["analyze", str(DATA), "--column", "mean_thickness",
                 "--baseline", "100", "--rules", "1"]) == 0
    out = capsys.readouterr().out
    assert "Individuals chart" in out and "Rule 1" in out


def test_cli_sites_with_screening_and_plot(tmp_path, capsys):
    png = tmp_path / "c.png"
    assert main(["analyze", str(DATA), "--sites", SITES, "--screen-fliers", "--gauge", "0.4",
                 "--baseline", "100", "--lsl", "95", "--usl", "105", "--plot", str(png)]) == 0
    out = capsys.readouterr().out
    assert "Flier screening" in out and "Cpk" in out
    assert png.exists() and png.stat().st_size > 1000
