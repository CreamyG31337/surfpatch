"""Synthetic tests for surfpatch.maputil (north_arrow, coord_grid, scale_bar)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from surfpatch.maputil import coord_grid, north_arrow, scale_bar


def test_map_furniture_renders_cleanly(tmp_path):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([2000, 2050, 2050, 2000, 2000], [1000, 1000, 1030, 1030, 1000])
    ax.set_xlim(1990, 2060)
    ax.set_ylim(990, 1040)
    ax.set_aspect("equal")

    step = coord_grid(ax)
    assert step in (10.0, 20.0, 25.0)
    na = north_arrow(ax, size_in=0.6, corner="upper right")
    assert na is not None
    # rotated plan: the 'N' sits in the direction of north (here 90 deg CCW from up = page left)
    nr = north_arrow(ax, size_in=0.6, corner="upper left", rotation_deg=90.0)
    n_text = [t for t in nr.texts if t.get_text() == "N"][0]
    nx, ny = n_text.get_position()
    assert nx < -1.0 and abs(ny) < 1e-9
    # transparent: no background disc (only the two ring circles)
    nt = north_arrow(ax, size_in=0.6, corner="lower right", background_alpha=0.0)
    assert sum(type(p).__name__ == "Circle" for p in nt.patches) == 2
    # default is semi-transparent: disc at background_alpha, arrow parts at alpha; alpha=1 keeps them solid
    disc = [p for p in na.patches if type(p).__name__ == "Circle" and p.get_alpha() == 0.35]
    assert len(disc) == 1
    assert all(a.get_alpha() == 0.75 for a in [*na.lines, *na.texts])
    ns = north_arrow(ax, size_in=0.6, corner="lower left", alpha=1.0)
    assert all(a.get_alpha() is None for a in ns.lines)
    sb_len = scale_bar(ax, corner="lower left")
    assert sb_len > 0

    fig2, ax2 = plt.subplots()
    ax2.set_xlim(2000.0, 2001.0)
    ax2.set_ylim(1000.0, 1001.0)
    assert coord_grid(ax2, step=0.25) == 0.25
    assert [t.get_text() for t in ax2.get_xticklabels()][:2] == ["2000.00", "2000.25"]
    plt.close(fig2)

    out = tmp_path / "plan.pdf"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists() and out.stat().st_size > 1000
