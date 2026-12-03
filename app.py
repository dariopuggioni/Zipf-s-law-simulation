import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.widgets import Button, RadioButtons, TextBox
from model import compute_metrics, init_cities, run_flips


def format_pop(val: float) -> str:
    """Formatta il numero di abitanti in modo compatto."""
    if val >= 1e9 or (0 < val < 1):
        return f"{val:.2e}"
    if val >= 1e6:
        return f"{val / 1e6:.2f}M"
    if val >= 1e4:
        return f"{val:,.0f}"
    return f"{val:,.1f}"


def parse_num(text: str, default: float, min_val: float, max_val: float) -> float:
    """Converte in sicurezza una stringa in numero entro [min_val, max_val]."""
    try:
        val = float(text.strip().replace(",", "."))
        return max(min_val, min(max_val, val)) if np.isfinite(val) else default
    except ValueError:
        return default


class FastBlitter:
    """Ridisegna solo gli elementi mobili sullo sfondo statico (~100 FPS)."""

    def __init__(self, fig, artists):
        self.fig = fig
        self.artists = artists
        self.bg = None
        for art in self.artists:
            art.set_animated(True)
        fig.canvas.mpl_connect("draw_event", self._on_draw)

    def _draw_artists(self):
        for art in self.artists:
            if art.get_visible():
                art.axes.draw_artist(art)

    def _on_draw(self, event):
        if event is None or event.canvas is self.fig.canvas:
            self.bg = self.fig.canvas.copy_from_bbox(self.fig.bbox)
            self._draw_artists()

    def update(self, full_redraw: bool = False):
        if full_redraw or self.bg is None:
            self.fig.canvas.draw_idle()
        else:
            self.fig.canvas.restore_region(self.bg)
            self._draw_artists()
            self.fig.canvas.blit(self.fig.bbox)
            self.fig.canvas.flush_events()


# --- Stato iniziale ---
state = {
    "n_cities": 1000,
    "s0": 10000.0,
    "s_min": 500.0,
    "shock_pct": 3.0,
    "target_speed": 1000.0,
    "batch_size": 200,
    "custom_flips": 500,
    "every_flip": False,
    "use_floor": True,
    "running": False,
    "steps": 0,
    "pops": init_cities(1000, 10000.0),
    "last_tick": None,
    "flip_acc": 0.0,
    "scatter_ylim": None,
    "bar_xlim": None,
    "actual_fps": 0.0,
    "fps_count": 0,
    "fps_t0": time.perf_counter(),
}

rng = np.random.default_rng()

# --- Finestra e layout ---
fig = plt.figure(figsize=(13.2, 7.1))
plt.subplots_adjust(left=0.075, right=0.975, top=0.80, bottom=0.29, wspace=0.25)
ax_scatter = fig.add_subplot(1, 2, 1)
ax_bar = fig.add_subplot(1, 2, 2)

# 1. Pannello KPI in alto
kpi_titles = ["SIMULATED FLIPS", "ZIPF EXPONENT (ζ)", "PARETO EXPONENT (α)", "FLOOR / ACTUAL SPEED"]
kpi_boxes = []
for idx, title in enumerate(kpi_titles):
    ax_kpi = fig.add_axes([0.075 + idx * 0.228, 0.85, 0.210, 0.10], facecolor="#f8fafc")
    ax_kpi.set(xticks=[], yticks=[])
    for spine in ax_kpi.spines.values():
        spine.set(edgecolor="#cbd5e1", linewidth=1.2)
    ax_kpi.text(0.5, 0.74, title, ha="center", va="center", fontsize=8.5, fontweight="bold", color="#64748b")
    kpi_boxes.append(
        ax_kpi.text(0.5, 0.30, "-", ha="center", va="center", fontsize=14, fontweight="bold", color="#0f172a")
    )

# 2. Grafico Sinistro: Rank-Size (Log-Log)
ax_scatter.set(
    xscale="log",
    yscale="log",
    xlabel="Rank (R) [log scale]",
    ylabel="Population (S) [log scale]",
)
ax_scatter.set_title("Rank-Size Distribution (Log-Log)", fontsize=11, fontweight="bold")
ax_scatter.grid(True, which="both", linestyle=":", alpha=0.4)

ranks = np.arange(1, state["n_cities"] + 1)
scatter = ax_scatter.scatter(ranks, state["pops"], s=11, color="#2563eb", alpha=0.75, label="Simulated Cities")
ideal_line, = ax_scatter.plot(ranks, (state["n_cities"] * state["s_min"]) / ranks, "r--", lw=1.8, label="Theoretical Zipf (ζ = 1)")
floor_line = ax_scatter.axhline(state["s_min"], color="#16a34a", ls=":", lw=1.8, label="Minimum Floor (S_min)")
ax_scatter.legend(loc="upper right", fontsize=8.5)

# 3. Grafico Destro: Top 12 Cities Barplot
TOP_N = 12
bar_ranks = np.arange(1, TOP_N + 1)
y_pos = np.arange(TOP_N)[::-1]

bars = ax_bar.barh(y_pos, np.full(TOP_N, state["s0"]), height=0.62, color="#2563eb", alpha=0.82, zorder=2, label="Simulated Population (S_R)")
ideal_markers, = ax_bar.plot(state["s0"] / bar_ranks, y_pos, "none", marker="|", ms=16, mew=2.6, color="#dc2626", zorder=4, label="Ideal Zipf (S_1 / R)")
bar_labels = [ax_bar.text(state["s0"], y_pos[i], "", va="center", ha="left", fontsize=8, color="#334155") for i in range(TOP_N)]

ax_bar.set(yticks=y_pos, yticklabels=[f"#{r}" for r in bar_ranks], xlabel="Population (Inhabitants)")
ax_bar.xaxis.set_major_formatter(FuncFormatter(lambda x, _: format_pop(x)))
ax_bar.set_title("Top 12 Cities — Population vs. Ideal Zipf", fontsize=11, fontweight="bold")
ax_bar.grid(True, axis="x", linestyle=":", alpha=0.4)
ax_bar.legend(loc="lower right", fontsize=8.5)


# 4. Controlli in basso
def make_box(rect, label, initial):
    return TextBox(fig.add_axes(rect), label, initial=initial)


box_shock = make_box([0.155, 0.165, 0.085, 0.042], "Shock (±%) ", "3")
box_speed = make_box([0.155, 0.105, 0.085, 0.042], "Speed (flips/s) ", "1000")
box_batch = make_box([0.155, 0.045, 0.085, 0.042], "Batch (flips/fr) ", "200")

box_n = make_box([0.345, 0.165, 0.085, 0.042], "Cities (N) ", "1000")
box_s0 = make_box([0.345, 0.105, 0.085, 0.042], "Initial S0 ", "10000")
box_smin = make_box([0.345, 0.045, 0.085, 0.042], "Floor S_min ", "500")

radio_render = RadioButtons(
    fig.add_axes([0.455, 0.065, 0.165, 0.13]),
    ("1 Frame = 1 Flip", "Batch (Skip frames)"),
    active=1,
)
radio_model = RadioButtons(
    fig.add_axes([0.630, 0.065, 0.145, 0.13]),
    ("Gabaix (Floor)", "Pure Gibrat"),
    active=0,
)

btn_start = Button(fig.add_axes([0.795, 0.165, 0.180, 0.045]), "Start / Pause")
box_flips = make_box([0.835, 0.105, 0.065, 0.045], "Flips ", "500")
btn_run_flips = Button(fig.add_axes([0.905, 0.105, 0.070, 0.045]), "+Run")
btn_step1 = Button(fig.add_axes([0.795, 0.045, 0.086, 0.045]), "+1 Flip")
btn_reset = Button(fig.add_axes([0.889, 0.045, 0.086, 0.045]), "Reset")

radio_artists = [
    c for rb in (radio_render, radio_model) for c in rb.ax.get_children() if c.get_animated()
]
blitter = FastBlitter(fig, [*kpi_boxes, scatter, ideal_line, *bars, ideal_markers, *bar_labels, *radio_artists])


def refresh_plot():
    n = state["n_cities"]
    cur_ranks = np.arange(1, n + 1)
    stats = compute_metrics(state["pops"], state["use_floor"], state["s_min"])
    sorted_pops = stats["sorted_pops"]

    kpi_boxes[0].set_text(f"{state['steps']:,}")
    kpi_boxes[1].set_text(f"{stats['zeta']:.2f}")
    kpi_boxes[2].set_text(f"{stats['alpha']:.2f}" if stats["alpha"] < 99 else "∞")

    fps_tag = f" ({state['actual_fps']:.0f} fps)" if state["running"] else ""
    kpi_boxes[3].set_text(
        f"{stats['on_floor']:,} floor{fps_tag}" if state["use_floor"] else f"Min {format_pop(sorted_pops[-1])}{fps_tag}"
    )

    full_redraw = ax_scatter.get_xlim() != (1, n)
    if full_redraw:
        ax_scatter.set_xlim(1, n)

    if not ideal_line.get_visible():
        ideal_line.set_visible(True)
        full_redraw = True

    if state["use_floor"]:
        if not floor_line.get_visible():
            floor_line.set_visible(True)
            full_redraw = True
        ideal_line.set_data(cur_ranks, (n * state["s_min"]) / cur_ranks)
        floor_line.set_ydata([state["s_min"], state["s_min"]])
        y_min = min(state["s_min"] * 0.5, sorted_pops[-1] * 0.5)
        y_max = max(n * state["s_min"] * 2.5, sorted_pops[0] * 1.5, state["s0"] * 2.0)
    else:
        if floor_line.get_visible():
            floor_line.set_visible(False)
            full_redraw = True
        s1_ref = max(float(sorted_pops[0]), 1e-300)
        ideal_line.set_data(cur_ranks, s1_ref / cur_ranks)
        y_min = max(1e-300, sorted_pops[-1] * 0.5)
        y_max = max(1e-299, sorted_pops[0] * 1.5)
        if y_max / y_min < 10:
            y_min *= 0.3
            y_max *= 3.0

    if state["scatter_ylim"] != (y_min, y_max):
        ax_scatter.set_ylim(y_min, y_max)
        state["scatter_ylim"] = (y_min, y_max)
        full_redraw = True

    s1 = max(float(sorted_pops[0]), 1e-300)
    cur_xlim = state["bar_xlim"]
    if cur_xlim is None or s1 > cur_xlim * 0.90 or s1 < cur_xlim * 0.35:
        new_xlim = s1 * 1.32
        ax_bar.set_xlim(0, new_xlim)
        state["bar_xlim"] = new_xlim
        full_redraw = True
    else:
        new_xlim = cur_xlim

    scatter.set_offsets(np.column_stack((cur_ranks, sorted_pops)))

    k = min(TOP_N, n)
    ideal_pops = s1 / bar_ranks[:k]
    ideal_markers.set_data(ideal_pops, y_pos[:k])
    for i in range(k):
        pop_i = float(sorted_pops[i])
        bars[i].set_width(pop_i)
        bar_labels[i].set_x(max(pop_i, ideal_pops[i]) + new_xlim * 0.015)
        bar_labels[i].set_text(format_pop(pop_i))

    blitter.update(full_redraw=full_redraw)


def advance_and_draw(n_flips: int):
    state["pops"] = run_flips(state["pops"], n_flips, state["shock_pct"], state["use_floor"], state["s_min"], rng)
    state["steps"] += n_flips

    state["fps_count"] += 1
    now = time.perf_counter()
    if now - state["fps_t0"] >= 0.5:
        state["actual_fps"] = state["fps_count"] / (now - state["fps_t0"])
        state["fps_count"] = 0
        state["fps_t0"] = now

    refresh_plot()


def on_timer_tick():
    if not state["running"]:
        return
    now = time.perf_counter()
    if state["last_tick"] is None:
        state["last_tick"] = now
        return

    dt = now - state["last_tick"]
    state["last_tick"] = now

    if state["every_flip"]:
        state["flip_acc"] += dt * state["target_speed"]
        if state["flip_acc"] >= 1.0:
            state["flip_acc"] = min(state["flip_acc"] - 1.0, 1.0)
            advance_and_draw(1)
    else:
        advance_and_draw(state["batch_size"])


timer = fig.canvas.new_timer(interval=8)
timer.add_callback(on_timer_tick)
timer.start()


def sync_live_inputs():
    state["shock_pct"] = parse_num(box_shock.text, state["shock_pct"], 0.1, 99.0)
    state["target_speed"] = parse_num(box_speed.text, state["target_speed"], 1.0, 2000.0)
    state["batch_size"] = int(parse_num(box_batch.text, state["batch_size"], 1, 10000))
    state["custom_flips"] = int(parse_num(box_flips.text, state["custom_flips"], 1, 100000))
    new_smin = parse_num(box_smin.text, state["s_min"], 1.0, 1e12)
    if new_smin != state["s_min"]:
        state["s_min"] = new_smin
        if state["use_floor"]:
            state["pops"] = np.maximum(state["pops"], state["s_min"])


def reset_simulation(_event=None):
    state.update(running=False, last_tick=None, flip_acc=0.0, bar_xlim=None, scatter_ylim=None, steps=0)
    sync_live_inputs()
    state["n_cities"] = int(parse_num(box_n.text, state["n_cities"], 20, 20000))
    state["s0"] = parse_num(box_s0.text, state["s0"], 1.0, 1e12)
    state["pops"] = init_cities(state["n_cities"], state["s0"])
    refresh_plot()


def on_live_submit(_text=None):
    sync_live_inputs()
    state["flip_acc"] = 0.0
    refresh_plot()


def on_render_mode(label):
    sync_live_inputs()
    state["every_flip"] = label.startswith("1 Frame")
    state["flip_acc"] = 0.0


def on_model_mode(label):
    sync_live_inputs()
    state["use_floor"] = label.startswith("Gabaix")
    if state["use_floor"]:
        state["pops"] = np.maximum(state["pops"], state["s_min"])
    state["bar_xlim"] = None
    refresh_plot()


def on_start(_event):
    sync_live_inputs()
    state["running"] = not state["running"]
    state["last_tick"] = time.perf_counter() if state["running"] else None
    state["flip_acc"] = 0.0
    state["fps_count"] = 0
    state["fps_t0"] = time.perf_counter()
    if not state["running"]:
        refresh_plot()


def on_step1(_event):
    if not state["running"]:
        sync_live_inputs()
        advance_and_draw(1)


def on_run_custom(_event=None):
    if not state["running"]:
        sync_live_inputs()
        advance_and_draw(state["custom_flips"])


for box in (box_shock, box_speed, box_batch, box_smin):
    box.on_submit(on_live_submit)
box_flips.on_submit(on_run_custom)
box_n.on_submit(reset_simulation)
box_s0.on_submit(reset_simulation)

radio_render.on_clicked(on_render_mode)
radio_model.on_clicked(on_model_mode)
btn_start.on_clicked(on_start)
btn_step1.on_clicked(on_step1)
btn_run_flips.on_clicked(on_run_custom)
btn_reset.on_clicked(reset_simulation)

refresh_plot()
plt.show()
