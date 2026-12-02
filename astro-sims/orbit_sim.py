import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button, TextBox
from collections import deque

# Units: AU, years, solar masses
from dynamics import G, advance, grav_acc, system_energy_L
DT = 0.003

TRAIL_LENGTH = 80
N_AST = 250

FOREIGN_MASS = 0.5
FOREIGN_VEL = np.array([0.0, -3.0, 0.0])


def init_bodies():
    names = []
    masses = []
    colors = []
    pos = []
    vel = []

    planet_data = [
        ("Sun",     1.0,      0.0,   1.0,   "yellow"),
        ("Mercury", 1.65e-7,  0.39,  0.24,  "orange"),
        ("Venus",   2.45e-6,  0.72,  0.62,  "gold"),
        ("Earth",   3.0e-6,   1.0,   1.0,   "deepskyblue"),
        ("Mars",    3.2e-7,   1.52,  1.88,  "red"),
        ("Jupiter", 9.5e-4,   5.2,   11.86, "saddlebrown"),
        ("Saturn",  2.8e-4,   9.58,  29.45, "khaki"),
        ("Uranus",  4.4e-5,   19.2,  84.0,  "cyan"),
        ("Neptune", 5.1e-5,   30.05, 164.8, "mediumpurple"),
    ]

    for name, m, r, T, col in planet_data:
        names.append(name)
        masses.append(m)
        colors.append(col)

        if r == 0.0:
            pos.append([0.0, 0.0, 0.0])
            vel.append([0.0, 0.0, 0.0])
        else:
            x, y, z = r, 0.0, 0.0
            v = 2 * np.pi * r / T
            pos.append([x, y, z])
            vel.append([0.0, v, 0.0])

    max_radius = max(r for _, _, r, _, _ in planet_data)

    return (
        names,
        np.array(masses, float),
        colors,
        np.array(pos, float),
        np.array(vel, float),
        max_radius,
    )


def orbital_elements(i, positions, velocities, masses):
    if i == 0:
        return None

    r = positions[i] - positions[0]
    v = velocities[i] - velocities[0]
    r_norm = np.linalg.norm(r)
    v_norm = np.linalg.norm(v)
    if r_norm == 0.0:
        return None

    mu = G * (masses[0] + masses[i])
    h_vec = np.cross(r, v)
    h = np.linalg.norm(h_vec)
    if h == 0.0:
        return None

    e_vec = (np.cross(v, h_vec) / mu) - (r / r_norm)
    e = np.linalg.norm(e_vec)
    eps = 0.5 * v_norm**2 - mu / r_norm
    a = np.inf if eps >= 0 else -mu / (2 * eps)
    inc = np.degrees(np.arccos(np.clip(h_vec[2] / h, -1, 1)))

    return a, e, inc


def hill_radius(i, elems, masses):
    if i == 0 or elems is None:
        return None
    a, e, _ = elems
    if not np.isfinite(a) or a <= 0:
        return None
    return a * (masses[i] / (3.0 * masses[0])) ** (1.0 / 3.0)


def marker_size(name):
    if name == "Sun":
        return 260
    if name in ("Jupiter", "Saturn"):
        return 170
    return 110


# --------------- simulation state ---------------

names, masses, colors, positions, velocities, max_r = init_bodies()
acc = grav_acc(positions, masses)

# keep originals for reset-body and reset-solar
initial_positions = positions.copy()
initial_velocities = velocities.copy()
initial_masses = masses.copy()
initial_names = names.copy()
initial_colors = colors.copy()
n_initial = len(names)

selected = 3   # Earth
dragging = False
drag_z = False
last_mouse_xy = None
paused = False
total_E = None
total_L = None
edit_visible = False

# --------------- figure and UI ---------------

fig = plt.figure(figsize=(9, 8))
# left column for controls
fig.subplots_adjust(left=0.32, right=0.98, bottom=0.05, top=0.95)

ax = fig.add_subplot(111, projection="3d")
fig.patch.set_facecolor("black")
ax.set_facecolor("black")
ax.set_xlabel("X (AU)", color="white")
ax.set_ylabel("Y (AU)", color="white")
ax.set_zlabel("Z (AU)", color="white")
ax.tick_params(colors="white")
ax.set_box_aspect([1, 1, 1])

lim = max_r * 1.1
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_zlim(-lim, lim)
axis_lim = lim

# stats text in the top-right corner
info_text = fig.text(
    0.78, 0.97, "",
    color="white", fontsize=10, ha="left", va="top",
)

# vertical layout for controls (left column)
y_pos_label  = 0.82
y_pos_box    = 0.78
y_vel_label  = 0.74
y_vel_box    = 0.70
y_mass_label = 0.66
y_mass_box   = 0.62
y_apply      = 0.54
y_reset      = 0.46
y_edit       = 0.36   # Edit body button
y_pause      = 0.26
y_add        = 0.18
y_reset_sys  = 0.10

# Edit body button (always visible)
ax_edit = fig.add_axes([0.02, y_edit, 0.26, 0.06])
edit_button = Button(ax_edit, "Edit body")

# Labels + text boxes for the edit panel (shown/hidden by Edit body)

# Position label + box
ax_label_pos = fig.add_axes([0.02, y_pos_label + 0.02, 0.26, 0.03])
ax_label_pos.axis("off")
ax_label_pos.text(0.0, 0.0, "Position (x, y, z)", color="white", fontsize=9)

ax_pos_box = fig.add_axes([0.02, y_pos_box, 0.26, 0.05])
pos_box = TextBox(ax_pos_box, "", initial="")

# Velocity label + box
ax_label_vel = fig.add_axes([0.02, y_vel_label + 0.02, 0.26, 0.03])
ax_label_vel.axis("off")
ax_label_vel.text(0.0, 0.0, "Velocity (vx, vy, vz)", color="white", fontsize=9)

ax_vel_box = fig.add_axes([0.02, y_vel_box, 0.26, 0.05])
vel_box = TextBox(ax_vel_box, "", initial="")

# Mass label + box
ax_label_mass = fig.add_axes([0.02, y_mass_label + 0.02, 0.26, 0.03])
ax_label_mass.axis("off")
ax_label_mass.text(0.0, 0.0, "Mass (Msun, controls gravity)", color="white", fontsize=9)

ax_mass_box = fig.add_axes([0.02, y_mass_box, 0.26, 0.05])
mass_box = TextBox(ax_mass_box, "", initial="")

# Apply / Reset buttons
ax_apply = fig.add_axes([0.02, y_apply, 0.26, 0.06])
apply_button = Button(ax_apply, "Apply changes")

ax_reset = fig.add_axes([0.02, y_reset, 0.26, 0.06])
reset_button = Button(ax_reset, "Reset body")

# hide edit panel initially
for lbl in (ax_label_pos, ax_label_vel, ax_label_mass):
    lbl.set_visible(False)

for panel_ax in (ax_pos_box, ax_vel_box, ax_mass_box, ax_apply, ax_reset):
    panel_ax.set_visible(False)

# always-visible lower controls
ax_pause = fig.add_axes([0.02, y_pause, 0.26, 0.06])
pause_button = Button(ax_pause, "Pause")

ax_add = fig.add_axes([0.02, y_add, 0.26, 0.06])
add_button = Button(ax_add, "Add foreign object")

ax_reset_sys = fig.add_axes([0.02, y_reset_sys, 0.26, 0.06])
reset_sys_button = Button(ax_reset_sys, "Reset solar system")

# scatter + labels
base_sizes = np.array([marker_size(n) for n in names], float)
sizes = base_sizes.copy()
sizes[selected] *= 1.6

scatter = ax.scatter(
    positions[:, 0],
    positions[:, 1],
    positions[:, 2],
    s=sizes, c=colors,
    depthshade=True, picker=True,
)

labels = []
for i, n in enumerate(names):
    txt = ax.text(
        positions[i, 0],
        positions[i, 1],
        positions[i, 2],
        n, color="white", fontsize=8,
    )
    labels.append(txt)

# trails
trail_history = [deque(maxlen=TRAIL_LENGTH) for _ in range(len(names))]
trail_lines = []
for i in range(len(names)):
    line, = ax.plot(
        [positions[i, 0]], [positions[i, 1]], [positions[i, 2]],
        linewidth=1, color=colors[i], alpha=0.7,
    )
    trail_lines.append(line)

# Saturn ring
saturn_idx = names.index("Saturn")
theta_ring = np.linspace(0, 2 * np.pi, 80)
ring_radius = 0.6
ring_line, = ax.plot([], [], [], color="gray", linewidth=1, alpha=0.8)

# Hill sphere outline
theta_hill = np.linspace(0, 2 * np.pi, 100)
hill_line, = ax.plot([], [], [], "w--", linewidth=1, alpha=0.7)

# asteroid belt
ang = np.random.rand(N_AST) * 2 * np.pi
r_ast = np.random.uniform(2.0, 3.5, size=N_AST)
z_ast = np.random.normal(0.0, 0.05, size=N_AST)
x_ast = r_ast * np.cos(ang)
y_ast = r_ast * np.sin(ang)
ax.scatter(x_ast, y_ast, z_ast, s=4, c="gray", alpha=0.4)


def refresh_ring():
    p = positions[saturn_idx]
    x = p[0] + ring_radius * np.cos(theta_ring)
    y = p[1] + ring_radius * np.sin(theta_ring)
    z = np.full_like(x, p[2])
    ring_line.set_data(x, y)
    ring_line.set_3d_properties(z)


def refresh_hill(elems):
    if elems is None:
        hill_line.set_data([], [])
        hill_line.set_3d_properties([])
        return

    rH = hill_radius(selected, elems, masses)
    if rH is None:
        hill_line.set_data([], [])
        hill_line.set_3d_properties([])
        return

    cx, cy, cz = positions[selected]
    x = cx + rH * np.cos(theta_hill)
    y = cy + rH * np.sin(theta_hill)
    z = np.full_like(x, cz)
    hill_line.set_data(x, y)
    hill_line.set_3d_properties(z)


edit_message = ""


def refresh_info():
    global sizes

    i = selected
    speed = np.linalg.norm(velocities[i])
    r = np.linalg.norm(positions[i] - positions[0])

    lines = [
        f"Body: {names[i]}",
        f"Speed: {speed:.3f} AU / year",
        f"Distance from Sun: {r:.3f} AU",
        f"Mass: {masses[i]:.3e} Msun (sets its gravity)",
    ]

    if total_E is not None and total_L is not None:
        lines.append(f"Total system energy: {total_E:.3e}")
        lines.append(f"Total angular momentum |L|: {total_L:.3e}")

    elems = orbital_elements(i, positions, velocities, masses)
    if elems is not None:
        a, e, inc = elems
        if np.isfinite(a):
            lines.append(f"Semi-major axis a: {a:.3f} AU")
        lines.append(f"Eccentricity e: {e:.3f}")
        lines.append(f"Inclination i: {inc:.2f}°")

    if edit_message:
        lines.append(edit_message)
    info_text.set_text("\n".join(lines))
    refresh_hill(elems)

    sizes = base_sizes.copy()
    sizes[selected] *= 1.6
    scatter.set_sizes(sizes)


def fill_edit_boxes():
    i = selected
    x, y, z = positions[i]
    vx, vy, vz = velocities[i]
    pos_box.set_val(f"{x:.3f}, {y:.3f}, {z:.3f}")
    vel_box.set_val(f"{vx:.3f}, {vy:.3f}, {vz:.3f}")
    mass_box.set_val(f"{masses[i]:.6e}")


def toggle_edit_panel(_event):
    global edit_visible
    edit_visible = not edit_visible

    for lbl in (ax_label_pos, ax_label_vel, ax_label_mass):
        lbl.set_visible(edit_visible)

    for panel_ax in (ax_pos_box, ax_vel_box, ax_mass_box, ax_apply, ax_reset):
        panel_ax.set_visible(edit_visible)

    if edit_visible:
        fill_edit_boxes()

    fig.canvas.draw_idle()


def position_is_occupied(index, candidate):
    other_positions = np.delete(positions, index, axis=0)
    return np.any(np.all(other_positions == candidate, axis=1))


def set_edit_message(message):
    global edit_message
    edit_message = message
    refresh_info()
    fig.canvas.draw_idle()


def apply_changes(_event):
    global acc
    i = selected

    try:
        pos = np.array([float(v) for v in pos_box.text.split(",")])
        vel = np.array([float(v) for v in vel_box.text.split(",")])
        mass = float(mass_box.text)
        if pos.shape != (3,) or vel.shape != (3,):
            raise ValueError("Enter three coordinates per vector")
        if not np.isfinite([*pos, *vel, mass]).all() or mass <= 0:
            raise ValueError("Use finite values and positive mass")
        if position_is_occupied(i, pos):
            raise ValueError("Bodies cannot occupy the same position")
    except ValueError as error:
        set_edit_message(str(error))
        return
    positions[i], velocities[i], masses[i] = pos, vel, mass
    acc = grav_acc(positions, masses)
    set_edit_message("")


def reset_body(_event):
    global acc
    i = selected

    # only reset original solar-system bodies
    if i < n_initial:
        if position_is_occupied(i, initial_positions[i]):
            set_edit_message("Cannot reset: another body occupies the initial position.")
            return
        positions[i] = initial_positions[i]
        velocities[i] = initial_velocities[i]
        masses[i] = initial_masses[i]
        acc = grav_acc(positions, masses)
        set_edit_message("")
        if edit_visible:
            fill_edit_boxes()


def redraw_bodies():
    global scatter, base_sizes
    base_sizes = np.array([marker_size(name) for name in names], dtype=float)
    scatter.remove()
    scatter = ax.scatter(*positions.T, s=base_sizes, c=colors, depthshade=True, picker=True)


def reset_solar_system(_event):
    """
    Reset to the original 9-body solar system, remove all foreign objects,
    reset trails, labels, masses, and axes.
    """
    global names, masses, colors, positions, velocities, max_r, acc
    global trail_history
    global saturn_idx, axis_lim, selected, total_E, total_L, edit_message
    selected = min(selected, n_initial - 1)
    total_E = total_L = None
    edit_message = ""

    # restore originals
    names = initial_names.copy()
    masses = initial_masses.copy()
    colors = initial_colors.copy()
    positions = initial_positions.copy()
    velocities = initial_velocities.copy()
    max_r = max(np.linalg.norm(positions[i]) for i in range(len(names)) if names[i] != "Sun")
    acc = grav_acc(positions, masses)

    # reset axis limits
    lim_local = max_r * 1.1
    axis_lim = lim_local
    ax.set_xlim(-lim_local, lim_local)
    ax.set_ylim(-lim_local, lim_local)
    ax.set_zlim(-lim_local, lim_local)

    redraw_bodies()

    # labels
    for txt in labels:
        txt.remove()
    labels.clear()
    for i, nm in enumerate(names):
        txt = ax.text(
            positions[i, 0],
            positions[i, 1],
            positions[i, 2],
            nm,
            color="white",
            fontsize=8,
        )
        labels.append(txt)

    # trails
    for line in trail_lines:
        line.remove()
    trail_lines.clear()
    trail_history = [deque(maxlen=TRAIL_LENGTH) for _ in range(len(names))]
    for i in range(len(names)):
        line, = ax.plot(
            [positions[i, 0]], [positions[i, 1]], [positions[i, 2]],
            linewidth=1, color=colors[i], alpha=0.7,
        )
        trail_lines.append(line)

    # Saturn index for ring
    saturn_idx = names.index("Saturn")

    refresh_ring()
    refresh_info()
    if edit_visible:
        fill_edit_boxes()
    fig.canvas.draw_idle()


def on_pick(event):
    global selected
    if event.artist is not scatter or not len(event.ind):
        return
    selected = int(event.ind[0])
    set_edit_message("")
    if edit_visible:
        fill_edit_boxes()


def on_button_press(event):
    global dragging, drag_z, last_mouse_xy
    if event.inaxes is not ax or event.xdata is None or event.ydata is None:
        return
    if event.button == 3 and event.key == "shift":
        dragging, drag_z = True, False
        last_mouse_xy = (event.xdata, event.ydata)
    elif event.button == 3 and event.key == "control":
        dragging, drag_z = True, True
        last_mouse_xy = (event.xdata, event.ydata)
    else:
        dragging = False
        last_mouse_xy = None


def on_button_release(event):
    global dragging, last_mouse_xy
    dragging = False
    last_mouse_xy = None


def on_motion(event):
    global last_mouse_xy, acc
    if not dragging or event.inaxes is not ax:
        return
    if event.xdata is None or event.ydata is None:
        return

    x, y = event.xdata, event.ydata
    if last_mouse_xy is None:
        last_mouse_xy = (x, y)
        return

    dx = x - last_mouse_xy[0]
    dy = y - last_mouse_xy[1]
    last_mouse_xy = (x, y)

    scale = 10.0
    dx *= scale
    dy *= scale

    offset = [0, 0, dy] if drag_z else [dx, dy, 0]
    candidate = positions[selected] + offset
    if position_is_occupied(selected, candidate):
        return
    positions[selected] = candidate
    acc = grav_acc(positions, masses)


def on_scroll(event):
    if event.inaxes is not ax:
        return

    factor = 0.9 if event.button == "up" else 1.1

    def scaled(lim):
        mid = 0.5 * (lim[0] + lim[1])
        half = 0.5 * (lim[1] - lim[0]) * factor
        return mid - half, mid + half

    ax.set_xlim(*scaled(ax.get_xlim()))
    ax.set_ylim(*scaled(ax.get_ylim()))
    ax.set_zlim(*scaled(ax.get_zlim()))
    fig.canvas.draw_idle()


def on_pause(_event):
    global paused
    paused = not paused
    pause_button.label.set_text("Play" if paused else "Pause")


def on_add_foreign(_event):
    global names, masses, colors, positions, velocities, acc
    global axis_lim

    spawn_r = max_r * 1.2
    angle = np.random.rand() * 2 * np.pi
    pos0 = np.array([spawn_r * np.cos(angle), spawn_r * np.sin(angle), 0.0])

    names.append("Rogue")
    masses = np.append(masses, FOREIGN_MASS)
    colors.append("white")

    positions = np.vstack([positions, pos0])
    velocities = np.vstack([velocities, FOREIGN_VEL.copy()])

    trail_history.append(deque(maxlen=TRAIL_LENGTH))
    line, = ax.plot(
        [pos0[0]], [pos0[1]], [pos0[2]],
        linewidth=1, color="white", alpha=0.9,
    )
    trail_lines.append(line)

    labels.append(ax.text(*pos0, names[-1], color="white", fontsize=8))
    redraw_bodies()

    r = np.linalg.norm(pos0)
    if r > axis_lim:
        axis_lim = r * 1.1
        ax.set_xlim(-axis_lim, axis_lim)
        ax.set_ylim(-axis_lim, axis_lim)
        ax.set_zlim(-axis_lim, axis_lim)

    acc = grav_acc(positions, masses)


def step():
    global positions, velocities, acc, total_E, total_L

    if not paused:
        acc = advance(positions, velocities, masses, acc, DT)

    total_E, total_L = system_energy_L(positions, velocities, masses)


def animate(_frame):
    step()

    scatter._offsets3d = (
        positions[:, 0],
        positions[:, 1],
        positions[:, 2],
    )

    for i, history in enumerate(trail_history):
        history.append(positions[i].copy())
        h = np.array(history)
        trail_lines[i].set_data(h[:, 0], h[:, 1])
        trail_lines[i].set_3d_properties(h[:, 2])

    for i, txt in enumerate(labels):
        txt.set_position((positions[i, 0], positions[i, 1]))
        txt.set_3d_properties(positions[i, 2], zdir="z")

    refresh_ring()
    refresh_info()
    return (scatter, ring_line, hill_line, *trail_lines, *labels)


# wiring

fig.canvas.mpl_connect("pick_event", on_pick)
fig.canvas.mpl_connect("button_press_event", on_button_press)
fig.canvas.mpl_connect("button_release_event", on_button_release)
fig.canvas.mpl_connect("motion_notify_event", on_motion)
fig.canvas.mpl_connect("scroll_event", on_scroll)

edit_button.on_clicked(toggle_edit_panel)
apply_button.on_clicked(apply_changes)
reset_button.on_clicked(reset_body)
pause_button.on_clicked(on_pause)
add_button.on_clicked(on_add_foreign)
reset_sys_button.on_clicked(reset_solar_system)

if __name__ == "__main__":
    anim = FuncAnimation(fig, animate, interval=35, blit=False)
    plt.tight_layout()
    plt.show()
