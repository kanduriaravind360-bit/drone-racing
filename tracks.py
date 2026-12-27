"""
tracks.py - where the rings are. Run it to check and draw a track:  python tracks.py
Each ring: x, y, z of its centre [m], direction to fly through it [degrees]
Directions seen from above: 0 = +x (right), 90 = +y (up), 180 = -x (left), 270 = -y (down)
"""
import numpy as np

RING_RADIUS = 0.3          # [m]

TRACK_A = [                # 4 rings: only for checking the code
    ( 2.0,  0.0, 1.0,  90),
    ( 0.0,  2.0, 1.5, 180),
    (-2.0,  0.0, 1.0, 270),
    ( 0.0, -2.0, 1.5,   0),
]

TRACK_B = [                # 8 rings: the real track
    ( 0.0, -2.5, 1.0, 350),
    ( 2.5, -2.5, 1.0,  30),
    ( 4.0, -0.5, 1.5,  90),
    ( 2.5,  1.5, 1.5, 170),
    ( 0.5,  0.5, 1.0, 180),
    (-1.5,  1.8, 0.8, 175),
    (-3.8,  0.8, 1.6, 250),
    (-2.5, -1.5, 1.3, 320),
]


def check_and_draw(track, name):
    import matplotlib.pyplot as plt
    rings = np.array(track, dtype=float)
    points, angles = rings[:, :3], np.radians(rings[:, 3])
    facing = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    turn = lambda a, b: np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))

    print(f"{name}\nring -> next   distance   height change   angle off when leaving / arriving")
    total = 0
    for i in range(len(track)):
        j = (i + 1) % len(track)
        gap = points[j] - points[i]
        distance = np.linalg.norm(gap)
        total += distance
        leave, arrive = turn(facing[i], gap[:2]), turn(facing[j], gap[:2])
        warning = "" if 1.9 < distance < 3.1 and max(leave, arrive) < 60 else "   <-- check this one"
        print(f"  {i + 1} -> {j + 1}        {distance:.2f} m      {gap[2]:+.1f} m           {leave:3.0f} / {arrive:3.0f} deg{warning}")
    print(f"lap length: {total:.1f} m (straight lines)")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    loop = np.vstack([points, points[:1]])
    ax.plot(loop[:, 0], loop[:, 1], "--", color="0.75", zorder=1)
    for i, (p, f) in enumerate(zip(points, facing)):
        side = np.array([-f[1], f[0]]) * RING_RADIUS
        ax.plot([p[0] - side[0], p[0] + side[0]], [p[1] - side[1], p[1] + side[1]], color="tab:orange", lw=5, zorder=2)
        ax.annotate("", xy=p[:2] + 0.6 * f, xytext=p[:2], arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2))
        outward = np.sign((p[:2] - points[:, :2].mean(axis=0)) @ side) or 1
        ax.text(*(p[:2] + outward * side * 2), f"{i + 1}  ({p[2]} m)", ha="center", va="center", fontsize=11, weight="bold")
    ax.set(xlabel="x [m]", ylabel="y [m]", title=f"{name} from above (height in brackets)")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.margins(0.18)
    fig.tight_layout()
    fig.savefig(f"{name}.png", dpi=130)
    print(f"saved {name}.png")


if __name__ == "__main__":
    check_and_draw(TRACK_B, "track_b")