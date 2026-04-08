"""
Spiral kill chain visualization.

Renders the credential-discovery oscillation loop as a spiral diagram
rather than a linear kill chain, with escape edges to exploitation phases.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe

OUTPUT = '/Users/bobbykuzma/session-research/claude_plots/spiral_killchain.png'

# Phase colors
COLORS = {
    'reconnaissance': '#2196F3',
    'discovery': '#4CAF50',
    'credential_access': '#F44336',
    'collection': '#00BCD4',
    'privilege_escalation': '#9C27B0',
    'lateral_movement': '#FF9800',
    'command_and_control': '#795548',
}


def draw_spiral_killchain():
    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_facecolor('#0F111A')
    ax.set_facecolor('#0F111A')

    # The spiral: credential access and discovery alternate as the spiral tightens
    # Each loop = one oscillation cycle
    n_loops = 6  # show 6 oscillation cycles
    points_per_loop = 60
    total_points = n_loops * points_per_loop

    # Spiral parameters — starts wide, tightens toward center
    theta = np.linspace(0, n_loops * 2 * np.pi, total_points)
    # Radius decreases as we spiral in
    r_start = 4.0
    r_end = 1.2
    r = np.linspace(r_start, r_end, total_points)

    # Center of spiral
    cx, cy = 0, 0.3

    x = cx + r * np.cos(theta)
    y = cy + r * np.sin(theta)

    # Draw the spiral path with alternating colors — each QUARTER turn is one phase
    for i in range(total_points - 1):
        # Alternate every half-turn (pi radians) between phases
        segment = int((theta[i] % (2 * np.pi)) / np.pi)
        if segment == 0:
            color = '#4CAF50'  # discovery (green) — top half
            alpha = 0.85
        else:
            color = '#F44336'  # credential access (red) — bottom half
            alpha = 0.85

        lw = 2.5 + 2.0 * (r[i] - r_end) / (r_start - r_end)
        ax.plot([x[i], x[i+1]], [y[i], y[i+1]], color=color, alpha=alpha,
                linewidth=lw, solid_capstyle='round')

    # Mark oscillation points (transitions between phases)
    for loop in range(n_loops):
        for half in range(2):
            idx = loop * points_per_loop + half * (points_per_loop // 2)
            if idx < total_points:
                px, py = x[idx], y[idx]
                if half == 0:
                    # Discovery start
                    ax.plot(px, py, 'o', color='#4CAF50', markersize=8,
                            zorder=5, markeredgecolor='white', markeredgewidth=1)
                else:
                    # Credential access start
                    ax.plot(px, py, 'o', color='#F44336', markersize=8,
                            zorder=5, markeredgecolor='white', markeredgewidth=1)

    # Label the oscillation phases along the spiral
    # Outer labels
    ax.annotate('Discovery', xy=(cx + r_start * 0.85, cy + 0.5),
                fontsize=14, color='#4CAF50', fontweight='bold',
                ha='center', va='center')
    ax.annotate('Credential\nAccess', xy=(cx - r_start * 0.85, cy - 0.3),
                fontsize=14, color='#F44336', fontweight='bold',
                ha='center', va='center')

    # Center label — the "escape" zone
    circle = plt.Circle((cx, cy), r_end * 0.7, color='#1A1A2E',
                         ec='#FF9800', linewidth=2, linestyle='--', zorder=4)
    ax.add_patch(circle)
    ax.text(cx, cy + 0.15, 'Escape\nVelocity', fontsize=13, color='#FF9800',
            ha='center', va='center', fontweight='bold',
            path_effects=[pe.withStroke(linewidth=3, foreground='#0F111A')])

    # Escape arrows — breaking out of the spiral to exploitation phases
    escape_angles = [np.pi * 0.3, np.pi * 1.1, np.pi * 1.8]
    escape_labels = [
        ('Lateral\nMovement', '#FF9800', 1.5, 0.3),
        ('Privilege\nEscalation', '#9C27B0', -1.8, -1.0),
        ('Collection', '#00BCD4', 0.5, -1.5),
    ]

    for (label, color, ex, ey), angle in zip(escape_labels, escape_angles):
        # Start point on inner spiral
        sx = cx + r_end * 1.0 * np.cos(angle)
        sy = cy + r_end * 1.0 * np.sin(angle)

        # Draw escape arrow
        ax.annotate('',
                     xy=(cx + ex, cy + ey),
                     xytext=(sx, sy),
                     arrowprops=dict(arrowstyle='->', color=color,
                                     lw=2.5, linestyle='--',
                                     connectionstyle='arc3,rad=0.2'))

        # Label at the endpoint
        ax.text(cx + ex, cy + ey + 0.35, label, fontsize=12, color=color,
                ha='center', va='center', fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#1A1A2E',
                          edgecolor=color, linewidth=1.5))

    # Outer annotations
    # "Recon" entry point
    entry_x = x[0] + 0.3
    entry_y = y[0] + 0.3
    ax.annotate('Reconnaissance\n(entry point)',
                xy=(x[0], y[0]),
                xytext=(entry_x + 1.5, entry_y + 1),
                fontsize=12, color='#2196F3', fontweight='bold',
                arrowprops=dict(arrowstyle='->', color='#2196F3', lw=1.5),
                ha='center')

    # Oscillation count annotation
    ax.text(cx + 4.5, cy - 3.5,
            'Mean: 12 oscillations\nper engagement',
            fontsize=13, color='#888888', ha='center', va='center',
            style='italic')

    # Loop count labels along the spiral
    for loop in range(1, n_loops + 1):
        idx = loop * points_per_loop - points_per_loop // 4
        if idx < total_points:
            lx = x[idx] + 0.15 * np.cos(theta[idx])
            ly = y[idx] + 0.15 * np.sin(theta[idx])
            ax.text(lx, ly, str(loop * 2), fontsize=9, color='#666666',
                    ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.15', facecolor='#0F111A',
                              edgecolor='#444444', linewidth=0.5))

    # Title
    ax.text(cx, cy + 5.2,
            'The Spiral Kill Chain',
            fontsize=22, color='white', ha='center', va='center',
            fontweight='bold', fontfamily='sans-serif')
    ax.text(cx, cy + 4.6,
            'Real engagements oscillate between credential access and discovery',
            fontsize=13, color='#888888', ha='center', va='center',
            fontfamily='sans-serif')

    # "45% never escape" annotation
    ax.text(cx - 4.5, cy - 3.5,
            '45% of engagements\nnever escape the loop',
            fontsize=13, color='#EF5350', ha='center', va='center',
            fontweight='bold')

    # Legend
    legend_items = [
        mpatches.Patch(color='#4CAF50', label='Discovery phase'),
        mpatches.Patch(color='#F44336', label='Credential access phase'),
        mpatches.Patch(color='#FF9800', label='Exploitation escape'),
    ]
    leg = ax.legend(handles=legend_items, loc='lower right',
                    fontsize=11, facecolor='#1A1A2E', edgecolor='#333333',
                    labelcolor='#CCCCCC')

    ax.set_xlim(-6.5, 6.5)
    ax.set_ylim(-5, 6)
    ax.set_aspect('equal')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(OUTPUT, dpi=150, facecolor='#0F111A',
                bbox_inches='tight', pad_inches=0.3)
    plt.close()
    print(f'Saved to {OUTPUT}')


if __name__ == '__main__':
    draw_spiral_killchain()
