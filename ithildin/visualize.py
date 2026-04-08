"""
Visualization module for knowledge graphs and analysis results.

Generates charts and graph visualizations for the presentation:
1. Knowledge accumulation curves
2. Phase distribution charts
3. Entity type breakdown
4. Causal graph visualizations
5. Cross-engagement comparison plots
6. Bottleneck analysis charts
"""

import json
import os
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from collections import Counter

# Style configuration
plt.rcParams.update({
    'figure.figsize': (12, 7),
    'font.size': 12,
    'axes.titlesize': 14,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})

# Color palette for phases
PHASE_COLORS = {
    'reconnaissance': '#2196F3',
    'credential_access': '#F44336',
    'discovery': '#4CAF50',
    'lateral_movement': '#FF9800',
    'privilege_escalation': '#9C27B0',
    'collection': '#00BCD4',
    'command_and_control': '#795548',
    'shell_operation': '#9E9E9E',
    'file_operation': '#607D8B',
    'other': '#BDBDBD',
}

ENTITY_COLORS = {
    'ip_address': '#2196F3',
    'hostname': '#4CAF50',
    'domain': '#FF9800',
    'service': '#F44336',
    'credential': '#9C27B0',
    'username': '#E91E63',
    'hash': '#D32F2F',
    'network_range': '#00BCD4',
    'share': '#795548',
    'url': '#607D8B',
    'file_path': '#9E9E9E',
    'tool': '#BDBDBD',
    'port': '#78909C',
}


def load_analysis(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def plot_phase_distribution(data: dict, output_dir: str):
    """Bar chart of operational phases across all engagements."""
    phases = data['phase_totals']
    # Exclude noise
    phases = {k: v for k, v in phases.items() if k not in ('shell_operation', 'other', 'file_operation')}

    labels = sorted(phases.keys(), key=lambda x: -phases[x])
    values = [phases[l] for l in labels]
    colors = [PHASE_COLORS.get(l, '#999') for l in labels]

    fig, ax = plt.subplots()
    bars = ax.barh(labels, values, color=colors)
    ax.set_xlabel('Total Commands')
    ax.set_title('Operational Phase Distribution Across Engagements')
    ax.invert_yaxis()

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + max(values)*0.01, bar.get_y() + bar.get_height()/2,
                str(val), va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'phase_distribution.png'))
    plt.close()


def plot_entity_type_distribution(data: dict, output_dir: str):
    """Pie chart of entity types discovered."""
    etypes = data['entity_type_totals']

    # Merge small categories
    total = sum(etypes.values())
    threshold = total * 0.02
    major = {k: v for k, v in etypes.items() if v >= threshold}
    minor_sum = sum(v for k, v in etypes.items() if v < threshold)
    if minor_sum > 0:
        major['other'] = major.get('other', 0) + minor_sum

    labels = sorted(major.keys(), key=lambda x: -major[x])
    values = [major[l] for l in labels]
    colors = [ENTITY_COLORS.get(l, '#999') for l in labels]

    fig, ax = plt.subplots()
    wedges, texts, autotexts = ax.pie(
        values, labels=labels, colors=colors,
        autopct='%1.1f%%', pctdistance=0.85, startangle=90
    )
    ax.set_title('Knowledge Atom Types Discovered')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'entity_type_distribution.png'))
    plt.close()


def plot_knowledge_accumulation_curves(data: dict, output_dir: str):
    """Overlay knowledge accumulation curves for multiple engagements."""
    fig, ax = plt.subplots()

    plotted = 0
    for eng in data['engagements']:
        curve = eng.get('knowledge_accumulation', [])
        if len(curve) < 3:
            continue

        times = [p[0] / 3600 for p in curve]  # convert to hours
        counts = [p[1] for p in curve]

        alpha = 0.3 if len(data['engagements']) > 10 else 0.6
        ax.plot(times, counts, alpha=alpha, linewidth=1.2)
        plotted += 1

    ax.set_xlabel('Time (hours from engagement start)')
    ax.set_ylabel('Cumulative Knowledge Atoms')
    ax.set_title(f'Knowledge Accumulation Curves ({plotted} engagements)')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'knowledge_accumulation.png'))
    plt.close()


def plot_knowledge_accumulation_normalized(data: dict, output_dir: str):
    """Normalized curves (0-100% of final knowledge) to show shape patterns."""
    fig, ax = plt.subplots()

    plotted = 0
    for eng in data['engagements']:
        curve = eng.get('knowledge_accumulation', [])
        if len(curve) < 5:
            continue

        times = [p[0] for p in curve]
        counts = [p[1] for p in curve]
        max_t = max(times) if max(times) > 0 else 1
        max_c = max(counts) if max(counts) > 0 else 1

        norm_t = [t / max_t for t in times]
        norm_c = [c / max_c * 100 for c in counts]

        alpha = 0.25 if len(data['engagements']) > 10 else 0.5
        ax.plot(norm_t, norm_c, alpha=alpha, linewidth=1.2)
        plotted += 1

    # Add reference line: linear discovery
    ax.plot([0, 1], [0, 100], 'k--', alpha=0.4, linewidth=1, label='Linear baseline')

    ax.set_xlabel('Normalized Time (0 = start, 1 = end)')
    ax.set_ylabel('% of Total Knowledge Discovered')
    ax.set_title(f'Normalized Knowledge Discovery Patterns ({plotted} engagements)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'knowledge_accumulation_normalized.png'))
    plt.close()


def plot_causal_metrics_scatter(data: dict, output_dir: str):
    """Scatter: entities vs causal edges, sized by sessions."""
    engagements = data['engagements']

    entities = [e.get('entity_count', e.get('entities', 0)) for e in engagements]
    causal = [e.get('causal_edge_count', e.get('causal_edges', 0)) for e in engagements]
    sessions = [e.get('session_count', max(1, e.get('commands', 1) // 20)) for e in engagements]
    critical_path = [e['critical_path_length'] for e in engagements]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # Entities vs causal edges
    sc = axes[0].scatter(entities, causal, s=[s*15 for s in sessions],
                         c=critical_path, cmap='YlOrRd', alpha=0.7, edgecolors='black', linewidths=0.5)
    axes[0].set_xlabel('Total Entities Discovered')
    axes[0].set_ylabel('Causal Edges')
    axes[0].set_title('Knowledge Scale vs Causal Complexity')
    cbar = plt.colorbar(sc, ax=axes[0])
    cbar.set_label('Critical Path Length')
    axes[0].grid(True, alpha=0.3)

    # Knowledge density vs parallelism ratio
    density = [e['knowledge_density'] for e in engagements]
    parallelism = [e['parallelism_ratio'] for e in engagements]
    axes[1].scatter(density, parallelism, s=[s*15 for s in sessions],
                    c='#2196F3', alpha=0.6, edgecolors='black', linewidths=0.5)
    axes[1].set_xlabel('Knowledge Density (entities/command)')
    axes[1].set_ylabel('Parallelism Ratio (cross-session/total causal)')
    axes[1].set_title('Efficiency vs Parallelism')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'causal_metrics_scatter.png'))
    plt.close()


def plot_bottleneck_analysis(data: dict, output_dir: str):
    """What entity types are most often bottlenecks?"""
    bottleneck_counts = data.get('bottleneck_type_counts', {})
    if not bottleneck_counts:
        return

    labels = sorted(bottleneck_counts.keys(), key=lambda x: -bottleneck_counts[x])
    values = [bottleneck_counts[l] for l in labels]
    colors = [ENTITY_COLORS.get(l, '#999') for l in labels]

    fig, ax = plt.subplots()
    bars = ax.barh(labels, values, color=colors)
    ax.set_xlabel('Frequency as Bottleneck Across Engagements')
    ax.set_title('Most Common Knowledge Bottleneck Types')
    ax.invert_yaxis()

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + max(values)*0.01, bar.get_y() + bar.get_height()/2,
                str(val), va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'bottleneck_analysis.png'))
    plt.close()


def plot_engagement_comparison(data: dict, output_dir: str):
    """Compare engagements by key metrics."""
    engagements = sorted(data['engagements'], key=lambda x: -x.get('causal_edge_count', x.get('causal_edges', 0)))
    if len(engagements) > 25:
        engagements = engagements[:25]

    labels = [e['engagement_id'][:12] for e in engagements]
    commands = [e.get('command_count', e.get('commands', 0)) for e in engagements]
    entities = [e.get('entity_count', e.get('entities', 0)) for e in engagements]
    causal = [e.get('causal_edge_count', e.get('causal_edges', 0)) for e in engagements]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.bar(x - width, commands, width, label='Commands', color='#2196F3', alpha=0.8)
    ax.bar(x, entities, width, label='Entities', color='#4CAF50', alpha=0.8)
    ax.bar(x + width, causal, width, label='Causal Edges', color='#F44336', alpha=0.8)

    ax.set_xlabel('Engagement')
    ax.set_ylabel('Count')
    ax.set_title('Top Engagements by Causal Complexity')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'engagement_comparison.png'))
    plt.close()


def plot_critical_path_distribution(data: dict, output_dir: str):
    """Histogram of critical path lengths."""
    lengths = [e['critical_path_length'] for e in data['engagements']
               if e['critical_path_length'] > 0]

    if not lengths:
        return

    fig, ax = plt.subplots()
    ax.hist(lengths, bins=range(0, max(lengths) + 2), color='#9C27B0',
            alpha=0.7, edgecolor='black', linewidth=0.5)
    ax.set_xlabel('Critical Path Length (causal chain steps)')
    ax.set_ylabel('Number of Engagements')
    ax.set_title('Distribution of Critical Causal Path Lengths')
    ax.axvline(np.mean(lengths), color='red', linestyle='--', label=f'Mean: {np.mean(lengths):.1f}')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'critical_path_distribution.png'))
    plt.close()


def plot_session_vs_causality(data: dict, output_dir: str):
    """How does the number of concurrent sessions affect causal structure?"""
    engagements = data['engagements']

    sessions = [e.get('session_count', max(1, e.get('commands', 1) // 20)) for e in engagements]
    causal = [e.get('causal_edge_count', e.get('causal_edges', 0)) for e in engagements]
    cross_session = [e.get('cross_session_flow_count', e.get('cross_session_flows', 0)) for e in engagements]

    fig, ax = plt.subplots()
    ax.scatter(sessions, causal, s=80, c='#2196F3', alpha=0.6, label='Total Causal Edges', edgecolors='black', linewidths=0.5)
    ax.scatter(sessions, cross_session, s=80, c='#F44336', alpha=0.6, label='Cross-Session Flows', edgecolors='black', linewidths=0.5)

    ax.set_xlabel('Number of Concurrent Sessions')
    ax.set_ylabel('Edge Count')
    ax.set_title('Session Concurrency vs Causal Structure')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'session_vs_causality.png'))
    plt.close()


def plot_single_engagement_graph(kg, output_dir: str, engagement_id: str):
    """
    Visualize a single engagement's knowledge graph.
    Requires a KnowledgeGraph object (not just JSON data).
    """
    import networkx as nx

    G = kg.graph
    if len(G.nodes) == 0:
        return

    # Separate node types for layout
    cmd_nodes = [n for n in G.nodes if G.nodes[n].get('node_type') == 'command']
    ent_nodes = [n for n in G.nodes if G.nodes[n].get('node_type') == 'entity']

    # Use spring layout but with node type influencing position
    pos = nx.spring_layout(G, k=2.0, iterations=50, seed=42)

    fig, ax = plt.subplots(figsize=(16, 12))

    # Draw edges by type
    edge_styles = {
        'discovered_by': ('#4CAF50', 1.0, '-'),
        'consumed_by': ('#2196F3', 1.0, '-'),
        'enables': ('#F44336', 2.0, '-'),
    }

    for u, v, d in G.edges(data=True):
        etype = d.get('edge_type', '')
        color, width, style = edge_styles.get(etype, ('#999', 0.5, ':'))
        if u in pos and v in pos:
            ax.annotate('', xy=pos[v], xytext=pos[u],
                        arrowprops=dict(arrowstyle='->', color=color,
                                        lw=width, alpha=0.5))

    # Draw command nodes
    if cmd_nodes:
        cmd_pos = {n: pos[n] for n in cmd_nodes if n in pos}
        cmd_colors = [PHASE_COLORS.get(G.nodes[n].get('phase', 'other'), '#999')
                      for n in cmd_pos]
        nx.draw_networkx_nodes(G, cmd_pos, nodelist=list(cmd_pos.keys()),
                               node_color=cmd_colors, node_size=100,
                               node_shape='s', alpha=0.8, ax=ax)

    # Draw entity nodes
    if ent_nodes:
        ent_pos = {n: pos[n] for n in ent_nodes if n in pos}
        ent_colors = [ENTITY_COLORS.get(G.nodes[n].get('entity_type', ''), '#999')
                      for n in ent_pos]
        nx.draw_networkx_nodes(G, ent_pos, nodelist=list(ent_pos.keys()),
                               node_color=ent_colors, node_size=60,
                               node_shape='o', alpha=0.7, ax=ax)

    # Legend
    legend_handles = [
        mpatches.Patch(color='#F44336', label='Enables (causal)'),
        mpatches.Patch(color='#4CAF50', label='Discovered by'),
        mpatches.Patch(color='#2196F3', label='Consumed by'),
    ]
    ax.legend(handles=legend_handles, loc='upper left')
    ax.set_title(f'Knowledge Graph: {engagement_id}\n'
                 f'{len(cmd_nodes)} commands, {len(ent_nodes)} entities, '
                 f'{len(kg.causal_edges)} causal edges')
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'graph_{engagement_id[:20]}.png'))
    plt.close()


def generate_all_plots(analysis_path: str, output_dir: str):
    """Generate all visualization plots from saved analysis."""
    os.makedirs(output_dir, exist_ok=True)
    data = load_analysis(analysis_path)

    print("Generating plots...")
    plot_phase_distribution(data, output_dir)
    print("  - Phase distribution")

    plot_entity_type_distribution(data, output_dir)
    print("  - Entity type distribution")

    plot_knowledge_accumulation_curves(data, output_dir)
    print("  - Knowledge accumulation curves")

    plot_knowledge_accumulation_normalized(data, output_dir)
    print("  - Normalized accumulation curves")

    plot_causal_metrics_scatter(data, output_dir)
    print("  - Causal metrics scatter")

    plot_bottleneck_analysis(data, output_dir)
    print("  - Bottleneck analysis")

    plot_engagement_comparison(data, output_dir)
    print("  - Engagement comparison")

    plot_critical_path_distribution(data, output_dir)
    print("  - Critical path distribution")

    plot_session_vs_causality(data, output_dir)
    print("  - Session vs causality")

    print(f"\nAll plots saved to {output_dir}")


if __name__ == '__main__':
    import sys
    analysis_path = sys.argv[1] if len(sys.argv) > 1 else '/Users/bobbykuzma/session-research/analysis_results.json'
    output_dir = sys.argv[2] if len(sys.argv) > 2 else '/Users/bobbykuzma/session-research/plots'

    generate_all_plots(analysis_path, output_dir)
