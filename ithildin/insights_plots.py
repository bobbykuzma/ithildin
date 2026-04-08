"""Generate plots for the novel insights analysis."""

import json
import os
import glob
import numpy as np
from collections import Counter, defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUTPUT = '/Users/bobbykuzma/session-research/claude_plots'
CLAUDE_DIR = '/Users/bobbykuzma/session-research/claude_analysis'

plt.rcParams.update({
    'figure.figsize': (12, 7),
    'font.size': 12,
    'figure.dpi': 150,
    'savefig.dpi': 150,
    'savefig.bbox': 'tight',
})


def load_all_claude():
    results = []
    for f in sorted(glob.glob(os.path.join(CLAUDE_DIR, '*.json'))):
        with open(f) as fh:
            results.append(json.load(fh))
    return results


def plot_success_by_phase():
    """Success/failure rate by operational phase."""
    data = load_all_claude()
    phase_success = defaultdict(lambda: {'s': 0, 'f': 0})

    for d in data:
        for cmd in d.get('commands', []):
            phase = cmd.get('phase', 'other')
            if phase in ('shell_operation', 'file_operation'):
                continue
            if cmd.get('success'):
                phase_success[phase]['s'] += 1
            else:
                phase_success[phase]['f'] += 1

    phases = sorted(phase_success.keys(),
                    key=lambda p: phase_success[p]['s'] / max(1, phase_success[p]['s'] + phase_success[p]['f']))

    success_rates = [phase_success[p]['s'] / max(1, phase_success[p]['s'] + phase_success[p]['f']) * 100
                     for p in phases]
    fail_rates = [100 - r for r in success_rates]
    totals = [phase_success[p]['s'] + phase_success[p]['f'] for p in phases]

    fig, ax = plt.subplots(figsize=(12, 6))
    y = np.arange(len(phases))
    bars_s = ax.barh(y, success_rates, color='#4CAF50', alpha=0.85, label='Success')
    bars_f = ax.barh(y, fail_rates, left=success_rates, color='#F44336', alpha=0.85, label='Failure')

    ax.set_yticks(y)
    ax.set_yticklabels(phases)
    ax.set_xlabel('Percentage')
    ax.set_title('Command Success Rate by Operational Phase')
    ax.legend(loc='lower right')
    ax.set_xlim(0, 100)

    for i, (sr, total) in enumerate(zip(success_rates, totals)):
        ax.text(sr / 2, i, f'{sr:.0f}%', ha='center', va='center', fontsize=10,
                color='white', fontweight='bold')
        ax.text(101, i, f'n={total}', ha='left', va='center', fontsize=9, color='#666')

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT, 'success_by_phase.png'))
    plt.close()
    print("  - Success by phase")


def plot_phase_transitions():
    """Heatmap of phase transitions."""
    data = load_all_claude()
    phases_order = ['reconnaissance', 'discovery', 'credential_access',
                    'collection', 'privilege_escalation', 'lateral_movement',
                    'command_and_control']
    transitions = np.zeros((len(phases_order), len(phases_order)))

    for d in data:
        cmds = d.get('commands', [])
        prev = None
        for cmd in cmds:
            phase = cmd.get('phase')
            if phase in phases_order:
                if prev is not None and prev != phase:
                    i = phases_order.index(prev)
                    j = phases_order.index(phase)
                    transitions[i][j] += 1
                prev = phase

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(transitions, cmap='YlOrRd', aspect='auto')

    ax.set_xticks(range(len(phases_order)))
    ax.set_yticks(range(len(phases_order)))
    short = [p.replace('_', '\n') for p in phases_order]
    ax.set_xticklabels(short, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(short, fontsize=9)
    ax.set_xlabel('To Phase')
    ax.set_ylabel('From Phase')
    ax.set_title('Phase Transition Heatmap')

    for i in range(len(phases_order)):
        for j in range(len(phases_order)):
            val = int(transitions[i][j])
            if val > 0:
                color = 'white' if val > transitions.max() * 0.5 else 'black'
                ax.text(j, i, str(val), ha='center', va='center',
                        fontsize=9, color=color)

    plt.colorbar(im, label='Transition Count')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT, 'phase_transitions.png'))
    plt.close()
    print("  - Phase transitions")


def plot_engagement_depth():
    """Compare deep vs shallow engagements."""
    with open('/Users/bobbykuzma/session-research/claude_kg_results.json') as f:
        kg_data = json.load(f)

    engs = kg_data['engagements']
    deep = []
    shallow = []

    for eng in engs:
        pd = eng.get('phase_distribution', {})
        has_advanced = pd.get('lateral_movement', 0) > 0 or pd.get('privilege_escalation', 0) > 0
        if has_advanced:
            deep.append(eng)
        else:
            shallow.append(eng)

    metrics = ['commands', 'entities', 'causal_edges', 'critical_path_length']
    labels = ['Commands', 'Entities', 'Causal\nEdges', 'Critical\nPath']

    deep_vals = [np.mean([e.get(m, 0) for e in deep]) for m in metrics]
    shallow_vals = [np.mean([e.get(m, 0) for e in shallow]) for m in metrics]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width / 2, deep_vals, width, label=f'Deep ({len(deep)} eng.)',
                    color='#F44336', alpha=0.85)
    bars2 = ax.bar(x + width / 2, shallow_vals, width, label=f'Shallow ({len(shallow)} eng.)',
                    color='#9E9E9E', alpha=0.85)

    ax.set_ylabel('Average Value')
    ax.set_title('Deep vs Shallow Engagements\n(Deep = reached lateral movement or privilege escalation)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    for bar, val in zip(bars1, deep_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{val:.0f}', ha='center', va='bottom', fontsize=10)
    for bar, val in zip(bars2, shallow_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f'{val:.0f}', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT, 'deep_vs_shallow.png'))
    plt.close()
    print("  - Deep vs shallow")


def plot_oscillation():
    """Credential-Discovery oscillation histogram."""
    data = load_all_claude()
    oscillation_depths = []

    for d in data:
        cmds = d.get('commands', [])
        phases = [c.get('phase') for c in cmds
                  if c.get('phase') in ('credential_access', 'discovery')]
        if len(phases) < 4:
            continue
        switches = sum(1 for i in range(len(phases) - 1) if phases[i] != phases[i + 1])
        oscillation_depths.append(switches)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(oscillation_depths, bins=range(0, max(oscillation_depths) + 3, 2),
            color='#FF9800', alpha=0.8, edgecolor='black', linewidth=0.5)
    ax.axvline(np.mean(oscillation_depths), color='red', linestyle='--',
               label=f'Mean: {np.mean(oscillation_depths):.1f}')
    ax.set_xlabel('Number of Credential↔Discovery Oscillations')
    ax.set_ylabel('Number of Engagements')
    ax.set_title('Credential-Discovery Oscillation Depth\n(How many times operators alternate between these phases)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT, 'oscillation_depth.png'))
    plt.close()
    print("  - Oscillation depth")


def plot_lateral_prerequisites():
    """What entity types enable lateral movement?"""
    data = load_all_claude()
    lateral_consumed = Counter()
    privesc_consumed = Counter()

    for d in data:
        for cmd in d.get('commands', []):
            phase = cmd.get('phase')
            for ent in cmd.get('entities_consumed', []):
                etype = ent.get('type', '')
                if not etype:
                    continue
                if phase == 'lateral_movement':
                    lateral_consumed[etype] += 1
                elif phase == 'privilege_escalation':
                    privesc_consumed[etype] += 1

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Lateral movement
    types = sorted(lateral_consumed.keys(), key=lambda x: -lateral_consumed[x])
    vals = [lateral_consumed[t] for t in types]
    colors = ['#2196F3' if t in ('username', 'hash') else '#4CAF50' if t in ('ip_address', 'hostname')
              else '#FF9800' for t in types]
    axes[0].barh(types, vals, color=colors, alpha=0.85)
    axes[0].set_xlabel('Times Consumed')
    axes[0].set_title('Entity Types Consumed by\nLateral Movement Commands')
    axes[0].invert_yaxis()

    # Privilege escalation
    types2 = sorted(privesc_consumed.keys(), key=lambda x: -privesc_consumed[x])
    vals2 = [privesc_consumed[t] for t in types2]
    colors2 = ['#2196F3' if t in ('username', 'hash') else '#4CAF50' if t in ('ip_address', 'hostname')
               else '#FF9800' for t in types2]
    axes[1].barh(types2, vals2, color=colors2, alpha=0.85)
    axes[1].set_xlabel('Times Consumed')
    axes[1].set_title('Entity Types Consumed by\nPrivilege Escalation Commands')
    axes[1].invert_yaxis()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT, 'lateral_prerequisites.png'))
    plt.close()
    print("  - Lateral prerequisites")


def plot_tool_cooccurrence():
    """Tool co-occurrence network as a matrix."""
    data = load_all_claude()

    tool_freq = Counter()
    eng_tools_list = []

    for d in data:
        tools = set()
        for cmd in d.get('commands', []):
            tool = cmd.get('tool')
            if tool and tool.lower() not in ('fish', 'clear', 'ls', 'cd', 'cat', 'echo',
                                              'mkdir', 'rm', 'cp', 'mv', 'head', 'tail',
                                              'grep', 'vi', 'vim', 'nano', 'history', 'pwd'):
                tools.add(tool.lower())
        eng_tools_list.append(tools)
        for t in tools:
            tool_freq[t] += 1

    # Top 12 tools
    top_tools = [t for t, _ in tool_freq.most_common(12)]
    n = len(top_tools)
    matrix = np.zeros((n, n))

    for tools in eng_tools_list:
        for i, t1 in enumerate(top_tools):
            for j, t2 in enumerate(top_tools):
                if t1 in tools and t2 in tools and i != j:
                    matrix[i][j] += 1

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap='Blues', aspect='auto')

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(top_tools, rotation=45, ha='right', fontsize=9)
    ax.set_yticklabels(top_tools, fontsize=9)
    ax.set_title('Tool Co-occurrence Matrix (Top 12 Tools)')

    for i in range(n):
        for j in range(n):
            val = int(matrix[i][j])
            if val > 0:
                color = 'white' if val > matrix.max() * 0.6 else 'black'
                ax.text(j, i, str(val), ha='center', va='center',
                        fontsize=8, color=color)

    plt.colorbar(im, label='Co-occurrence Count')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT, 'tool_cooccurrence.png'))
    plt.close()
    print("  - Tool co-occurrence")


if __name__ == '__main__':
    os.makedirs(OUTPUT, exist_ok=True)
    print("Generating insight plots...")
    plot_success_by_phase()
    plot_phase_transitions()
    plot_engagement_depth()
    plot_oscillation()
    plot_lateral_prerequisites()
    plot_tool_cooccurrence()
    print(f"\nAll plots saved to {OUTPUT}")
