"""
Engagement Report Generator

Processes knowledge graph output and Claude analysis to produce:
1. JSON timeline of commands with execution/completion times
2. Graphic visualization of each successful attack path
3. Technical markdown with attack path analysis, detection guidance, compensating controls
4. Vulnerability list in markdown
5. Executive summary for non-technical audience

Usage:
    python -m ithildin.report <engagement_dir> [--output-dir <dir>]
    python -m ithildin.report --all <base_dir> [--output-dir <dir>]
"""

import json
import os
import sys
import glob
import shutil
import subprocess
import tempfile
import argparse
from datetime import datetime, timezone
from typing import Optional

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx


# Phase colors for visualization
PHASE_COLORS = {
    'reconnaissance': '#2196F3',
    'discovery': '#4CAF50',
    'credential_access': '#F44336',
    'lateral_movement': '#FF9800',
    'privilege_escalation': '#9C27B0',
    'collection': '#00BCD4',
    'command_and_control': '#795548',
    'shell_operation': '#9E9E9E',
    'file_operation': '#607D8B',
}

PHASE_LABELS = {
    'reconnaissance': 'Recon',
    'discovery': 'Discovery',
    'credential_access': 'Cred Access',
    'lateral_movement': 'Lateral Mvmt',
    'privilege_escalation': 'Priv Esc',
    'collection': 'Collection',
    'command_and_control': 'C2',
    'shell_operation': 'Shell',
    'file_operation': 'File Op',
}


def load_engagement_data(engagement_dir: str, claude_dir: str = None):
    """Load all data for an engagement."""
    from ithildin.parser import Engagement

    eng = Engagement(engagement_dir)
    eng.parse()
    eid = eng.engagement_id

    if claude_dir is None:
        base = os.path.dirname(engagement_dir)
        claude_dir = os.path.join(base, 'claude_analysis')

    cfile = os.path.join(claude_dir, f'{eid}.json')
    claude_data = None
    if os.path.exists(cfile):
        with open(cfile) as f:
            claude_data = json.load(f)

    return eng, claude_data


# ============================================================
# 1. JSON Timeline
# ============================================================

def generate_timeline_json(eng, claude_data: dict) -> dict:
    """Generate JSON with commands, execution times, and completion times."""
    timeline = eng.timeline
    commands = claude_data.get('commands', []) if claude_data else []

    cmd_map = {}
    for cmd in commands:
        cmd_map[cmd.get('id', 0)] = cmd

    entries = []
    for i, block in enumerate(timeline, 1):
        claude_cmd = cmd_map.get(i, {})

        entry = {
            'id': i,
            'command': block.command[:200],
            'session_id': block.session_id[:12],
            'hostname': block.hostname or 'unknown',
            'working_dir': block.working_dir or '',
            'start_time_unix': block.wall_start,
            'end_time_unix': block.wall_end,
            'start_time': datetime.fromtimestamp(block.wall_start, tz=timezone.utc).isoformat() if block.wall_start else None,
            'end_time': datetime.fromtimestamp(block.wall_end, tz=timezone.utc).isoformat() if block.wall_end else None,
            'duration_seconds': block.duration,
            'phase': claude_cmd.get('phase', 'unknown'),
            'tool': claude_cmd.get('tool'),
            'success': claude_cmd.get('success', None),
            'entities_consumed': claude_cmd.get('entities_consumed', []),
            'entities_produced': claude_cmd.get('entities_produced', []),
        }
        entries.append(entry)

    return {
        'engagement_id': eng.engagement_id,
        'total_commands': len(entries),
        'start_time': entries[0]['start_time'] if entries else None,
        'end_time': entries[-1]['end_time'] if entries else None,
        'commands': entries,
    }


# ============================================================
# 2. Attack Path Visualization
# ============================================================

def extract_attack_paths(claude_data: dict) -> list[list[dict]]:
    """
    Extract distinct successful attack paths from Claude analysis.
    A path is a chain of successful commands connected by entity flow.
    """
    commands = claude_data.get('commands', [])
    resolution = claude_data.get('entity_resolution', [])

    # Build entity alias map
    aliases = {}
    for group in resolution:
        canonical = group.get('canonical', '').lower()
        for alias in group.get('aliases', []):
            aliases[alias.lower()] = canonical

    def resolve(val):
        return aliases.get(val.lower(), val.lower())

    # Build a directed graph of command dependencies
    # Command A enables Command B if B consumes an entity A produced
    produced_by = {}  # entity_value -> cmd_id
    graph = nx.DiGraph()

    successful = [c for c in commands if c.get('success')]

    for cmd in successful:
        cid = cmd['id']
        graph.add_node(cid, **cmd)

        for ent in cmd.get('entities_produced', []):
            val = resolve(ent.get('value', ''))
            if val:
                produced_by[val] = cid

    for cmd in successful:
        cid = cmd['id']
        for ent in cmd.get('entities_consumed', []):
            val = resolve(ent.get('value', ''))
            if val in produced_by and produced_by[val] != cid:
                graph.add_edge(produced_by[val], cid, entity=ent.get('value', ''))

    # Find all paths from source nodes (no predecessors) to sink nodes (no successors)
    sources = [n for n in graph.nodes if graph.in_degree(n) == 0]
    sinks = [n for n in graph.nodes if graph.out_degree(n) == 0]

    # Get the longest paths (most interesting attack chains)
    paths = []
    for source in sources:
        for sink in sinks:
            try:
                for path in nx.all_simple_paths(graph, source, sink, cutoff=15):
                    if len(path) >= 3:  # at least 3 steps to be interesting
                        path_cmds = [graph.nodes[n] for n in path]
                        paths.append(path_cmds)
            except nx.NetworkXError:
                continue

    # Deduplicate and sort by length (longest first)
    paths.sort(key=len, reverse=True)

    # Remove paths that are strict subsets of longer paths
    filtered = []
    for path in paths:
        path_ids = set(c['id'] for c in path)
        is_subset = any(path_ids < set(c['id'] for c in existing) for existing in filtered)
        if not is_subset:
            filtered.append(path)

    return filtered[:10]  # top 10 paths


def _extract_hostname(cmd: dict) -> str:
    """Try to extract a target hostname or IP from a command's entities."""
    for ent in cmd.get('entities_consumed', []) + cmd.get('entities_produced', []):
        etype = ent.get('type', '')
        val = ent.get('value', '')
        if etype in ('hostname', 'ip') and val:
            if len(val) > 22:
                return val[:20] + '..'
            return val
    return ''


def _get_entity_label(cmd: dict, next_cmd: dict) -> str:
    """Get the connecting entity label between two commands."""
    produced = set(e.get('value', '') for e in cmd.get('entities_produced', []))
    consumed = set(e.get('value', '') for e in next_cmd.get('entities_consumed', []))
    shared = produced & consumed
    if shared:
        entity = list(shared)[0]
        if len(entity) > 28:
            return entity[:26] + '..'
        return entity
    return ''


# ---- Mandiant-style infographic renderer (matplotlib) ----

# Node colors: red for offensive tools, blue-gray for target systems
NODE_COLORS = {
    'reconnaissance':       {'fill': '#C62828', 'ring': '#E53935'},  # red
    'discovery':            {'fill': '#C62828', 'ring': '#E53935'},
    'credential_access':    {'fill': '#B71C1C', 'ring': '#D32F2F'},  # dark red
    'lateral_movement':     {'fill': '#E65100', 'ring': '#F57C00'},  # orange
    'privilege_escalation': {'fill': '#6A1B9A', 'ring': '#8E24AA'},  # purple
    'collection':           {'fill': '#1565C0', 'ring': '#1E88E5'},  # blue
    'command_and_control':  {'fill': '#4E342E', 'ring': '#6D4C41'},  # brown
    'shell_operation':      {'fill': '#546E7A', 'ring': '#78909C'},  # gray
    'file_operation':       {'fill': '#546E7A', 'ring': '#78909C'},
}


def _draw_icon(ax, cx, cy, phase, tool, radius):
    """Draw a phase-appropriate icon inside a node circle using matplotlib primitives."""
    r = radius * 0.4
    color = 'white'
    lw = 1.8

    tool_lower = (tool or '').lower()

    # Pick icon based on tool name first, then fall back to phase
    if any(t in tool_lower for t in ('nmap', 'masscan', 'netexec', 'crackmapexec')):
        # Network scan: three horizontal lines (list/scan)
        for dy in [-r * 0.5, 0, r * 0.5]:
            ax.plot([cx - r * 0.6, cx + r * 0.6], [cy + dy, cy + dy],
                    color=color, lw=lw, solid_capstyle='round', zorder=8)
        ax.plot([cx - r * 0.8, cx - r * 0.8], [cy - r * 0.5, cy + r * 0.5],
                color=color, lw=lw, solid_capstyle='round', zorder=8)

    elif any(t in tool_lower for t in ('certipy', 'rubeus', 'mimikatz', 'secretsdump')):
        # Credential/cert: key shape
        kr = r * 0.35
        ax.add_patch(plt.Circle((cx - r * 0.2, cy), kr, fill=False,
                     edgecolor=color, lw=lw, zorder=8))
        ax.plot([cx + kr * 0.3, cx + r * 0.7], [cy, cy],
                color=color, lw=lw, solid_capstyle='round', zorder=8)
        ax.plot([cx + r * 0.5, cx + r * 0.5], [cy, cy - r * 0.3],
                color=color, lw=lw, solid_capstyle='round', zorder=8)
        ax.plot([cx + r * 0.7, cx + r * 0.7], [cy, cy - r * 0.25],
                color=color, lw=lw, solid_capstyle='round', zorder=8)

    elif any(t in tool_lower for t in ('psexec', 'wmiexec', 'smbexec', 'evil-winrm',
                                        'impacket', 'smbclient', 'atexec')):
        # Lateral movement: arrow hopping right
        ax.annotate('', xy=(cx + r * 0.7, cy + r * 0.2),
                    xytext=(cx - r * 0.7, cy + r * 0.2),
                    arrowprops=dict(arrowstyle='->', color=color, lw=lw), zorder=8)
        ax.annotate('', xy=(cx + r * 0.7, cy - r * 0.2),
                    xytext=(cx - r * 0.3, cy - r * 0.2),
                    arrowprops=dict(arrowstyle='->', color=color, lw=lw), zorder=8)

    elif any(t in tool_lower for t in ('manspider', 'scp', 'download', 'exfil')):
        # Collection: open box / container
        bw, bh = r * 0.7, r * 0.5
        ax.plot([cx - bw, cx + bw, cx + bw, cx - bw, cx - bw],
                [cy + bh * 0.3, cy + bh * 0.3, cy - bh, cy - bh, cy + bh * 0.3],
                color=color, lw=lw, solid_capstyle='round', zorder=8)
        # Flaps
        ax.plot([cx - bw, cx - bw * 0.3, cx, cx + bw * 0.3, cx + bw],
                [cy + bh * 0.3, cy + bh, cy + bh * 0.5, cy + bh, cy + bh * 0.3],
                color=color, lw=lw, solid_capstyle='round', zorder=8)

    elif any(t in tool_lower for t in ('bloodhound', 'sharphound', 'ldapsearch', 'enum4linux')):
        # Discovery/enumeration: magnifying glass
        gr = r * 0.4
        ax.add_patch(plt.Circle((cx - r * 0.1, cy + r * 0.1), gr, fill=False,
                     edgecolor=color, lw=lw, zorder=8))
        ax.plot([cx + r * 0.15, cx + r * 0.55], [cy - r * 0.15, cy - r * 0.55],
                color=color, lw=lw + 0.5, solid_capstyle='round', zorder=8)

    elif phase == 'privilege_escalation':
        # Shield with up arrow
        ax.plot([cx, cx], [cy - r * 0.6, cy + r * 0.4],
                color=color, lw=lw, solid_capstyle='round', zorder=8)
        ax.plot([cx - r * 0.3, cx, cx + r * 0.3], [cy + r * 0.1, cy + r * 0.5, cy + r * 0.1],
                color=color, lw=lw, solid_capstyle='round', solid_joinstyle='round', zorder=8)
        ax.plot([cx - r * 0.3, cx + r * 0.3], [cy - r * 0.6, cy - r * 0.6],
                color=color, lw=lw, solid_capstyle='round', zorder=8)

    elif phase == 'command_and_control':
        # Antenna
        ax.plot([cx, cx], [cy - r * 0.6, cy + r * 0.2],
                color=color, lw=lw, solid_capstyle='round', zorder=8)
        for theta, span in [(30, 150), (50, 130)]:
            arc = mpatches.Arc((cx, cy + r * 0.2), r * 1.0, r * 0.7,
                               angle=0, theta1=theta, theta2=span,
                               color=color, lw=lw, zorder=8)
            ax.add_patch(arc)

    else:
        # Default: terminal prompt >_
        ax.text(cx, cy, '>_', ha='center', va='center', fontsize=radius * 18,
                color=color, fontfamily='monospace', fontweight='bold', zorder=8)


def _layout_path(path: list[dict]):
    """Compute (x, y) positions for nodes in a top-down zigzag layout.
    Returns list of (x, y) tuples in data coordinates."""
    n = len(path)
    positions = []
    y_step = 0.80 / max(1, n - 1)
    for i in range(n):
        x = 0.5 + (0.18 if i % 2 == 0 else -0.18)
        y = 0.93 - i * y_step
        positions.append((x, y))
    return positions


def render_attack_path(path: list[dict], path_index: int, output_dir: str,
                        engagement_id: str):
    """Render an attack path as a Mandiant-style infographic diagram."""
    n = len(path)
    positions = _layout_path(path)

    # Figure sizing: taller for more nodes
    fig_w = 9
    fig_h = max(7, n * 1.6 + 1.5)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    radius = 0.06  # node circle radius in axes coordinates

    # Draw edges first (behind nodes)
    import math
    for i in range(n - 1):
        x0, y0 = positions[i]
        x1, y1 = positions[i + 1]

        # Compute direction vector and offset start/end to circle edges
        dx = x1 - x0
        dy = y1 - y0
        dist = math.sqrt(dx * dx + dy * dy)
        if dist < 0.001:
            continue
        ux, uy = dx / dist, dy / dist
        gap = radius * 1.3
        sx, sy = x0 + ux * gap, y0 + uy * gap
        ex, ey = x1 - ux * gap, y1 - uy * gap

        ax.annotate('',
                    xy=(ex, ey),
                    xytext=(sx, sy),
                    arrowprops=dict(
                        arrowstyle='-|>',
                        color='#9E9E9E',
                        lw=1.5,
                        connectionstyle='arc3,rad=0',
                        mutation_scale=14,
                    ),
                    zorder=2)

        # Entity label on the arrow line
        entity_label = _get_entity_label(path[i], path[i + 1])
        if entity_label:
            mx = (sx + ex) / 2
            my = (sy + ey) / 2
            # Place label centered on the arrow with a white background pill
            ax.text(mx, my, entity_label,
                    ha='center', va='center', fontsize=6, color='#757575',
                    fontstyle='italic', zorder=5,
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                              edgecolor='#E0E0E0', linewidth=0.5))

    # Draw nodes
    for i, cmd in enumerate(path):
        cx, cy = positions[i]
        phase = cmd.get('phase', 'unknown')
        tool = cmd.get('tool', '?') or '?'
        hostname = _extract_hostname(cmd)
        phase_label = PHASE_LABELS.get(phase, phase)
        colors = NODE_COLORS.get(phase, {'fill': '#C62828', 'ring': '#E53935'})

        # Outer ring (subtle glow)
        ring = plt.Circle((cx, cy), radius * 1.25, facecolor=colors['ring'],
                          alpha=0.12, edgecolor='none', zorder=3)
        ax.add_patch(ring)

        # Main circle
        circle = plt.Circle((cx, cy), radius, facecolor=colors['fill'],
                            edgecolor=colors['ring'], linewidth=2.5, zorder=4)
        ax.add_patch(circle)

        # Icon inside circle
        _draw_icon(ax, cx, cy, phase, tool, radius)

        # Labels below circle: tool, phase, hostname
        label_y = cy - radius - 0.02
        ax.text(cx, label_y, tool,
                ha='center', va='top', fontsize=9.5, fontweight='bold',
                color='#212121', zorder=5)
        ax.text(cx, label_y - 0.03, phase_label,
                ha='center', va='top', fontsize=7.5,
                color='#757575', fontstyle='italic', zorder=5)
        if hostname:
            ax.text(cx, label_y - 0.055, hostname,
                    ha='center', va='top', fontsize=6.5,
                    color='#9E9E9E', fontfamily='monospace', zorder=5)

    # Title
    phases_in_path = list(dict.fromkeys(
        PHASE_LABELS.get(c.get('phase', ''), '') for c in path))
    ax.text(0.5, 1.02, f'Attack Path {path_index + 1}',
            ha='center', va='bottom', fontsize=16, fontweight='bold',
            color='#212121', transform=ax.transAxes, zorder=5)
    ax.text(0.5, 0.99, ' \u2192 '.join(phases_in_path),
            ha='center', va='bottom', fontsize=9, color='#9E9E9E',
            transform=ax.transAxes, zorder=5)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.axis('off')
    plt.tight_layout(pad=1.5)

    outpath = os.path.join(output_dir, f'attack_path_{path_index + 1}.png')
    plt.savefig(outpath, dpi=200, facecolor='white', bbox_inches='tight')
    plt.close()
    return outpath


# ============================================================
# 3. Technical Narrative (LLM-generated)
# ============================================================

TECHNICAL_PROMPT = """You are a senior penetration testing consultant writing a technical report section about a specific attack path observed during an engagement.

For the attack path below, write a detailed technical analysis in markdown format with these sections:

## Attack Path: [give it a descriptive name]

### Execution Narrative
Walk through each step of the attack path chronologically. For each step, explain:
- What the operator did and why (the tactical decision)
- What information was gained or what access was achieved
- How this step enabled the next step in the chain

Write this as a narrative, not a bullet list. The reader should understand the attacker's reasoning.

### Detection Opportunities
For each step in the path, identify specific detection opportunities:
- What logs or telemetry would capture this activity?
- What alert rules or signatures would detect it?
- What behavioral indicators distinguish this from normal activity?
Be specific: name the log source, the event ID, the field to match on.

### Compensating Controls
For each causal link in the chain (where one step enabled the next), identify:
- What control would have broken this specific link?
- How would it have stopped or slowed the attacker?
- What is the implementation complexity (low/medium/high)?

Format as a table: | Link | Control | Effect | Complexity |

### Impact Assessment
What was the ultimate impact of this attack path? What data, systems, or access was compromised?
"""

VULN_PROMPT = """You are a penetration testing consultant. Given the engagement data below, produce a vulnerability report in markdown format.

For each vulnerability discovered, include:

## Vulnerability List

For each vulnerability, use this format:

### V-[number]: [Vulnerability Title]
- **Severity**: Critical / High / Medium / Low
- **CVSS Estimate**: [score]
- **Affected System(s)**: [hostname(s) or IP(s)]
- **Description**: What the vulnerability is
- **Evidence**: How it was discovered/exploited during the engagement
- **Recommendation**: Specific remediation steps
- **Reference**: CWE or CVE if applicable

Order by severity (Critical first). Only include vulnerabilities that were actually observed or exploited, not theoretical ones.
"""

EXEC_PROMPT = """You are a cybersecurity consultant writing for a non-technical executive audience (CFO, Board of Directors, CEO).

Given the engagement data below, write an executive summary in markdown that:

1. Opens with 2-3 sentences explaining what was tested and the bottom-line result
2. Uses a risk rating: Critical / High / Moderate / Low
3. Explains the key findings in business terms (avoid jargon; when you must use a technical term, define it in parentheses)
4. Quantifies the risk: what could an attacker access? What's the business impact?
5. Provides 3-5 prioritized recommendations, each with estimated effort (Quick Win / Medium / Strategic)
6. Closes with a timeline recommendation for remediation

Keep it under 2 pages. No technical commands, IP addresses, or tool names. Focus on business risk and what to do about it.

Format as markdown with clear headers.
"""


def generate_reports_with_llm(claude_data: dict, paths: list[list[dict]],
                                output_dir: str, engagement_id: str) -> dict:
    """Use Claude to generate technical narrative, vuln list, and exec summary."""
    try:
        from ithildin.claude_client import ClaudeClient
        client = ClaudeClient()
        if not client.is_available():
            print("  Claude not available, generating template reports")
            return generate_template_reports(claude_data, paths, output_dir, engagement_id)
    except Exception:
        print("  Claude client not configured, generating template reports")
        return generate_template_reports(claude_data, paths, output_dir, engagement_id)

    summary = claude_data.get('engagement_summary', '')
    narrative = claude_data.get('critical_path_narrative', '')
    commands = claude_data.get('commands', [])
    resolution = claude_data.get('entity_resolution', [])

    # Build engagement context for LLM
    engagement_context = f"""Engagement Summary: {summary}

Critical Path Narrative: {narrative}

Entity Resolution Groups:
"""
    for g in resolution:
        engagement_context += f"  {g.get('canonical','')} = {g.get('aliases',[])} ({g.get('evidence','')})\n"

    engagement_context += f"\nTotal commands: {len(commands)}\n"

    phase_counts = {}
    for cmd in commands:
        p = cmd.get('phase', 'unknown')
        phase_counts[p] = phase_counts.get(p, 0) + 1
    engagement_context += f"Phase distribution: {phase_counts}\n"

    success_count = sum(1 for c in commands if c.get('success'))
    engagement_context += f"Success rate: {success_count}/{len(commands)}\n"

    reports = {}

    # 3a. Technical narrative for each attack path
    print("  Generating technical narratives...")
    tech_sections = []
    for i, path in enumerate(paths):
        path_desc = "\n".join(
            f"  Step {j+1} (#{c['id']}): [{c.get('phase','')}] {c.get('tool','')} - "
            f"{c.get('command_clean','')[:100]} "
            f"(success={c.get('success')}) "
            f"consumed=[{', '.join(e['value'] for e in c.get('entities_consumed',[]))}] "
            f"produced=[{', '.join(e['value'] for e in c.get('entities_produced',[]))}]"
            for j, c in enumerate(path)
        )

        messages = [{"role": "user", "content":
            f"{engagement_context}\n\nAttack Path {i+1} ({len(path)} steps):\n{path_desc}"}]

        response = client.message(TECHNICAL_PROMPT, messages, max_tokens=4096)
        if response:
            tech_sections.append(response)
        else:
            tech_sections.append(f"## Attack Path {i+1}\n\n*Analysis generation failed.*\n")

    tech_md = f"# Technical Attack Path Analysis\n\n**Engagement:** {engagement_id[:16]}\n\n"
    tech_md += f"**Summary:** {summary}\n\n"
    tech_md += f"**Attack Paths Identified:** {len(paths)}\n\n---\n\n"
    tech_md += "\n\n---\n\n".join(tech_sections)

    with open(os.path.join(output_dir, 'technical_analysis.md'), 'w') as f:
        f.write(tech_md)
    reports['technical'] = 'technical_analysis.md'

    # 3b. Vulnerability list
    print("  Generating vulnerability list...")
    cmd_summary = "\n".join(
        f"#{c['id']} [{c.get('phase','')}] {c.get('tool','')}: {c.get('command_clean','')[:80]} "
        f"(success={c.get('success')})"
        for c in commands
    )

    messages = [{"role": "user", "content":
        f"{engagement_context}\n\nAll commands:\n{cmd_summary}"}]

    vuln_response = client.message(VULN_PROMPT, messages, max_tokens=4096)
    if vuln_response:
        vuln_md = vuln_response
    else:
        vuln_md = "# Vulnerability List\n\n*Generation failed.*\n"

    with open(os.path.join(output_dir, 'vulnerabilities.md'), 'w') as f:
        f.write(vuln_md)
    reports['vulnerabilities'] = 'vulnerabilities.md'

    # 3c. Executive summary
    print("  Generating executive summary...")
    messages = [{"role": "user", "content": engagement_context}]

    exec_response = client.message(EXEC_PROMPT, messages, max_tokens=2048)
    if exec_response:
        exec_md = exec_response
    else:
        exec_md = "# Executive Summary\n\n*Generation failed.*\n"

    with open(os.path.join(output_dir, 'executive_summary.md'), 'w') as f:
        f.write(exec_md)
    reports['executive_summary'] = 'executive_summary.md'

    return reports


def generate_template_reports(claude_data: dict, paths: list[list[dict]],
                               output_dir: str, engagement_id: str) -> dict:
    """Generate template reports without LLM (fallback)."""
    summary = claude_data.get('engagement_summary', 'No summary available.')
    narrative = claude_data.get('critical_path_narrative', '')
    commands = claude_data.get('commands', [])
    resolution = claude_data.get('entity_resolution', [])

    reports = {}

    # Technical analysis (template)
    tech_md = f"# Technical Attack Path Analysis\n\n"
    tech_md += f"**Engagement:** {engagement_id[:16]}\n\n"
    tech_md += f"**Summary:** {summary}\n\n"
    tech_md += f"**Critical Path Narrative:** {narrative}\n\n"

    for i, path in enumerate(paths):
        tech_md += f"---\n\n## Attack Path {i+1} ({len(path)} steps)\n\n"
        for j, cmd in enumerate(path):
            phase = cmd.get('phase', 'unknown')
            tool = cmd.get('tool', 'unknown')
            command = cmd.get('command_clean', '')[:100]
            consumed = ', '.join(e.get('value', '') for e in cmd.get('entities_consumed', []))
            produced = ', '.join(e.get('value', '') for e in cmd.get('entities_produced', []))

            tech_md += f"### Step {j+1}: {tool} ({phase})\n\n"
            tech_md += f"- **Command:** `{command}`\n"
            tech_md += f"- **Success:** {cmd.get('success', 'unknown')}\n"
            if consumed:
                tech_md += f"- **Used:** {consumed}\n"
            if produced:
                tech_md += f"- **Discovered:** {produced}\n"
            tech_md += "\n"

        tech_md += "### Detection Opportunities\n\n*[Requires LLM analysis. Set ITHILDIN_AZURE_ENDPOINT and ITHILDIN_AZURE_API_KEY environment variables.]*\n\n"
        tech_md += "### Compensating Controls\n\n*[Requires LLM analysis.]*\n\n"

    with open(os.path.join(output_dir, 'technical_analysis.md'), 'w') as f:
        f.write(tech_md)
    reports['technical'] = 'technical_analysis.md'

    # Vulnerability list (template from entity resolution + successful exploits)
    vuln_md = "# Vulnerability List\n\n"
    vuln_md += f"*Engagement: {engagement_id[:16]}*\n\n"

    vuln_num = 0
    for cmd in commands:
        if cmd.get('success') and cmd.get('phase') in ('privilege_escalation', 'lateral_movement', 'credential_access'):
            vuln_num += 1
            tool = cmd.get('tool', 'unknown')
            phase = cmd.get('phase', '')
            command = cmd.get('command_clean', '')[:80]
            produced = ', '.join(e.get('value', '') for e in cmd.get('entities_produced', []))

            vuln_md += f"### V-{vuln_num}: Successful {phase.replace('_', ' ').title()} via {tool}\n\n"
            vuln_md += f"- **Severity:** *[Requires manual assessment]*\n"
            vuln_md += f"- **Evidence:** `{command}`\n"
            if produced:
                vuln_md += f"- **Result:** {produced}\n"
            vuln_md += f"- **Recommendation:** *[Requires LLM analysis]*\n\n"

    with open(os.path.join(output_dir, 'vulnerabilities.md'), 'w') as f:
        f.write(vuln_md)
    reports['vulnerabilities'] = 'vulnerabilities.md'

    # Executive summary (template)
    exec_md = f"# Executive Summary\n\n"
    exec_md += f"## Overview\n\n{summary}\n\n"

    success_count = sum(1 for c in commands if c.get('success'))
    total = len(commands)
    has_lateral = any(c.get('phase') == 'lateral_movement' and c.get('success') for c in commands)
    has_privesc = any(c.get('phase') == 'privilege_escalation' and c.get('success') for c in commands)

    exec_md += "## Key Findings\n\n"
    exec_md += f"- {total} actions were performed during the assessment\n"
    exec_md += f"- {success_count} actions succeeded ({success_count/max(1,total)*100:.0f}% success rate)\n"
    if has_privesc:
        exec_md += "- The team achieved elevated privileges within the network\n"
    if has_lateral:
        exec_md += "- The team was able to move between systems in the network\n"
    exec_md += f"\n## Recommendations\n\n*[Requires LLM analysis for detailed recommendations. Set ITHILDIN_AZURE_ENDPOINT and ITHILDIN_AZURE_API_KEY.]*\n"

    with open(os.path.join(output_dir, 'executive_summary.md'), 'w') as f:
        f.write(exec_md)
    reports['executive_summary'] = 'executive_summary.md'

    return reports


# ============================================================
# Main orchestrator
# ============================================================

def generate_engagement_report(engagement_dir: str, output_dir: str = None,
                                 claude_dir: str = None):
    """Generate all reports for a single engagement."""
    eng, claude_data = load_engagement_data(engagement_dir, claude_dir)

    if not claude_data:
        print(f"No Claude analysis found for {eng.engagement_id}. Run claude analysis first.")
        return

    if output_dir is None:
        output_dir = os.path.join(engagement_dir, 'reports')
    os.makedirs(output_dir, exist_ok=True)

    eid = eng.engagement_id
    print(f"Generating reports for {eid[:16]}...")

    # 1. Timeline JSON
    print("  Generating timeline JSON...")
    timeline = generate_timeline_json(eng, claude_data)
    with open(os.path.join(output_dir, 'timeline.json'), 'w') as f:
        json.dump(timeline, f, indent=2)
    print(f"    {timeline['total_commands']} commands")

    # 2. Extract attack paths and render graphics
    print("  Extracting attack paths...")
    paths = extract_attack_paths(claude_data)
    print(f"    {len(paths)} distinct attack paths found")

    for i, path in enumerate(paths):
        render_attack_path(path, i, output_dir, eid)
        phases = ' -> '.join(dict.fromkeys(c.get('phase', '?') for c in path))
        print(f"    Path {i+1}: {len(path)} steps ({phases})")

    # 3-5. LLM-generated reports
    reports = generate_reports_with_llm(claude_data, paths, output_dir, eid)

    # Write manifest
    manifest = {
        'engagement_id': eid,
        'generated': datetime.now(timezone.utc).isoformat(),
        'files': {
            'timeline': 'timeline.json',
            'attack_paths': [f'attack_path_{i+1}.png' for i in range(len(paths))],
            **reports,
        },
        'statistics': {
            'total_commands': timeline['total_commands'],
            'attack_paths_found': len(paths),
            'engagement_summary': claude_data.get('engagement_summary', ''),
        },
    }
    with open(os.path.join(output_dir, 'manifest.json'), 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"\n  Reports saved to {output_dir}/")
    print(f"  Files: timeline.json, {len(paths)} attack path graphics,")
    print(f"         technical_analysis.md, vulnerabilities.md, executive_summary.md")


def main():
    parser = argparse.ArgumentParser(
        description='Ithildin Report Generator')
    parser.add_argument('engagement_dir', help='Path to engagement folder')
    parser.add_argument('--output-dir', '-o', default=None,
                        help='Output directory (default: <engagement>/reports)')
    parser.add_argument('--claude-dir', '-c', default=None,
                        help='Claude analysis directory')
    args = parser.parse_args()

    generate_engagement_report(args.engagement_dir, args.output_dir, args.claude_dir)


if __name__ == '__main__':
    main()
