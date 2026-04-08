"""
Knowledge graph construction from Claude analysis results.

Builds enriched knowledge graphs that incorporate:
- Claude's phase classifications (0% "other")
- Claude's entity extraction (semantic, not just regex)
- Entity resolution (hostname <-> IP linking)
- Success/failure filtering (failed commands don't produce discoveries)
- Claude's critical path and engagement narrative
"""

import json
import os
import glob
import time
import networkx as nx
from dataclasses import dataclass, field
from typing import Optional

from ithildin.parser import Engagement, CommandBlock, load_all_engagements
from ithildin.entities import Entity, EntityType


_ENTITY_TYPE_MAP = {
    'ip_address': EntityType.IP_ADDRESS,
    'ip': EntityType.IP_ADDRESS,
    'hostname': EntityType.HOSTNAME,
    'domain': EntityType.DOMAIN,
    'service': EntityType.SERVICE,
    'username': EntityType.USERNAME,
    'user': EntityType.USERNAME,
    'hash': EntityType.HASH,
    'network_range': EntityType.NETWORK_RANGE,
    'cidr': EntityType.NETWORK_RANGE,
    'share': EntityType.SHARE,
    'url': EntityType.URL,
    'file_path': EntityType.FILE_PATH,
    'filepath': EntityType.FILE_PATH,
}


def _parse_entity(raw: dict) -> Optional[Entity]:
    etype_str = raw.get('type', '').lower().strip()
    value = raw.get('value', '').strip()
    if not value or not etype_str:
        return None
    etype = _ENTITY_TYPE_MAP.get(etype_str)
    if etype is None:
        return None
    return Entity(etype, value)


def _entity_node_id(entity: Entity) -> str:
    return f"{entity.entity_type.value}:{entity.value}"


class ClaudeKnowledgeGraph:
    """
    Knowledge graph built from Claude's per-engagement analysis.

    Compared to the regex-only KnowledgeGraph, this version:
    - Uses Claude's phase classification (no "other")
    - Uses Claude's entity extraction (semantic)
    - Applies entity resolution to create equivalence edges
    - Filters out failed commands from discovery
    - Incorporates Claude's critical path narrative
    """

    def __init__(self, engagement_id: str):
        self.engagement_id = engagement_id
        self.graph = nx.DiGraph()
        self.knowledge_state: dict[Entity, float] = {}
        self.command_nodes: list[str] = []
        self.entity_nodes: list[str] = []
        self._discovery_times: list[tuple[float, int]] = []
        self.entity_aliases: dict[str, str] = {}  # alias -> canonical
        self.critical_path_narrative: str = ""
        self.engagement_summary: str = ""
        self.claude_critical_path: list[int] = []

    def build_from_claude(self, claude_data: dict, timeline: list[CommandBlock]):
        """
        Build the knowledge graph from Claude analysis + original timeline.

        Args:
            claude_data: Loaded JSON from claude_analysis/<id>.json
            timeline: Original CommandBlock list for wall-clock timestamps
        """
        # Build entity resolution alias map
        for group in claude_data.get('entity_resolution', []):
            canonical = group.get('canonical', '')
            for alias in group.get('aliases', []):
                if alias and canonical and alias != canonical:
                    self.entity_aliases[alias.lower()] = canonical.lower()

        self.critical_path_narrative = claude_data.get('critical_path_narrative', '')
        self.engagement_summary = claude_data.get('engagement_summary', '')
        self.claude_critical_path = claude_data.get('critical_path', [])

        # Map command IDs to timeline blocks for timestamps
        # Claude's command IDs are 1-indexed
        cmd_id_to_block = {}
        for i, block in enumerate(timeline):
            cmd_id_to_block[i + 1] = block

        known_entities: set[str] = set()  # track by canonical value
        cmd_index = 0

        for cmd_data in claude_data.get('commands', []):
            cmd_id = cmd_data.get('id', 0)
            phase = cmd_data.get('phase', 'other')
            success = cmd_data.get('success', True)
            command_text = cmd_data.get('command_clean', '')

            # Get wall-clock time from original timeline
            block = cmd_id_to_block.get(cmd_id)
            wall_time = block.wall_start if block else 0.0
            session_id = block.session_id if block else ''
            hostname = block.hostname if block else None
            duration = block.duration if block else 0.0

            cmd_index += 1
            cmd_node = f"cmd_{cmd_index}"

            # Skip pure shell noise
            if phase == 'shell_operation' and not cmd_data.get('entities_produced'):
                continue

            self.graph.add_node(cmd_node,
                                node_type='command',
                                command=command_text[:200],
                                phase=phase,
                                wall_time=wall_time,
                                session_id=session_id,
                                hostname=hostname,
                                duration=duration,
                                success=success,
                                claude_id=cmd_id)
            self.command_nodes.append(cmd_node)

            # Process consumed entities
            consumed_known = set()
            for raw in cmd_data.get('entities_consumed', []):
                entity = _parse_entity(raw)
                if entity is None:
                    continue

                # Apply entity resolution
                canonical = self._resolve(entity)
                ent_node = _entity_node_id(canonical)

                if canonical.value.lower() in known_entities:
                    if not self.graph.has_edge(ent_node, cmd_node):
                        self.graph.add_edge(ent_node, cmd_node,
                                            edge_type='consumed_by',
                                            wall_time=wall_time)
                    consumed_known.add(canonical)

            # Process produced entities (only from successful commands)
            if success:
                for raw in cmd_data.get('entities_produced', []):
                    entity = _parse_entity(raw)
                    if entity is None:
                        continue

                    canonical = self._resolve(entity)
                    ent_node = _entity_node_id(canonical)

                    if canonical.value.lower() not in known_entities:
                        known_entities.add(canonical.value.lower())
                        self.knowledge_state[canonical] = wall_time

                        self.graph.add_node(ent_node,
                                            node_type='entity',
                                            entity_type=canonical.entity_type.value,
                                            value=canonical.value,
                                            discovered_at=wall_time)
                        self.entity_nodes.append(ent_node)

                        self.graph.add_edge(cmd_node, ent_node,
                                            edge_type='discovered_by',
                                            wall_time=wall_time)

            # Track knowledge accumulation
            self._discovery_times.append((wall_time, len(known_entities)))

            # Build causal edges
            for canonical in consumed_known:
                ent_node = _entity_node_id(canonical)
                for pred in self.graph.predecessors(ent_node):
                    if (self.graph.nodes[pred].get('node_type') == 'command'
                            and self.graph[pred][ent_node].get('edge_type') == 'discovered_by'):
                        if pred != cmd_node:
                            self.graph.add_edge(pred, cmd_node,
                                                edge_type='enables',
                                                via_entity=canonical.value,
                                                wall_time=wall_time)

        # Add entity resolution edges to graph
        for group in claude_data.get('entity_resolution', []):
            canonical = group.get('canonical', '')
            for alias in group.get('aliases', []):
                if alias and canonical:
                    # Find nodes
                    for ent_node in self.entity_nodes:
                        val = self.graph.nodes[ent_node].get('value', '')
                        if val.lower() == alias.lower() or val.lower() == canonical.lower():
                            self.graph.nodes[ent_node]['resolution_group'] = canonical

    def _resolve(self, entity: Entity) -> Entity:
        """Resolve an entity to its canonical form using alias map."""
        canonical_val = self.entity_aliases.get(entity.value.lower())
        if canonical_val:
            return Entity(entity.entity_type, canonical_val)
        return entity

    # --- Query methods (same interface as original KnowledgeGraph) ---

    @property
    def total_entities(self) -> int:
        return len(self.entity_nodes)

    @property
    def total_commands(self) -> int:
        return len(self.command_nodes)

    @property
    def causal_edges(self) -> list[tuple]:
        return [(u, v, d) for u, v, d in self.graph.edges(data=True)
                if d.get('edge_type') == 'enables']

    def knowledge_accumulation_curve(self) -> list[tuple[float, int]]:
        if not self._discovery_times:
            return []
        t0 = self._discovery_times[0][0]
        return [(t - t0, count) for t, count in self._discovery_times]

    def bottleneck_discoveries(self, top_n: int = 10) -> list[dict]:
        bottlenecks = []
        for ent_node in self.entity_nodes:
            enabled_count = sum(1 for u, v, d in self.graph.edges(data=True)
                                if d.get('edge_type') == 'enables'
                                and d.get('via_entity') == self.graph.nodes[ent_node].get('value'))
            if enabled_count > 0:
                bottlenecks.append({
                    'entity_type': self.graph.nodes[ent_node].get('entity_type'),
                    'value': self.graph.nodes[ent_node].get('value'),
                    'enabled_commands': enabled_count,
                })
        bottlenecks.sort(key=lambda x: x['enabled_commands'], reverse=True)
        return bottlenecks[:top_n]

    def critical_path(self) -> list[str]:
        causal_g = nx.DiGraph()
        for u, v, d in self.graph.edges(data=True):
            if d.get('edge_type') == 'enables':
                causal_g.add_edge(u, v)
        if not causal_g.nodes:
            return []
        if nx.is_directed_acyclic_graph(causal_g):
            return nx.dag_longest_path(causal_g)
        return []

    def phase_distribution(self) -> dict[str, int]:
        dist = {}
        for node in self.command_nodes:
            phase = self.graph.nodes[node].get('phase', 'other')
            dist[phase] = dist.get(phase, 0) + 1
        return dist

    def cross_session_flows(self) -> list[dict]:
        flows = []
        for u, v, d in self.graph.edges(data=True):
            if d.get('edge_type') == 'enables':
                src = self.graph.nodes[u].get('session_id', '')
                dst = self.graph.nodes[v].get('session_id', '')
                if src and dst and src != dst:
                    flows.append({
                        'from_cmd': self.graph.nodes[u].get('command', ''),
                        'to_cmd': self.graph.nodes[v].get('command', ''),
                        'via_entity': d.get('via_entity'),
                    })
        return flows

    def summary(self) -> dict:
        causal = self.causal_edges
        cross = self.cross_session_flows()
        cp = self.critical_path()
        return {
            'engagement_id': self.engagement_id,
            'commands': self.total_commands,
            'entities': self.total_entities,
            'causal_edges': len(causal),
            'cross_session_flows': len(cross),
            'critical_path_length': len(cp),
            'phase_distribution': self.phase_distribution(),
            'entity_resolution_aliases': len(self.entity_aliases),
            'engagement_summary': self.engagement_summary,
            'claude_narrative': self.critical_path_narrative,
        }


def build_claude_kg(engagement: Engagement, claude_data: dict) -> ClaudeKnowledgeGraph:
    """Build a knowledge graph from Claude analysis for one engagement."""
    kg = ClaudeKnowledgeGraph(engagement.engagement_id)
    if not engagement._parsed:
        engagement.parse()
    kg.build_from_claude(claude_data, engagement.timeline)
    return kg


def run_full_claude_kg_analysis(base_path: str, claude_dir: str = None,
                                 output_path: str = None):
    """
    Build knowledge graphs from all Claude analyses and produce aggregate results.
    """
    if claude_dir is None:
        claude_dir = os.path.join(base_path, 'claude_analysis')
    if output_path is None:
        output_path = os.path.join(base_path, 'claude_kg_results.json')

    engagements = load_all_engagements(base_path)
    eng_map = {e.engagement_id: e for e in engagements}

    claude_files = sorted(glob.glob(os.path.join(claude_dir, '*.json')))
    print(f"Found {len(claude_files)} Claude analysis files")

    all_results = []
    agg = {
        'total_engagements': 0,
        'total_commands': 0,
        'total_entities': 0,
        'total_causal_edges': 0,
        'total_cross_session': 0,
        'total_resolution_aliases': 0,
        'phase_totals': {},
        'bottleneck_type_counts': {},
        'entity_type_totals': {},
    }

    t0 = time.time()
    n = len(claude_files)

    for i, cfile in enumerate(claude_files):
        eid = os.path.splitext(os.path.basename(cfile))[0]
        eng = eng_map.get(eid)
        if not eng:
            continue

        with open(cfile) as f:
            claude_data = json.load(f)

        if not claude_data.get('commands'):
            continue

        eng.parse()
        elapsed = time.time() - t0
        print(f"[{i+1}/{n}] {eid[:16]} ({len(eng.timeline)} cmds, {elapsed:.0f}s)")

        kg = build_claude_kg(eng, claude_data)
        s = kg.summary()

        # Per-engagement result
        bottlenecks = kg.bottleneck_discoveries(10)
        curve = kg.knowledge_accumulation_curve()

        result = {
            'engagement_id': eid,
            'commands': s['commands'],
            'entities': s['entities'],
            'causal_edges': s['causal_edges'],
            'cross_session_flows': s['cross_session_flows'],
            'critical_path_length': s['critical_path_length'],
            'phase_distribution': s['phase_distribution'],
            'entity_resolution_aliases': s['entity_resolution_aliases'],
            'engagement_summary': s['engagement_summary'],
            'claude_narrative': s['claude_narrative'],
            'bottleneck_discoveries': bottlenecks,
            'knowledge_accumulation': curve,
            'parallelism_ratio': (s['cross_session_flows'] / s['causal_edges']
                                  if s['causal_edges'] > 0 else 0.0),
            'knowledge_density': (s['entities'] / s['commands']
                                  if s['commands'] > 0 else 0.0),
            'causal_density': (s['causal_edges'] / s['commands']
                               if s['commands'] > 0 else 0.0),
        }
        all_results.append(result)

        # Aggregate
        agg['total_engagements'] += 1
        agg['total_commands'] += s['commands']
        agg['total_entities'] += s['entities']
        agg['total_causal_edges'] += s['causal_edges']
        agg['total_cross_session'] += s['cross_session_flows']
        agg['total_resolution_aliases'] += s['entity_resolution_aliases']

        for phase, count in s['phase_distribution'].items():
            agg['phase_totals'][phase] = agg['phase_totals'].get(phase, 0) + count

        for b in bottlenecks:
            bt = b['entity_type']
            agg['bottleneck_type_counts'][bt] = agg['bottleneck_type_counts'].get(bt, 0) + 1

        # Entity type distribution
        for ent_node in kg.entity_nodes:
            etype = kg.graph.nodes[ent_node].get('entity_type', 'unknown')
            agg['entity_type_totals'][etype] = agg['entity_type_totals'].get(etype, 0) + 1

    elapsed = time.time() - t0

    # Compute averages
    ne = max(1, agg['total_engagements'])
    agg['avg_commands'] = agg['total_commands'] / ne
    agg['avg_entities'] = agg['total_entities'] / ne
    agg['avg_causal_edges'] = agg['total_causal_edges'] / ne
    agg['avg_critical_path'] = (sum(r['critical_path_length'] for r in all_results) / ne)
    agg['avg_parallelism_ratio'] = (sum(r['parallelism_ratio'] for r in all_results) / ne)
    agg['avg_knowledge_density'] = (sum(r['knowledge_density'] for r in all_results) / ne)

    # Save
    output = {
        'summary': agg,
        'engagements': all_results,
        'phase_totals': agg['phase_totals'],
        'entity_type_totals': agg['entity_type_totals'],
        'bottleneck_type_counts': agg['bottleneck_type_counts'],
    }

    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n{'='*60}")
    print(f"CLAUDE-ENRICHED KNOWLEDGE GRAPH RESULTS")
    print(f"{'='*60}")
    print(f"Engagements: {agg['total_engagements']}")
    print(f"Commands: {agg['total_commands']}")
    print(f"Entities: {agg['total_entities']}")
    print(f"Causal edges: {agg['total_causal_edges']}")
    print(f"Cross-session flows: {agg['total_cross_session']}")
    print(f"Entity resolution aliases: {agg['total_resolution_aliases']}")
    print(f"Avg critical path: {agg['avg_critical_path']:.1f}")
    print(f"Avg parallelism ratio: {agg['avg_parallelism_ratio']:.2f}")
    print(f"Avg knowledge density: {agg['avg_knowledge_density']:.2f}")
    print(f"\nPhase distribution:")
    for phase, count in sorted(agg['phase_totals'].items(), key=lambda x: -x[1]):
        print(f"  {phase}: {count}")
    print(f"\nEntity types:")
    for etype, count in sorted(agg['entity_type_totals'].items(), key=lambda x: -x[1]):
        print(f"  {etype}: {count}")
    print(f"\nBottleneck types:")
    for bt, count in sorted(agg['bottleneck_type_counts'].items(), key=lambda x: -x[1]):
        print(f"  {bt}: {count}")
    print(f"\nSaved to {output_path}")
    print(f"Completed in {elapsed:.0f}s")


if __name__ == '__main__':
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else '/Users/bobbykuzma/session-research'
    run_full_claude_kg_analysis(base)
