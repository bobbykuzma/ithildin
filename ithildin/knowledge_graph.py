"""
Knowledge State Machine / Causally-Aware Knowledge Graph.

Builds an evolving knowledge graph from engagement timelines where:
- Nodes are knowledge atoms (entities) and actions (commands)
- Edges encode causal relationships:
  - discovered_by: entity was first seen in the output of this command
  - consumed_by: entity was used as input to this command
  - enables: command A's output enabled command B (transitive causal link)
  - temporal: strict temporal ordering between commands
"""

import networkx as nx
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from ithildin.parser import Engagement, CommandBlock
from ithildin.entities import (
    Entity, EntityType, Extraction, extract_entities, classify_command
)


@dataclass
class KnowledgeEvent:
    """A timestamped knowledge state change."""
    wall_time: float
    event_type: str  # 'discovery', 'consumption', 'command'
    entity: Optional[Entity] = None
    command: Optional[str] = None
    session_id: str = ""
    phase: str = ""


class KnowledgeGraph:
    """
    Causally-aware knowledge graph for an engagement.

    Tracks what was known at any point in time, how knowledge was acquired,
    and which knowledge enabled which actions.
    """

    def __init__(self, engagement: Engagement):
        self.engagement = engagement
        self.graph = nx.DiGraph()
        self.knowledge_state: dict[Entity, float] = {}  # entity -> first_seen_time
        self.events: list[KnowledgeEvent] = []
        self.command_nodes: list[str] = []
        self.entity_nodes: list[str] = []

        # Metrics accumulators
        self._discovery_times: list[tuple[float, int]] = []  # (time, cumulative_count)

    def build(self):
        """Construct the full knowledge graph from the engagement timeline."""
        if not self.engagement._parsed:
            self.engagement.parse()

        known_entities: set[Entity] = set()
        cmd_index = 0

        for block in self.engagement.timeline:
            cmd_index += 1
            cmd_node = f"cmd_{cmd_index}"
            phase = classify_command(block.command)
            extraction = extract_entities(block.command, block.output)

            # Skip noise commands
            if phase == 'shell_operation' and not extraction.produced:
                continue

            # Add command node
            self.graph.add_node(cmd_node,
                                node_type='command',
                                command=block.command[:200],
                                phase=phase,
                                wall_time=block.wall_start,
                                session_id=block.session_id,
                                hostname=block.hostname,
                                working_dir=block.working_dir,
                                duration=block.duration)
            self.command_nodes.append(cmd_node)

            # Process consumed entities (inputs to this command)
            consumed_known = set()
            for entity in extraction.consumed:
                if _is_noise_entity(entity):
                    continue
                ent_node = _entity_node_id(entity)

                if entity in known_entities:
                    # This command CONSUMED previously discovered knowledge
                    if not self.graph.has_edge(ent_node, cmd_node):
                        self.graph.add_edge(ent_node, cmd_node,
                                            edge_type='consumed_by',
                                            wall_time=block.wall_start)
                    consumed_known.add(entity)

                    self.events.append(KnowledgeEvent(
                        wall_time=block.wall_start,
                        event_type='consumption',
                        entity=entity,
                        command=block.command[:200],
                        session_id=block.session_id,
                        phase=phase,
                    ))

            # Process produced entities (outputs / discoveries)
            new_discoveries = set()
            for entity in extraction.produced:
                if _is_noise_entity(entity):
                    continue
                ent_node = _entity_node_id(entity)

                if entity not in known_entities:
                    # NEW DISCOVERY
                    known_entities.add(entity)
                    self.knowledge_state[entity] = block.wall_start

                    self.graph.add_node(ent_node,
                                        node_type='entity',
                                        entity_type=entity.entity_type.value,
                                        value=entity.value,
                                        discovered_at=block.wall_start)
                    self.entity_nodes.append(ent_node)

                    # discovered_by edge
                    self.graph.add_edge(cmd_node, ent_node,
                                        edge_type='discovered_by',
                                        wall_time=block.wall_start)

                    new_discoveries.add(entity)

                    self.events.append(KnowledgeEvent(
                        wall_time=block.wall_start,
                        event_type='discovery',
                        entity=entity,
                        command=block.command[:200],
                        session_id=block.session_id,
                        phase=phase,
                    ))

            # Track knowledge accumulation
            self._discovery_times.append(
                (block.wall_start, len(known_entities))
            )

            # Build CAUSAL EDGES: if this command consumed entity X,
            # and entity X was discovered by command Y, then Y enables this command
            for entity in consumed_known:
                ent_node = _entity_node_id(entity)
                # Find the command that discovered this entity
                for pred in self.graph.predecessors(ent_node):
                    if (self.graph.nodes[pred].get('node_type') == 'command'
                            and self.graph[pred][ent_node].get('edge_type') == 'discovered_by'):
                        # pred's discovery ENABLED this command
                        if pred != cmd_node:
                            self.graph.add_edge(pred, cmd_node,
                                                edge_type='enables',
                                                via_entity=entity.value,
                                                wall_time=block.wall_start)

    # --- Query methods ---

    @property
    def total_entities(self) -> int:
        return len(self.entity_nodes)

    @property
    def total_commands(self) -> int:
        return len(self.command_nodes)

    @property
    def causal_edges(self) -> list[tuple]:
        """All 'enables' edges representing causal dependencies."""
        return [(u, v, d) for u, v, d in self.graph.edges(data=True)
                if d.get('edge_type') == 'enables']

    @property
    def discovery_edges(self) -> list[tuple]:
        return [(u, v, d) for u, v, d in self.graph.edges(data=True)
                if d.get('edge_type') == 'discovered_by']

    @property
    def consumption_edges(self) -> list[tuple]:
        return [(u, v, d) for u, v, d in self.graph.edges(data=True)
                if d.get('edge_type') == 'consumed_by']

    def knowledge_at_time(self, t: float) -> set[Entity]:
        """Return the set of known entities at a given wall-clock time."""
        return {e for e, first_seen in self.knowledge_state.items()
                if first_seen <= t}

    def knowledge_accumulation_curve(self) -> list[tuple[float, int]]:
        """Return (time, count) pairs showing knowledge growth over time."""
        if not self._discovery_times:
            return []
        # Normalize to relative time from engagement start
        t0 = self._discovery_times[0][0]
        return [(t - t0, count) for t, count in self._discovery_times]

    def bottleneck_discoveries(self, top_n: int = 10) -> list[dict]:
        """
        Find entities whose discovery enabled the most downstream commands.
        These are the knowledge bottlenecks of the engagement.
        """
        bottlenecks = []
        for ent_node in self.entity_nodes:
            # Find all commands enabled through this entity
            enabled_count = 0
            for u, v, d in self.graph.edges(data=True):
                if (d.get('edge_type') == 'enables'
                        and d.get('via_entity') == self.graph.nodes[ent_node].get('value')):
                    enabled_count += 1

            if enabled_count > 0:
                bottlenecks.append({
                    'entity_node': ent_node,
                    'entity_type': self.graph.nodes[ent_node].get('entity_type'),
                    'value': self.graph.nodes[ent_node].get('value'),
                    'enabled_commands': enabled_count,
                    'discovered_at': self.graph.nodes[ent_node].get('discovered_at'),
                })

        bottlenecks.sort(key=lambda x: x['enabled_commands'], reverse=True)
        return bottlenecks[:top_n]

    def critical_path(self) -> list[str]:
        """
        Find the longest causal chain (enables edges only).
        This represents the engagement's critical path.
        """
        # Build subgraph of only causal edges
        causal_g = nx.DiGraph()
        for u, v, d in self.graph.edges(data=True):
            if d.get('edge_type') == 'enables':
                causal_g.add_edge(u, v)

        if not causal_g.nodes:
            return []

        return nx.dag_longest_path(causal_g) if nx.is_directed_acyclic_graph(causal_g) else []

    def phase_distribution(self) -> dict[str, int]:
        """Count commands by operational phase."""
        dist = {}
        for node in self.command_nodes:
            phase = self.graph.nodes[node].get('phase', 'other')
            dist[phase] = dist.get(phase, 0) + 1
        return dist

    def cross_session_flows(self) -> list[dict]:
        """
        Find causal links that cross session boundaries.
        These represent knowledge transfer between terminal windows.
        """
        flows = []
        for u, v, d in self.graph.edges(data=True):
            if d.get('edge_type') == 'enables':
                src_session = self.graph.nodes[u].get('session_id', '')
                dst_session = self.graph.nodes[v].get('session_id', '')
                if src_session and dst_session and src_session != dst_session:
                    flows.append({
                        'from_cmd': self.graph.nodes[u].get('command', ''),
                        'to_cmd': self.graph.nodes[v].get('command', ''),
                        'via_entity': d.get('via_entity'),
                        'from_session': src_session,
                        'to_session': dst_session,
                    })
        return flows

    def entity_fan_out(self) -> dict[str, int]:
        """For each entity type, how many downstream commands does it enable on average?"""
        type_counts: dict[str, list[int]] = {}
        for ent_node in self.entity_nodes:
            etype = self.graph.nodes[ent_node].get('entity_type', 'unknown')
            # Count consumption edges from this entity
            consumers = sum(1 for _, _, d in self.graph.out_edges(ent_node, data=True)
                            if d.get('edge_type') == 'consumed_by')
            # Actually, consumed_by edges go entity -> command
            consumers = sum(1 for _, v, d in self.graph.edges(data=True)
                            if d.get('edge_type') == 'consumed_by'
                            and _ == ent_node)
            type_counts.setdefault(etype, []).append(consumers)

        return {t: sum(v) / len(v) if v else 0 for t, v in type_counts.items()}

    def summary(self) -> dict:
        """Compute summary statistics for this knowledge graph."""
        return {
            'engagement_id': self.engagement.engagement_id,
            'sessions': self.engagement.session_count,
            'commands': self.total_commands,
            'entities': self.total_entities,
            'causal_edges': len(self.causal_edges),
            'discovery_edges': len(self.discovery_edges),
            'consumption_edges': len(self.consumption_edges),
            'cross_session_flows': len(self.cross_session_flows()),
            'critical_path_length': len(self.critical_path()),
            'phase_distribution': self.phase_distribution(),
            'duration_hours': self.engagement.duration_hours,
        }


def _entity_node_id(entity: Entity) -> str:
    """Create a unique node ID for an entity."""
    return f"{entity.entity_type.value}:{entity.value}"


def _is_noise_entity(entity: Entity) -> bool:
    """Filter out entities that are noise (shell builtins, common paths, etc.)."""
    if entity.entity_type == EntityType.TOOL:
        if entity.value in ('fish', 'clear', 'cd', 'ls', 'cat', 'echo',
                            'pwd', 'mkdir', 'cp', 'mv', 'rm', 'head',
                            'tail', 'grep', 'less', 'vi', 'vim', 'nano',
                            'export', 'source', 'history', 'exit'):
            return True
    if entity.entity_type == EntityType.FILE_PATH:
        # Filter out short paths (working dirs) and common base paths
        if len(entity.value) < 10:
            return True
        if entity.value.startswith('/h/p/') and entity.value.count('/') <= 3:
            return True
        if entity.value.startswith('/home/procircular') and entity.value.count('/') <= 3:
            return True
    return False


def build_knowledge_graph(engagement: Engagement) -> KnowledgeGraph:
    """Convenience function: parse engagement and build its knowledge graph."""
    engagement.parse()
    kg = KnowledgeGraph(engagement)
    kg.build()
    return kg


if __name__ == '__main__':
    import json as jsonlib
    from ithildin.parser import load_all_engagements

    engagements = load_all_engagements('/Users/bobbykuzma/session-research')

    # Build graphs for first few engagements
    for eng in engagements[:5]:
        kg = build_knowledge_graph(eng)
        summary = kg.summary()
        print(f"\n{'='*60}")
        print(f"Engagement: {summary['engagement_id']}")
        print(f"  Sessions: {summary['sessions']}, Commands: {summary['commands']}, Entities: {summary['entities']}")
        print(f"  Causal edges: {summary['causal_edges']}, Cross-session flows: {summary['cross_session_flows']}")
        print(f"  Critical path length: {summary['critical_path_length']}")
        print(f"  Duration: {summary['duration_hours']:.1f}h" if summary['duration_hours'] else "  Duration: N/A")
        print(f"  Phases: {summary['phase_distribution']}")

        bottlenecks = kg.bottleneck_discoveries(5)
        if bottlenecks:
            print(f"  Top bottleneck discoveries:")
            for b in bottlenecks:
                print(f"    {b['entity_type']}:{b['value']} -> enabled {b['enabled_commands']} commands")
