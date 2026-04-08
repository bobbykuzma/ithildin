"""
Analysis and metrics module for engagement knowledge graphs.

Computes aggregate statistics, cross-engagement comparisons,
and produces data structures suitable for visualization.
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from typing import Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

from ithildin.parser import Engagement, load_all_engagements
from ithildin.knowledge_graph import KnowledgeGraph, build_knowledge_graph


@dataclass
class EngagementMetrics:
    """Computed metrics for a single engagement."""
    engagement_id: str
    session_count: int = 0
    command_count: int = 0
    entity_count: int = 0
    causal_edge_count: int = 0
    discovery_edge_count: int = 0
    consumption_edge_count: int = 0
    cross_session_flow_count: int = 0
    critical_path_length: int = 0
    duration_hours: float = 0.0
    phase_distribution: dict = field(default_factory=dict)
    entity_type_distribution: dict = field(default_factory=dict)
    bottleneck_discoveries: list = field(default_factory=list)
    knowledge_accumulation: list = field(default_factory=list)
    parallelism_ratio: float = 0.0  # cross-session / total causal edges
    knowledge_density: float = 0.0  # entities per command
    causal_density: float = 0.0     # causal edges per command


def analyze_engagement(engagement: Engagement) -> Optional[EngagementMetrics]:
    """Compute full metrics for a single engagement."""
    try:
        kg = build_knowledge_graph(engagement)
    except Exception as e:
        print(f"Error building KG for {engagement.engagement_id}: {e}")
        return None

    if kg.total_commands == 0:
        return None

    summary = kg.summary()
    bottlenecks = kg.bottleneck_discoveries(10)
    accumulation = kg.knowledge_accumulation_curve()

    # Entity type distribution
    entity_types = {}
    for node in kg.entity_nodes:
        etype = kg.graph.nodes[node].get('entity_type', 'unknown')
        entity_types[etype] = entity_types.get(etype, 0) + 1

    metrics = EngagementMetrics(
        engagement_id=engagement.engagement_id,
        session_count=summary['sessions'],
        command_count=summary['commands'],
        entity_count=summary['entities'],
        causal_edge_count=summary['causal_edges'],
        discovery_edge_count=summary['discovery_edges'],
        consumption_edge_count=summary['consumption_edges'],
        cross_session_flow_count=summary['cross_session_flows'],
        critical_path_length=summary['critical_path_length'],
        duration_hours=summary['duration_hours'] or 0.0,
        phase_distribution=summary['phase_distribution'],
        entity_type_distribution=entity_types,
        bottleneck_discoveries=[{
            'entity_type': b['entity_type'],
            'value': b['value'],
            'enabled_commands': b['enabled_commands'],
        } for b in bottlenecks],
        knowledge_accumulation=accumulation,
        parallelism_ratio=(summary['cross_session_flows'] / summary['causal_edges']
                           if summary['causal_edges'] > 0 else 0.0),
        knowledge_density=(summary['entities'] / summary['commands']
                           if summary['commands'] > 0 else 0.0),
        causal_density=(summary['causal_edges'] / summary['commands']
                        if summary['commands'] > 0 else 0.0),
    )
    return metrics


@dataclass
class AggregateAnalysis:
    """Cross-engagement aggregate analysis."""
    total_engagements: int = 0
    total_sessions: int = 0
    total_commands: int = 0
    total_entities: int = 0
    total_causal_edges: int = 0

    avg_commands_per_engagement: float = 0.0
    avg_entities_per_engagement: float = 0.0
    avg_causal_edges: float = 0.0
    avg_critical_path: float = 0.0
    avg_parallelism_ratio: float = 0.0
    avg_knowledge_density: float = 0.0
    avg_duration_hours: float = 0.0

    # Phase aggregates
    phase_totals: dict = field(default_factory=dict)

    # Entity type aggregates
    entity_type_totals: dict = field(default_factory=dict)

    # Most common bottleneck entity types
    bottleneck_type_counts: dict = field(default_factory=dict)

    # Per-engagement metrics for distribution plots
    engagement_metrics: list = field(default_factory=list)


def run_full_analysis(base_path: str, max_engagements: int = None) -> AggregateAnalysis:
    """Run analysis across all engagements."""
    engagements = load_all_engagements(base_path)
    if max_engagements:
        engagements = engagements[:max_engagements]

    print(f"Analyzing {len(engagements)} engagements...")
    t0 = time.time()

    all_metrics: list[EngagementMetrics] = []
    for i, eng in enumerate(engagements):
        metrics = analyze_engagement(eng)
        if metrics and metrics.command_count > 0:
            all_metrics.append(metrics)
        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(f"  Processed {i+1}/{len(engagements)} ({elapsed:.1f}s)")

    elapsed = time.time() - t0
    print(f"Analysis complete: {len(all_metrics)} valid engagements in {elapsed:.1f}s")

    # Aggregate
    agg = AggregateAnalysis()
    agg.total_engagements = len(all_metrics)
    agg.engagement_metrics = all_metrics

    if not all_metrics:
        return agg

    agg.total_sessions = sum(m.session_count for m in all_metrics)
    agg.total_commands = sum(m.command_count for m in all_metrics)
    agg.total_entities = sum(m.entity_count for m in all_metrics)
    agg.total_causal_edges = sum(m.causal_edge_count for m in all_metrics)

    n = len(all_metrics)
    agg.avg_commands_per_engagement = agg.total_commands / n
    agg.avg_entities_per_engagement = agg.total_entities / n
    agg.avg_causal_edges = agg.total_causal_edges / n
    agg.avg_critical_path = sum(m.critical_path_length for m in all_metrics) / n
    agg.avg_parallelism_ratio = sum(m.parallelism_ratio for m in all_metrics) / n
    agg.avg_knowledge_density = sum(m.knowledge_density for m in all_metrics) / n

    durations = [m.duration_hours for m in all_metrics if m.duration_hours > 0]
    agg.avg_duration_hours = sum(durations) / len(durations) if durations else 0.0

    # Phase totals
    for m in all_metrics:
        for phase, count in m.phase_distribution.items():
            agg.phase_totals[phase] = agg.phase_totals.get(phase, 0) + count

    # Entity type totals
    for m in all_metrics:
        for etype, count in m.entity_type_distribution.items():
            agg.entity_type_totals[etype] = agg.entity_type_totals.get(etype, 0) + count

    # Bottleneck type frequency
    for m in all_metrics:
        for b in m.bottleneck_discoveries:
            etype = b['entity_type']
            agg.bottleneck_type_counts[etype] = agg.bottleneck_type_counts.get(etype, 0) + 1

    return agg


def save_analysis(agg: AggregateAnalysis, output_path: str):
    """Save analysis results to JSON."""
    data = {
        'summary': {
            'total_engagements': agg.total_engagements,
            'total_sessions': agg.total_sessions,
            'total_commands': agg.total_commands,
            'total_entities': agg.total_entities,
            'total_causal_edges': agg.total_causal_edges,
            'avg_commands_per_engagement': agg.avg_commands_per_engagement,
            'avg_entities_per_engagement': agg.avg_entities_per_engagement,
            'avg_causal_edges': agg.avg_causal_edges,
            'avg_critical_path': agg.avg_critical_path,
            'avg_parallelism_ratio': agg.avg_parallelism_ratio,
            'avg_knowledge_density': agg.avg_knowledge_density,
            'avg_duration_hours': agg.avg_duration_hours,
        },
        'phase_totals': agg.phase_totals,
        'entity_type_totals': agg.entity_type_totals,
        'bottleneck_type_counts': agg.bottleneck_type_counts,
        'engagements': [],
    }

    for m in agg.engagement_metrics:
        data['engagements'].append({
            'engagement_id': m.engagement_id,
            'session_count': m.session_count,
            'command_count': m.command_count,
            'entity_count': m.entity_count,
            'causal_edge_count': m.causal_edge_count,
            'cross_session_flow_count': m.cross_session_flow_count,
            'critical_path_length': m.critical_path_length,
            'duration_hours': m.duration_hours,
            'parallelism_ratio': m.parallelism_ratio,
            'knowledge_density': m.knowledge_density,
            'causal_density': m.causal_density,
            'phase_distribution': m.phase_distribution,
            'entity_type_distribution': m.entity_type_distribution,
            'bottleneck_discoveries': m.bottleneck_discoveries,
            'knowledge_accumulation': m.knowledge_accumulation,
        })

    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    print(f"Saved analysis to {output_path}")


if __name__ == '__main__':
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else '/Users/bobbykuzma/session-research'
    output = sys.argv[2] if len(sys.argv) > 2 else '/Users/bobbykuzma/session-research/analysis_results.json'

    agg = run_full_analysis(base)

    print(f"\n{'='*60}")
    print(f"AGGREGATE RESULTS")
    print(f"{'='*60}")
    print(f"Engagements analyzed: {agg.total_engagements}")
    print(f"Total sessions: {agg.total_sessions}")
    print(f"Total commands: {agg.total_commands}")
    print(f"Total entities discovered: {agg.total_entities}")
    print(f"Total causal edges: {agg.total_causal_edges}")
    print(f"Avg commands/engagement: {agg.avg_commands_per_engagement:.1f}")
    print(f"Avg entities/engagement: {agg.avg_entities_per_engagement:.1f}")
    print(f"Avg causal edges/engagement: {agg.avg_causal_edges:.1f}")
    print(f"Avg critical path length: {agg.avg_critical_path:.1f}")
    print(f"Avg parallelism ratio: {agg.avg_parallelism_ratio:.2f}")
    print(f"Avg knowledge density: {agg.avg_knowledge_density:.2f}")
    print(f"Avg duration: {agg.avg_duration_hours:.1f}h")
    print(f"\nPhase distribution:")
    for phase, count in sorted(agg.phase_totals.items(), key=lambda x: -x[1]):
        print(f"  {phase}: {count}")
    print(f"\nEntity type distribution:")
    for etype, count in sorted(agg.entity_type_totals.items(), key=lambda x: -x[1]):
        print(f"  {etype}: {count}")
    print(f"\nMost common bottleneck entity types:")
    for etype, count in sorted(agg.bottleneck_type_counts.items(), key=lambda x: -x[1]):
        print(f"  {etype}: {count}")

    save_analysis(agg, output)
