"""
Hybrid analysis pipeline: regex first pass + LLM second pass.

Strategy:
1. Parse all cast files with the fast regex parser (seconds)
2. Run regex entity extraction on everything (seconds)
3. Identify blocks needing LLM analysis:
   - Commands classified as "other" phase
   - Commands with rich output but few regex-extracted entities
   - Commands that appear to be prompt fragments
4. Send those blocks to the LLM (minutes to hours, cached)
5. Merge results: LLM results override regex where available
6. Build the knowledge graph from merged data
"""

import os
import json
import time
from dataclasses import dataclass, field
from typing import Optional

from ithildin.parser import Engagement, CommandBlock, load_all_engagements
from ithildin.entities import (
    Entity, EntityType, Extraction, extract_entities, classify_command,
    extract_tool
)
from ithildin.llm_client import LLMClient
from ithildin.llm_extract import LLMExtractor, LLMExtractionResult, resolve_entities
from ithildin.knowledge_graph import KnowledgeGraph


@dataclass
class EnrichedBlock:
    """A command block enriched with both regex and LLM analysis."""
    block: CommandBlock
    regex_extraction: Extraction
    regex_phase: str
    llm_result: Optional[LLMExtractionResult] = None
    needs_llm: bool = False

    @property
    def phase(self) -> str:
        """Best available phase classification."""
        if self.llm_result and self.llm_result.phase != 'other':
            return self.llm_result.phase
        return self.regex_phase

    @property
    def extraction(self) -> Extraction:
        """Best available entity extraction — merge regex + LLM."""
        if not self.llm_result:
            return self.regex_extraction

        merged = Extraction()
        # Start with regex entities
        merged.command_entities = set(self.regex_extraction.command_entities)
        merged.output_entities = set(self.regex_extraction.output_entities)
        # Add LLM entities
        merged.command_entities |= set(self.llm_result.entities_consumed)
        merged.output_entities |= set(self.llm_result.entities_produced)
        merged.output_entities |= set(self.llm_result.entities_consumed)
        return merged

    @property
    def success(self) -> bool:
        if self.llm_result:
            return self.llm_result.success
        return True  # assume success without LLM

    @property
    def entity_links(self) -> list[dict]:
        if self.llm_result:
            return self.llm_result.entity_links
        return []


def _should_send_to_llm(block: CommandBlock, regex_phase: str,
                         regex_extraction: Extraction) -> bool:
    """Decide whether a command block should be sent to the LLM."""
    # Always send "other" phase commands — the LLM might classify them better
    if regex_phase == 'other':
        return True

    # Send if the command has substantial output but regex found few entities
    output_len = len(block.output) if block.output else 0
    entity_count = len(regex_extraction.all_entities)
    if output_len > 500 and entity_count < 3:
        return True

    # Send credential access commands — LLM can detect success/failure
    if regex_phase == 'credential_access':
        return True

    return False


class HybridPipeline:
    """
    Hybrid regex + LLM analysis pipeline.

    Usage:
        pipeline = HybridPipeline()
        results = pipeline.process_engagement(engagement)
        kg = pipeline.build_knowledge_graph(engagement, results)
    """

    def __init__(self, llm_client: LLMClient = None, use_llm: bool = True):
        self.use_llm = use_llm
        self.llm_extractor = None

        if use_llm:
            client = llm_client or LLMClient()
            self.llm_extractor = LLMExtractor(client)
            if not self.llm_extractor.available:
                print("Warning: LM Studio not available — falling back to regex-only mode")
                self.use_llm = False

    def process_engagement(self, engagement: Engagement,
                           llm_limit: int = None) -> list[EnrichedBlock]:
        """
        Process an engagement through the hybrid pipeline.

        Args:
            engagement: Parsed engagement
            llm_limit: Max blocks to send to LLM (None = no limit)

        Returns:
            List of EnrichedBlock with merged analysis
        """
        if not engagement._parsed:
            engagement.parse()

        # Phase 1: Regex pass on all blocks
        enriched = []
        for block in engagement.timeline:
            regex_ext = extract_entities(block.command, block.output)
            regex_phase = classify_command(block.command)
            needs_llm = self.use_llm and _should_send_to_llm(
                block, regex_phase, regex_ext)

            enriched.append(EnrichedBlock(
                block=block,
                regex_extraction=regex_ext,
                regex_phase=regex_phase,
                needs_llm=needs_llm,
            ))

        # Phase 2: LLM pass on selected blocks
        if self.use_llm and self.llm_extractor:
            llm_blocks = [eb for eb in enriched if eb.needs_llm]
            if llm_limit:
                llm_blocks = llm_blocks[:llm_limit]

            if llm_blocks:
                print(f"  LLM pass: {len(llm_blocks)}/{len(enriched)} blocks "
                      f"({len(llm_blocks)/len(enriched)*100:.0f}%)")

                for i, eb in enumerate(llm_blocks):
                    try:
                        result = self.llm_extractor.extract(
                            eb.block.command, eb.block.output)
                        if result:
                            eb.llm_result = result
                    except Exception as e:
                        self.llm_extractor.client.errors += 1

                    if (i + 1) % 25 == 0:
                        stats = self.llm_extractor.stats()
                        print(f"    {i+1}/{len(llm_blocks)} "
                              f"(cache: {stats['cache_hit_rate']:.0%})")

        return enriched

    def build_knowledge_graph(self, engagement: Engagement,
                              enriched_blocks: list[EnrichedBlock]) -> KnowledgeGraph:
        """
        Build a knowledge graph from enriched blocks.

        Uses the merged extraction and phase data from both regex and LLM.
        Incorporates entity resolution links from LLM.
        """
        import networkx as nx
        from ithildin.knowledge_graph import _entity_node_id, _is_noise_entity

        kg = KnowledgeGraph(engagement)
        known_entities: set[Entity] = set()
        cmd_index = 0

        # Collect all entity links for resolution
        all_links = []

        for eb in enriched_blocks:
            # Skip failed commands if LLM detected failure
            if not eb.success and eb.llm_result:
                continue

            cmd_index += 1
            cmd_node = f"cmd_{cmd_index}"
            phase = eb.phase
            extraction = eb.extraction
            block = eb.block

            # Skip noise
            if phase == 'shell_operation' and not extraction.produced:
                continue

            # Add command node
            kg.graph.add_node(cmd_node,
                              node_type='command',
                              command=block.command[:200],
                              phase=phase,
                              wall_time=block.wall_start,
                              session_id=block.session_id,
                              hostname=block.hostname,
                              working_dir=block.working_dir,
                              duration=block.duration,
                              llm_analyzed=eb.llm_result is not None)
            kg.command_nodes.append(cmd_node)

            # Process consumed entities
            consumed_known = set()
            for entity in extraction.consumed:
                if _is_noise_entity(entity):
                    continue
                ent_node = _entity_node_id(entity)
                if entity in known_entities:
                    if not kg.graph.has_edge(ent_node, cmd_node):
                        kg.graph.add_edge(ent_node, cmd_node,
                                          edge_type='consumed_by',
                                          wall_time=block.wall_start)
                    consumed_known.add(entity)

            # Process produced entities
            for entity in extraction.produced:
                if _is_noise_entity(entity):
                    continue
                ent_node = _entity_node_id(entity)
                if entity not in known_entities:
                    known_entities.add(entity)
                    kg.knowledge_state[entity] = block.wall_start
                    kg.graph.add_node(ent_node,
                                      node_type='entity',
                                      entity_type=entity.entity_type.value,
                                      value=entity.value,
                                      discovered_at=block.wall_start)
                    kg.entity_nodes.append(ent_node)
                    kg.graph.add_edge(cmd_node, ent_node,
                                      edge_type='discovered_by',
                                      wall_time=block.wall_start)

            # Knowledge accumulation
            kg._discovery_times.append(
                (block.wall_start, len(known_entities)))

            # Build causal edges
            for entity in consumed_known:
                ent_node = _entity_node_id(entity)
                for pred in kg.graph.predecessors(ent_node):
                    if (kg.graph.nodes[pred].get('node_type') == 'command'
                            and kg.graph[pred][ent_node].get('edge_type') == 'discovered_by'):
                        if pred != cmd_node:
                            kg.graph.add_edge(pred, cmd_node,
                                              edge_type='enables',
                                              via_entity=entity.value,
                                              wall_time=block.wall_start)

            # Collect entity links from LLM
            all_links.extend(eb.entity_links)

        # Apply entity resolution links as additional graph edges
        for link in all_links:
            a = link.get('entity_a', '')
            b = link.get('entity_b', '')
            rel = link.get('relationship', 'related')
            if a and b:
                # Find these entities in the graph
                node_a = None
                node_b = None
                for ent_node in kg.entity_nodes:
                    val = kg.graph.nodes[ent_node].get('value', '')
                    if val == a:
                        node_a = ent_node
                    if val == b:
                        node_b = ent_node
                if node_a and node_b and node_a != node_b:
                    kg.graph.add_edge(node_a, node_b,
                                      edge_type='resolves_to',
                                      relationship=rel)

        return kg

    def stats(self) -> dict:
        """Pipeline statistics."""
        s = {'mode': 'hybrid' if self.use_llm else 'regex-only'}
        if self.llm_extractor:
            s['llm'] = self.llm_extractor.stats()
        return s


def run_hybrid_analysis(base_path: str, max_engagements: int = None,
                        llm_limit_per_engagement: int = None,
                        use_llm: bool = True):
    """
    Run the hybrid pipeline across engagements and print comparison stats.
    """
    pipeline = HybridPipeline(use_llm=use_llm)
    engagements = load_all_engagements(base_path)
    if max_engagements:
        engagements = engagements[:max_engagements]

    print(f"Pipeline mode: {pipeline.stats()['mode']}")
    print(f"Processing {len(engagements)} engagements...\n")

    total_commands = 0
    total_llm_analyzed = 0
    phase_counts = {}
    phase_counts_regex = {}

    t0 = time.time()

    n_eng = len(engagements)
    for i, eng in enumerate(engagements):
        elapsed = time.time() - t0
        print(f"[{i+1}/{n_eng}] Processing {eng.engagement_id[:16]}... ({elapsed:.0f}s elapsed)")
        eng.parse()
        results = pipeline.process_engagement(eng, llm_limit=llm_limit_per_engagement)

        llm_this = sum(1 for eb in results if eb.llm_result)
        for eb in results:
            total_commands += 1
            if eb.llm_result:
                total_llm_analyzed += 1
            phase = eb.phase
            phase_counts[phase] = phase_counts.get(phase, 0) + 1
            phase_counts_regex[eb.regex_phase] = phase_counts_regex.get(eb.regex_phase, 0) + 1

        print(f"  -> {len(results)} commands, {llm_this} LLM-analyzed")

        if (i + 1) % 5 == 0:
            elapsed = time.time() - t0
            print(f"  Processed {i+1}/{len(engagements)} ({elapsed:.1f}s)")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s")
    print(f"Total commands: {total_commands}")
    print(f"LLM analyzed: {total_llm_analyzed} ({total_llm_analyzed/max(1,total_commands)*100:.1f}%)")

    print(f"\nPhase distribution (regex-only):")
    for phase, count in sorted(phase_counts_regex.items(), key=lambda x: -x[1]):
        print(f"  {phase}: {count} ({count/total_commands*100:.1f}%)")

    if total_llm_analyzed > 0:
        print(f"\nPhase distribution (hybrid):")
        for phase, count in sorted(phase_counts.items(), key=lambda x: -x[1]):
            pct = count / total_commands * 100
            regex_count = phase_counts_regex.get(phase, 0)
            delta = count - regex_count
            delta_str = f" ({'+' if delta >= 0 else ''}{delta})" if delta != 0 else ""
            print(f"  {phase}: {count} ({pct:.1f}%){delta_str}")

    print(f"\nPipeline stats: {json.dumps(pipeline.stats(), indent=2)}")


if __name__ == '__main__':
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else '/Users/bobbykuzma/session-research'
    max_eng = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    run_hybrid_analysis(base, max_engagements=max_eng, llm_limit_per_engagement=50)
