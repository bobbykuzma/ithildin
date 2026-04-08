"""
ITHILDIN — Causal Knowledge Graph Pipeline for Red Team Session Analysis

Named for the moon-letters of Middle-earth: writing that is always present
but invisible until revealed under the right light. Terminal recordings
contain causal structure — Ithildin reveals it.

This is the unified entry point for the full pipeline:
  1. Parse asciicast terminal recordings
  2. Extract entities and classify commands (regex + LLM)
  3. Build causally-aware knowledge graphs
  4. Analyze and visualize engagement structure

Usage:
    # Full analysis with Claude (Azure AI Foundry)
    python -m ithildin analyze /path/to/engagements --claude

    # Regex-only analysis (no LLM required)
    python -m ithildin analyze /path/to/engagements

    # Analyze a single engagement
    python -m ithildin engagement /path/to/engagement_folder

    # Generate visualizations from results
    python -m ithildin visualize results.json /path/to/output

    # Check LLM connectivity
    python -m ithildin status
"""

__version__ = "0.1.0"
__codename__ = "Ithildin"
__tagline__ = "Speak friend, and enter."

import argparse
import json
import os
import sys
import time


BANNER = r"""
  ╦╔╦╗╦ ╦╦╦  ╔╦╗╦╔╗╔
  ║ ║ ╠═╣║║   ║║║║║║
  ╩ ╩ ╩ ╩╩╩═╝═╩╝╩╝╚╝
  Causal Knowledge Graphs
  from Red Team Sessions
  v{version}
""".format(version=__version__)


def cmd_status(args):
    """Check system status and LLM connectivity."""
    print(BANNER)

    print("Checking components...")

    # Check imports
    try:
        from ithildin.parser import load_all_engagements
        print("  [OK] Parser")
    except ImportError as e:
        print(f"  [!!] Parser: {e}")

    try:
        from ithildin.entities import extract_entities
        print("  [OK] Entity extractor")
    except ImportError as e:
        print(f"  [!!] Entity extractor: {e}")

    try:
        from ithildin.knowledge_graph import KnowledgeGraph
        print("  [OK] Knowledge graph (networkx)")
    except ImportError as e:
        print(f"  [!!] Knowledge graph: {e}")

    try:
        import matplotlib
        print("  [OK] Visualization (matplotlib)")
    except ImportError as e:
        print(f"  [!!] Visualization: {e}")

    # Check LM Studio
    try:
        from ithildin.llm_client import LLMClient
        client = LLMClient()
        if client.is_available():
            print(f"  [OK] LM Studio: {client.model}")
        else:
            print("  [--] LM Studio: not running")
    except Exception as e:
        print(f"  [--] LM Studio: {e}")

    # Check Claude
    try:
        from ithildin.claude_client import ClaudeClient
        client = ClaudeClient()
        if client.is_available():
            print(f"  [OK] Claude (Azure): {client.model}")
        else:
            print("  [--] Claude (Azure): not available")
    except Exception as e:
        print(f"  [--] Claude (Azure): {e}")

    # Check data
    if args.path and os.path.isdir(args.path):
        from ithildin.parser import load_all_engagements
        engs = load_all_engagements(args.path)
        print(f"\n  Data: {len(engs)} engagements in {args.path}")

        # Check for existing analysis
        claude_dir = os.path.join(args.path, 'claude_analysis')
        if os.path.isdir(claude_dir):
            import glob
            n = len(glob.glob(os.path.join(claude_dir, '*.json')))
            print(f"  Claude analysis: {n} engagements cached")

        results_file = os.path.join(args.path, 'claude_kg_results.json')
        if os.path.exists(results_file):
            print(f"  KG results: {results_file}")


def cmd_analyze(args):
    """Run full analysis pipeline."""
    print(BANNER)

    base_path = args.path
    if not os.path.isdir(base_path):
        print(f"Error: {base_path} is not a directory")
        sys.exit(1)

    if args.claude:
        # Claude per-engagement analysis
        from ithildin.claude_extract import run_claude_analysis
        print("Mode: Claude per-engagement analysis\n")
        run_claude_analysis(base_path, max_engagements=args.limit)

        # Build knowledge graphs from Claude results
        from ithildin.claude_knowledge_graph import run_full_claude_kg_analysis
        print("\nBuilding knowledge graphs from Claude analysis...\n")
        run_full_claude_kg_analysis(base_path)

    elif args.hybrid:
        # Hybrid regex + local LLM
        from ithildin.hybrid_pipeline import run_hybrid_analysis
        print("Mode: Hybrid (regex + local LLM)\n")
        run_hybrid_analysis(base_path,
                           max_engagements=args.limit,
                           use_llm=True)

    else:
        # Regex-only
        from ithildin.hybrid_pipeline import run_hybrid_analysis
        print("Mode: Regex-only\n")
        run_hybrid_analysis(base_path,
                           max_engagements=args.limit,
                           use_llm=False)


def cmd_visualize(args):
    """Generate visualizations from analysis results."""
    print(BANNER)

    from ithildin.visualize import generate_all_plots
    print(f"Generating plots from {args.results}...\n")
    generate_all_plots(args.results, args.output)

    # Also generate insight plots if claude data exists
    claude_dir = os.path.join(os.path.dirname(args.results), 'claude_analysis')
    if os.path.isdir(claude_dir):
        print("\nGenerating insight plots from Claude analysis...")
        from ithildin.insights_plots import (
            plot_success_by_phase, plot_phase_transitions,
            plot_engagement_depth, plot_oscillation,
            plot_lateral_prerequisites, plot_tool_cooccurrence
        )
        os.makedirs(args.output, exist_ok=True)
        plot_success_by_phase()
        plot_phase_transitions()
        plot_engagement_depth()
        plot_oscillation()
        plot_lateral_prerequisites()
        plot_tool_cooccurrence()


def cmd_engagement(args):
    """Analyze a single engagement."""
    print(BANNER)

    from ithildin.parser import Engagement
    from ithildin.knowledge_graph import build_knowledge_graph

    eng = Engagement(args.path)
    eng.parse()

    print(f"Engagement: {eng.engagement_id}")
    print(f"Sessions: {eng.session_count}")
    print(f"Commands: {len(eng.timeline)}")

    kg = build_knowledge_graph(eng)
    s = kg.summary()

    print(f"\nKnowledge Graph:")
    print(f"  Entities: {s['entities']}")
    print(f"  Causal edges: {s['causal_edges']}")
    print(f"  Cross-session flows: {s['cross_session_flows']}")
    print(f"  Critical path length: {s['critical_path_length']}")
    print(f"  Phases: {s['phase_distribution']}")

    bottlenecks = kg.bottleneck_discoveries(5)
    if bottlenecks:
        print(f"\n  Top bottleneck discoveries:")
        for b in bottlenecks:
            print(f"    {b['entity_type']}:{b['value']} "
                  f"-> enabled {b['enabled_commands']} commands")


def main():
    parser = argparse.ArgumentParser(
        prog='ithildin',
        description='Ithildin: Causal Knowledge Graphs from Red Team Sessions',
    )
    subparsers = parser.add_subparsers(dest='command')

    # status
    p_status = subparsers.add_parser('status', help='Check system status')
    p_status.add_argument('path', nargs='?', default='.', help='Data directory')

    # analyze
    p_analyze = subparsers.add_parser('analyze', help='Run full analysis')
    p_analyze.add_argument('path', help='Directory containing engagement folders')
    p_analyze.add_argument('--claude', action='store_true',
                           help='Use Claude via Azure AI Foundry')
    p_analyze.add_argument('--hybrid', action='store_true',
                           help='Use hybrid regex + local LLM')
    p_analyze.add_argument('--limit', type=int, default=None,
                           help='Max engagements to process')

    # visualize
    p_viz = subparsers.add_parser('visualize', help='Generate plots')
    p_viz.add_argument('results', help='Path to analysis results JSON')
    p_viz.add_argument('output', help='Output directory for plots')

    # engagement
    p_eng = subparsers.add_parser('engagement', help='Analyze single engagement')
    p_eng.add_argument('path', help='Path to engagement folder')

    args = parser.parse_args()

    if args.command == 'status':
        cmd_status(args)
    elif args.command == 'analyze':
        cmd_analyze(args)
    elif args.command == 'visualize':
        cmd_visualize(args)
    elif args.command == 'engagement':
        cmd_engagement(args)
    else:
        print(BANNER)
        parser.print_help()


if __name__ == '__main__':
    main()
