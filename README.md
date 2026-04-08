# Ithildin

**Causal Knowledge Graphs from Red Team Terminal Sessions**

*Named for the moon-letters of Middle-earth: writing that is always present but invisible until revealed under the right light.*

Ithildin extracts causal knowledge graphs from penetration testing terminal recordings (asciicast format). It parses concurrent terminal sessions into a unified timeline, extracts knowledge atoms (IPs, hostnames, credentials, services), and builds a directed graph where edges represent genuine information dependencies between commands.

## Key Findings

From analysis of 95 real-world red team engagements:

- Operators follow a **credential-discovery spiral** (mean 12 oscillations), not a linear kill chain
- Lateral movement fails **57.6%** of the time
- **Hostnames**, not IP addresses, are the primary knowledge bottleneck
- Causal edge density at **3.9x** predicts whether engagements reach exploitation
- Entity resolution increases observable causal density by **1.7x**

## Installation

```bash
pip install -e .
```

For LLM-enhanced analysis (recommended):
```bash
pip install -e ".[all]"
```

## Quick Start

```bash
# Check system status
ithildin status /path/to/engagements

# Regex-only analysis (no LLM needed)
ithildin analyze /path/to/engagements

# Hybrid analysis with local LLM (LM Studio)
ithildin analyze /path/to/engagements --hybrid

# Full analysis with Claude via Azure AI Foundry
ithildin analyze /path/to/engagements --claude

# Analyze a single engagement
ithildin engagement /path/to/engagement_folder

# Generate visualizations
ithildin visualize results.json /path/to/output
```

## Pipeline Architecture

```
Phase 1: PARSE          Phase 2: EXTRACT         Phase 3: LINK
Asciicast files    -->   Knowledge atoms    -->   Causal graph
  - Prompt detection       - 11 entity types       - discovered_by edges
  - ANSI stripping         - Consumed/produced      - consumed_by edges
  - Multi-session merge    - Phase classification   - enables edges

                    + LLM Enhancement (optional)
                    Claude Opus 4.6 per-engagement:
                      - Semantic entity extraction
                      - Success/failure detection
                      - Entity resolution (hostname <-> IP)
                      - Engagement narrative
```

## Graph Structure

**Vertices:**
- Command nodes (phase, timestamp, session, hostname, success/failure)
- Entity nodes (type, value, discovery time)

**Edges:**
- `discovered_by` (command -> entity): command first produced this entity
- `consumed_by` (entity -> command): command used this known entity as input
- `enables` (command -> command): causal dependency via shared entity

## Configuration

### Local LLM (LM Studio)

Start LM Studio with a model loaded (recommended: Qwen2.5-14B-Instruct). Ithildin connects to `localhost:1234` by default.

### Claude via Azure AI Foundry

Set environment variables:
```bash
export ITHILDIN_AZURE_ENDPOINT="https://your-endpoint.services.ai.azure.com/anthropic/v1/messages"
export ITHILDIN_AZURE_API_KEY="your-api-key"
```

## Modules

| Module | Purpose |
|--------|---------|
| `parser.py` | Asciicast v2 parsing, prompt detection, timeline merging |
| `entities.py` | Regex entity extraction, ATT&CK phase classification |
| `knowledge_graph.py` | Causal graph construction (regex-based) |
| `claude_knowledge_graph.py` | Causal graph construction (Claude-enhanced) |
| `llm_client.py` | LM Studio client with disk caching |
| `llm_extract.py` | LLM extraction prompts and parsing |
| `claude_client.py` | Azure AI Foundry Claude client with disk caching |
| `claude_extract.py` | Per-engagement Claude analysis |
| `hybrid_pipeline.py` | Regex + LLM hybrid pipeline |
| `analysis.py` | Aggregate metrics and cross-engagement analysis |
| `visualize.py` | Chart generation (matplotlib) |
| `insights_plots.py` | Novel insight visualizations |
| `spiral_viz.py` | Spiral kill chain diagram |
| `ithildin.py` | CLI entry point |

## Citation

If you use Ithildin in your research, please cite:

```bibtex
@inproceedings{kuzma2026ithildin,
  title={Causally-Aware Knowledge Graphs from Red Team Terminal Sessions:
         Modeling Operator Situational Awareness Through Observed Behavior},
  author={Kuzma, Bobby},
  year={2026}
}
```

## License

MIT

*Speak friend, and enter.*
