"""
Per-engagement Claude extraction.

Sends an entire engagement's command timeline in a single request,
leveraging Claude's large context window for holistic analysis.
"""

import json
import time
from typing import Optional
from dataclasses import dataclass, field

from ithildin.claude_client import ClaudeClient
from ithildin.parser import Engagement, CommandBlock, load_all_engagements
from ithildin.entities import Entity, EntityType

SYSTEM_PROMPT = """You are an expert cybersecurity analyst reviewing a complete red team engagement timeline reconstructed from terminal session recordings.

You will receive a numbered list of commands and their outputs from a penetration testing engagement. Multiple terminal sessions have been merged into a single wall-clock timeline.

Analyze the ENTIRE engagement and respond with a single JSON object:

{
  "commands": [
    {
      "id": 1,
      "command_clean": "the actual command, cleaned up",
      "phase": "reconnaissance|discovery|credential_access|lateral_movement|privilege_escalation|collection|command_and_control|shell_operation|file_operation",
      "tool": "primary tool name or null",
      "success": true or false,
      "entities_consumed": [{"type": "ip_address|hostname|domain|service|username|hash|network_range|share|url|file_path", "value": "..."}],
      "entities_produced": [{"type": "...", "value": "..."}]
    }
  ],
  "entity_resolution": [
    {
      "canonical": "best identifier for this object",
      "aliases": ["other names/IPs for the same thing"],
      "type": "host|domain|user|service",
      "evidence": "how you know these are the same"
    }
  ],
  "critical_path": [1, 5, 12, 23],
  "critical_path_narrative": "Step 1 discovered X which enabled step 5 to...",
  "engagement_summary": "2-3 sentence summary of what happened"
}

Rules:
- For each command, classify its tactical phase based on PURPOSE, not just tool name
- entities_consumed = entities the operator already knew and used as input
- entities_produced = NEW entities discovered in the output (not already known)
- Do NOT include tool names, script paths, or working directories as entities
- Only include routable/target IPs, not the attacker's own host
- entity_resolution: group entities referring to the same real-world object (e.g., an IP and its hostname found in SMB output)
- critical_path: list the command IDs forming the longest causal dependency chain
- success: did the command achieve its goal? Errors/timeouts/empty results = false
- Keep entity values concise — IPs, hostnames, domain names, usernames, not full sentences
"""

# Maximum chars per engagement to stay within context limits
MAX_ENGAGEMENT_CHARS = 500_000  # ~140K tokens, leaves room for system + response


def _format_engagement_for_llm(blocks: list[CommandBlock],
                                max_chars: int = MAX_ENGAGEMENT_CHARS) -> str:
    """Format an engagement's command blocks for the LLM prompt."""
    lines = []
    total_chars = 0

    for i, block in enumerate(blocks, 1):
        cmd_line = f"[{i}] SESSION={block.session_id[:8]} HOST={block.hostname or '?'} DIR={block.working_dir or '?'}"
        cmd_line += f"\n$ {block.command}"

        output = block.output or "(no output)"
        # Truncate per-command output but keep more than the per-command approach
        if len(output) > 5000:
            output = output[:5000] + "\n... (truncated)"

        entry = f"{cmd_line}\n{output}\n"

        if total_chars + len(entry) > max_chars:
            lines.append(f"\n[... {len(blocks) - i + 1} remaining commands truncated for context limit ...]")
            break

        lines.append(entry)
        total_chars += len(entry)

    return "\n".join(lines)


def _format_engagement_chunked(blocks: list[CommandBlock],
                                chunk_size: int = MAX_ENGAGEMENT_CHARS) -> list[tuple[str, list[int]]]:
    """Split large engagements into chunks that fit context. Returns [(text, [cmd_ids])]."""
    chunks = []
    current_lines = []
    current_chars = 0
    current_ids = []

    for i, block in enumerate(blocks, 1):
        cmd_line = f"[{i}] SESSION={block.session_id[:8]} HOST={block.hostname or '?'} DIR={block.working_dir or '?'}"
        cmd_line += f"\n$ {block.command}"
        output = block.output or "(no output)"
        if len(output) > 5000:
            output = output[:5000] + "\n... (truncated)"
        entry = f"{cmd_line}\n{output}\n"

        if current_chars + len(entry) > chunk_size and current_lines:
            chunks.append(("\n".join(current_lines), current_ids))
            current_lines = []
            current_chars = 0
            current_ids = []

        current_lines.append(entry)
        current_chars += len(entry)
        current_ids.append(i)

    if current_lines:
        chunks.append(("\n".join(current_lines), current_ids))

    return chunks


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


@dataclass
class EngagementAnalysis:
    """Full engagement analysis from Claude."""
    engagement_id: str
    commands: list[dict] = field(default_factory=list)
    entity_resolution: list[dict] = field(default_factory=list)
    critical_path: list[int] = field(default_factory=list)
    critical_path_narrative: str = ""
    engagement_summary: str = ""
    raw_response: Optional[dict] = None
    chunks_used: int = 1
    input_tokens: int = 0
    output_tokens: int = 0


def analyze_engagement(client: ClaudeClient, engagement: Engagement,
                        max_tokens: int = 16384) -> Optional[EngagementAnalysis]:
    """
    Analyze an entire engagement with Claude in one (or few) requests.
    """
    if not engagement._parsed:
        engagement.parse()

    blocks = engagement.timeline
    if not blocks:
        return None

    result = EngagementAnalysis(engagement_id=engagement.engagement_id)

    # Check if we need to chunk
    test_text = _format_engagement_for_llm(blocks)
    estimated_tokens = len(test_text) / 3.5

    if estimated_tokens <= 150_000:
        # Single request
        messages = [{"role": "user", "content": test_text}]
        data = client.message_json(SYSTEM_PROMPT, messages, max_tokens=max_tokens)
        if data is None:
            return None

        result.raw_response = data
        result.commands = data.get('commands', [])
        result.entity_resolution = data.get('entity_resolution', [])
        result.critical_path = data.get('critical_path', [])
        result.critical_path_narrative = data.get('critical_path_narrative', '')
        result.engagement_summary = data.get('engagement_summary', '')
        result.chunks_used = 1

    else:
        # Chunked — send each chunk separately, merge results
        chunks = _format_engagement_chunked(blocks)
        result.chunks_used = len(chunks)

        all_commands = []
        all_resolution = []

        for ci, (chunk_text, cmd_ids) in enumerate(chunks):
            print(f"    Chunk {ci+1}/{len(chunks)} ({len(cmd_ids)} commands)")
            chunk_prompt = f"This is part {ci+1} of {len(chunks)} of a large engagement.\n\n{chunk_text}"
            messages = [{"role": "user", "content": chunk_prompt}]
            data = client.message_json(SYSTEM_PROMPT, messages, max_tokens=max_tokens)
            if data:
                all_commands.extend(data.get('commands', []))
                all_resolution.extend(data.get('entity_resolution', []))
                if ci == len(chunks) - 1:
                    result.critical_path_narrative = data.get('critical_path_narrative', '')
                    result.engagement_summary = data.get('engagement_summary', '')
                    result.critical_path = data.get('critical_path', [])

        result.commands = all_commands
        result.entity_resolution = all_resolution

    result.input_tokens = client.input_tokens
    result.output_tokens = client.output_tokens

    return result


def save_engagement_analysis(analysis: EngagementAnalysis, output_dir: str):
    """Save analysis to JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{analysis.engagement_id}.json")
    with open(path, 'w') as f:
        json.dump({
            'engagement_id': analysis.engagement_id,
            'commands': analysis.commands,
            'entity_resolution': analysis.entity_resolution,
            'critical_path': analysis.critical_path,
            'critical_path_narrative': analysis.critical_path_narrative,
            'engagement_summary': analysis.engagement_summary,
            'chunks_used': analysis.chunks_used,
        }, f, indent=2)


import os


def run_claude_analysis(base_path: str, output_dir: str = None,
                         max_engagements: int = None,
                         model: str = "claude-opus-4-6"):
    """Run per-engagement Claude analysis across all engagements."""
    if output_dir is None:
        output_dir = os.path.join(base_path, 'claude_analysis')

    client = ClaudeClient(model=model)
    print(f"Model: {client.model}")
    print("Testing connectivity...")
    if not client.is_available():
        print("ERROR: Cannot connect to Azure AI Foundry")
        return

    print("Connected!\n")

    engagements = load_all_engagements(base_path)
    if max_engagements:
        engagements = engagements[:max_engagements]

    # Sort by size (smallest first for testing)
    for eng in engagements:
        eng.parse()
    engagements.sort(key=lambda e: len(e.timeline))

    n = len(engagements)
    print(f"Processing {n} engagements (smallest first)...\n")

    t0 = time.time()
    success = 0
    failed = 0

    for i, eng in enumerate(engagements):
        elapsed = time.time() - t0
        est_tokens = sum(len(b.command) + min(len(b.output or ''), 5000) for b in eng.timeline) / 3.5
        print(f"[{i+1}/{n}] {eng.engagement_id[:16]} "
              f"({len(eng.timeline)} cmds, ~{est_tokens/1000:.0f}K tok, {elapsed:.0f}s elapsed)")

        # Check if already analyzed
        result_path = os.path.join(output_dir, f"{eng.engagement_id}.json")
        if os.path.exists(result_path):
            print(f"  -> cached, skipping")
            success += 1
            continue

        try:
            analysis = analyze_engagement(client, eng)
            if analysis and (analysis.commands or analysis.engagement_summary):
                save_engagement_analysis(analysis, output_dir)
                n_cmds = len(analysis.commands)
                n_res = len(analysis.entity_resolution)
                print(f"  -> {n_cmds} commands analyzed, {n_res} entity groups, "
                      f"{analysis.chunks_used} chunk(s)")
                if analysis.engagement_summary:
                    print(f"  Summary: {analysis.engagement_summary[:120]}")
                success += 1
            else:
                print(f"  -> FAILED (no data returned)")
                failed += 1
        except Exception as e:
            print(f"  -> ERROR: {type(e).__name__}: {e}")
            failed += 1

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s")
    print(f"Success: {success}, Failed: {failed}")
    print(f"Stats: {json.dumps(client.stats(), indent=2)}")


if __name__ == '__main__':
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else '/Users/bobbykuzma/session-research'
    max_eng = int(sys.argv[2]) if len(sys.argv) > 2 else 3

    run_claude_analysis(base, max_engagements=max_eng)
