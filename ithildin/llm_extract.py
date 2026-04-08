"""
LLM-enhanced extraction module.

Uses a local LLM (via LM Studio) for:
1. Command parsing and cleanup
2. Phase classification (replaces hardcoded tool lists)
3. Entity extraction with semantic understanding
4. Success/failure detection
5. Entity resolution hints (IP <-> hostname mappings)
"""

import json
from dataclasses import dataclass, field
from typing import Optional

from ithildin.llm_client import LLMClient
from ithildin.entities import Entity, EntityType, Extraction


# System prompt — sets the LLM's role and output format
SYSTEM_PROMPT = """You are a cybersecurity analyst reviewing red team terminal session data.
You will be given a command and its terminal output from a penetration test.
Analyze the command and respond ONLY with valid JSON matching the schema below.
Do not include any text outside the JSON object.

JSON Schema:
{
  "command_clean": "the actual command (cleaned up, no prompt fragments)",
  "phase": "one of: reconnaissance, discovery, credential_access, lateral_movement, privilege_escalation, collection, command_and_control, shell_operation, file_operation",
  "tool": "primary tool name or null",
  "success": true/false,
  "success_reason": "brief explanation",
  "entities_consumed": [
    {"type": "ip_address|hostname|domain|service|username|hash|network_range|share|url|file_path", "value": "..."}
  ],
  "entities_produced": [
    {"type": "ip_address|hostname|domain|service|username|hash|network_range|share|url|file_path", "value": "..."}
  ],
  "entity_links": [
    {"entity_a": "value", "entity_b": "value", "relationship": "same_host|resolves_to|member_of|has_service"}
  ],
  "notes": "brief tactical summary of what this command accomplished"
}

Rules:
- entities_consumed: entities the operator already knew and used as INPUT to the command
- entities_produced: NEW entities discovered in the OUTPUT that were not in the command
- Do not include tool names, file paths of scripts, or working directories as entities
- For IPs, only include routable/target IPs, not the attacker's own IP
- For entity_links, note relationships you observe (e.g., nslookup showing IP resolves to hostname)
- phase should reflect the tactical PURPOSE, not just the tool name
- success: did the command achieve its apparent goal? Errors, timeouts, and empty results = false
"""


USER_TEMPLATE = """Command: {command}

Output (first 3000 chars):
{output}"""


@dataclass
class LLMExtractionResult:
    """Result from LLM analysis of a command block."""
    command_clean: str = ""
    phase: str = "other"
    tool: Optional[str] = None
    success: bool = True
    success_reason: str = ""
    entities_consumed: list[Entity] = field(default_factory=list)
    entities_produced: list[Entity] = field(default_factory=list)
    entity_links: list[dict] = field(default_factory=list)
    notes: str = ""
    raw_response: Optional[dict] = None
    from_llm: bool = True

    @property
    def extraction(self) -> Extraction:
        """Convert to the standard Extraction format for compatibility."""
        ext = Extraction()
        ext.command_entities = set(self.entities_consumed)
        ext.output_entities = set(self.entities_produced) | set(self.entities_consumed)
        return ext


_ENTITY_TYPE_MAP = {
    'ip_address': EntityType.IP_ADDRESS,
    'ip': EntityType.IP_ADDRESS,
    'hostname': EntityType.HOSTNAME,
    'domain': EntityType.DOMAIN,
    'service': EntityType.SERVICE,
    'username': EntityType.USERNAME,
    'user': EntityType.USERNAME,
    'credential': EntityType.CREDENTIAL,
    'hash': EntityType.HASH,
    'network_range': EntityType.NETWORK_RANGE,
    'cidr': EntityType.NETWORK_RANGE,
    'share': EntityType.SHARE,
    'url': EntityType.URL,
    'file_path': EntityType.FILE_PATH,
    'filepath': EntityType.FILE_PATH,
}


def _parse_entity(raw: dict) -> Optional[Entity]:
    """Parse a raw entity dict from LLM output into an Entity."""
    etype_str = raw.get('type', '').lower().strip()
    value = raw.get('value', '').strip()
    if not value or not etype_str:
        return None
    etype = _ENTITY_TYPE_MAP.get(etype_str)
    if etype is None:
        return None
    return Entity(etype, value)


def _parse_llm_result(data) -> LLMExtractionResult:
    """Parse raw LLM JSON response into a structured result."""
    result = LLMExtractionResult()

    # Handle cases where LLM returns a list instead of dict
    if isinstance(data, list):
        if len(data) > 0 and isinstance(data[0], dict):
            data = data[0]
        else:
            return result
    if not isinstance(data, dict):
        return result

    result.raw_response = data
    result.command_clean = data.get('command_clean', '')
    result.phase = data.get('phase', 'other')
    result.tool = data.get('tool')
    result.success = data.get('success', True)
    result.success_reason = data.get('success_reason', '')
    result.notes = data.get('notes', '')

    for raw in data.get('entities_consumed', []):
        ent = _parse_entity(raw)
        if ent:
            result.entities_consumed.append(ent)

    for raw in data.get('entities_produced', []):
        ent = _parse_entity(raw)
        if ent:
            result.entities_produced.append(ent)

    result.entity_links = data.get('entity_links', [])

    return result


class LLMExtractor:
    """
    LLM-enhanced entity and phase extractor.

    Sends command+output blocks to the local LLM for analysis.
    Results are cached to disk via the LLMClient.
    """

    def __init__(self, client: LLMClient = None):
        self.client = client or LLMClient()
        self._available = None

    @property
    def available(self) -> bool:
        if self._available is None:
            self._available = self.client.is_available()
        return self._available

    def extract(self, command: str, output: str) -> Optional[LLMExtractionResult]:
        """
        Analyze a command block with the LLM.

        Args:
            command: The command text
            output: The command's terminal output

        Returns:
            LLMExtractionResult or None if LLM is unavailable/fails
        """
        if not self.available:
            return None

        # Truncate output to fit context window
        output_truncated = output[:3000] if output else "(no output)"

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(
                command=command[:500],
                output=output_truncated,
            )},
        ]

        data = self.client.chat_json(messages)
        if data is None:
            return None

        return _parse_llm_result(data)

    def extract_batch(self, blocks: list[tuple[str, str]],
                      progress_every: int = 50) -> list[Optional[LLMExtractionResult]]:
        """
        Extract from multiple command blocks.

        Args:
            blocks: List of (command, output) tuples
            progress_every: Print progress every N blocks

        Returns:
            List of results (None for failures)
        """
        results = []
        for i, (cmd, output) in enumerate(blocks):
            result = self.extract(cmd, output)
            results.append(result)
            if progress_every and (i + 1) % progress_every == 0:
                stats = self.client.stats()
                print(f"  Processed {i+1}/{len(blocks)} "
                      f"(cache hit rate: {stats['cache_hit_rate']:.0%}, "
                      f"errors: {stats['errors']})")
        return results

    def stats(self) -> dict:
        return self.client.stats()


# Batch analysis prompt for entity resolution across a session
RESOLUTION_SYSTEM_PROMPT = """You are a cybersecurity analyst. Given a list of entities discovered during a penetration test engagement, identify entities that refer to the same real-world object.

Respond ONLY with valid JSON:
{
  "groups": [
    {
      "canonical": "the best/most complete identifier",
      "members": ["entity1", "entity2", ...],
      "type": "host|domain|user|service",
      "evidence": "brief explanation"
    }
  ]
}

Only group entities you are confident refer to the same thing.
"""


def resolve_entities(client: LLMClient, entities: list[Entity]) -> list[dict]:
    """
    Use the LLM to identify entities that refer to the same object.

    Groups IPs with their hostnames, short names with FQDNs, etc.
    Processes in chunks to fit context window.
    """
    if not client.is_available():
        return []

    # Group entities by type for more focused resolution
    by_type = {}
    for e in entities:
        by_type.setdefault(e.entity_type, []).append(e.value)

    # Build a summary for the LLM
    entity_summary = []
    for etype in [EntityType.IP_ADDRESS, EntityType.HOSTNAME, EntityType.DOMAIN]:
        values = by_type.get(etype, [])
        if values:
            # Limit to avoid huge prompts
            sample = values[:100]
            entity_summary.append(f"{etype.value}: {', '.join(sample)}")

    if not entity_summary:
        return []

    messages = [
        {"role": "system", "content": RESOLUTION_SYSTEM_PROMPT},
        {"role": "user", "content": "Entities:\n" + "\n".join(entity_summary)},
    ]

    data = client.chat_json(messages, max_tokens=4096)
    if data is None:
        return []

    return data.get('groups', [])


if __name__ == '__main__':
    client = LLMClient()
    extractor = LLMExtractor(client)

    if not extractor.available:
        print("LM Studio is not available.")
        print("Start LM Studio and load a model (recommended: Qwen2.5-14B-Instruct)")
        print(f"Expected at: {client.base_url}")
        exit(1)

    print(f"LLM available: {client.model}")

    # Test with a sample command
    test_cmd = "netexec smb 10.100.2.0/24 --shares -u 'jsmith' -p 'Password123'"
    test_output = """SMB         10.100.2.10     445    DC01             [*] Windows Server 2019 Build 17763 x64 (name:DC01) (domain:corp.local) (signing:True) (SMBv1:False)
SMB         10.100.2.10     445    DC01             [+] corp.local\\jsmith:Password123
SMB         10.100.2.10     445    DC01             [*] Enumerated shares
SMB         10.100.2.10     445    DC01             Share           Permissions     Remark
SMB         10.100.2.10     445    DC01             -----           -----------     ------
SMB         10.100.2.10     445    DC01             ADMIN$                          Remote Admin
SMB         10.100.2.10     445    DC01             C$                              Default share
SMB         10.100.2.10     445    DC01             NETLOGON        READ            Logon server share
SMB         10.100.2.10     445    DC01             SYSVOL          READ            Logon server share
SMB         10.100.2.11     445    FS01             [*] Windows Server 2016 Build 14393 x64 (name:FS01) (domain:corp.local)
SMB         10.100.2.11     445    FS01             [+] corp.local\\jsmith:Password123
SMB         10.100.2.11     445    FS01             Share           Permissions     Remark
SMB         10.100.2.11     445    FS01             SharedDocs      READ,WRITE      Company documents"""

    result = extractor.extract(test_cmd, test_output)
    if result:
        print(f"\nPhase: {result.phase}")
        print(f"Tool: {result.tool}")
        print(f"Success: {result.success}")
        print(f"Consumed: {[(e.entity_type.value, e.value) for e in result.entities_consumed]}")
        print(f"Produced: {[(e.entity_type.value, e.value) for e in result.entities_produced]}")
        print(f"Links: {result.entity_links}")
        print(f"Notes: {result.notes}")
    print(f"\nStats: {extractor.stats()}")
