"""
Entity extraction from terminal session output.

Identifies knowledge atoms: IPs, hostnames, ports, credentials,
file paths, tools, services, and domains from command + output text.
"""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class EntityType(Enum):
    IP_ADDRESS = "ip_address"
    HOSTNAME = "hostname"
    DOMAIN = "domain"
    PORT = "port"
    SERVICE = "service"
    CREDENTIAL = "credential"
    USERNAME = "username"
    FILE_PATH = "file_path"
    TOOL = "tool"
    NETWORK_RANGE = "network_range"
    SHARE = "share"
    HASH = "hash"
    URL = "url"


@dataclass(frozen=True)
class Entity:
    """A single knowledge atom extracted from a session."""
    entity_type: EntityType
    value: str
    context: str = ""  # surrounding text that helps explain the entity

    def __hash__(self):
        return hash((self.entity_type, self.value))

    def __eq__(self, other):
        return (isinstance(other, Entity)
                and self.entity_type == other.entity_type
                and self.value == other.value)


@dataclass
class Extraction:
    """Entities extracted from a single command block."""
    command_entities: set[Entity] = field(default_factory=set)
    output_entities: set[Entity] = field(default_factory=set)

    @property
    def all_entities(self) -> set[Entity]:
        return self.command_entities | self.output_entities

    @property
    def consumed(self) -> set[Entity]:
        """Entities that appear in the command (were used/consumed)."""
        return self.command_entities

    @property
    def produced(self) -> set[Entity]:
        """Entities that appear in output but not command (were discovered)."""
        return self.output_entities - self.command_entities


# --- Regex patterns ---

_IP_RE = re.compile(r'\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b')
_CIDR_RE = re.compile(r'\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}/\d{1,2})\b')
_PORT_RE = re.compile(r'\b(?:port\s+)?(\d{1,5})(?:/(?:tcp|udp))?\b', re.IGNORECASE)
_COMMON_PORTS = {21, 22, 23, 25, 53, 80, 88, 110, 111, 123, 135, 137, 139, 143,
                 161, 389, 443, 445, 464, 465, 587, 593, 636, 993, 995, 1433,
                 1521, 2049, 3268, 3269, 3306, 3389, 5432, 5900, 5985, 5986,
                 8080, 8443, 8888, 9389}

# Domain/hostname patterns
_DOMAIN_RE = re.compile(r'\b([\w-]+\.(?:local|internal|corp|lan|ad|domain|net|com|org|io))\b', re.IGNORECASE)
_HOSTNAME_RE = re.compile(r'\b([A-Z][A-Z0-9-]{2,14}(?:\$)?)\b')  # NetBIOS-style

# Credential patterns
_HASH_RE = re.compile(r'\b([a-fA-F0-9]{32}(?::[a-fA-F0-9]{32})?)\b')  # NTLM hash
_USERPASS_RE = re.compile(r'(?:user(?:name)?|login)\s*[:=]\s*(\S+)', re.IGNORECASE)
_DOMAIN_USER_RE = re.compile(r'\b([\w.-]+\\[\w.-]+)\b')  # DOMAIN\user

# UNC paths and shares
_SHARE_RE = re.compile(r'\\\\([\w.-]+)\\([\w$]+)', re.IGNORECASE)
_URL_RE = re.compile(r'(https?://[\w.-]+(?::\d+)?(?:/[\w./-]*)?)', re.IGNORECASE)

# File paths (Unix)
_FILEPATH_RE = re.compile(r'(/(?:home|tmp|var|etc|opt|usr|root|h)/[\w./-]+)')

# Known pentesting tools
_KNOWN_TOOLS = {
    # Credential access / relaying
    'responder', 'ntlmrelayx.py', 'ntlmrelayx', 'impacket-ntlmrelayx',
    'hashcat', 'john', 'mimikatz', 'rubeus', 'certipy', 'certipy-ad',
    'secretsdump.py', 'secretsdump', 'impacket-secretsdump',
    'GetNPUsers.py', 'GetUserSPNs.py', 'getTGT.py', 'getST.py',
    'targetedKerberoast.py', 'lsassy', 'masky', 'donpapi',
    'petitpotam.py', 'petitpotam', 'coercer', 'printerbug.py',
    'mitm6', 'krbrelayx.py',
    # Discovery / enumeration
    'netexec', 'nxc', 'crackmapexec', 'cme',
    'masscan', 'nmap', 'nslookup', 'dig', 'host',
    'bloodhound', 'sharphound', 'bloodhound-python',
    'enum4linux', 'enum4linux-ng', 'ldapsearch', 'windapsearch',
    'adidnsdump', 'dnstool.py', 'eyewitness', 'kerbrute',
    'nltest', 'sccmhunter.py', 'sccmhunter',
    'trufflehog', 'snaffler',
    # Lateral movement / execution
    'psexec.py', 'wmiexec.py', 'smbexec.py', 'atexec.py', 'dcomexec.py',
    'impacket-psexec', 'impacket-wmiexec', 'impacket-smbexec',
    'evil-winrm', 'ssh', 'rdp', 'xfreerdp', 'rdesktop',
    'smbclient', 'rpcclient', 'impacket-smbclient',
    # Privilege escalation / AD abuse
    'bloodyad', 'dacledit.py', 'owneredit.py', 'addcomputer.py',
    'renameMachine.py', 'findDelegation.py', 'zerologon', 'slinky',
    'impacket', 'pachine.py', 'noPac.py',
    # Collection / spidering
    'manspider', 'spider',
    # C2 / tunneling
    'proxychains', 'proxychains4', 'chisel', 'ligolo', 'ligolo-ng',
    'socks', 'socat', 'ssh',
    # General tools used offensively
    'curl', 'wget', 'python3', 'python',
    'powershell', 'cmd', 'net', 'klist', 'kinit',
    'crackhound',
    # Impacket family (generic prefix)
    'impacket-getTGT', 'impacket-getST',
    'impacket-GetNPUsers', 'impacket-GetUserSPNs',
}

# SMB/service status patterns
_SMB_STATUS_RE = re.compile(
    r'SMB\s+(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\s+(\d+)\s+([\w-]+)\s+(.*?)(?:\n|$)',
    re.IGNORECASE
)

# Service patterns from nmap/masscan
_SERVICE_RE = re.compile(
    r'(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\s.*?(\d+)/(?:open|tcp|udp)\s+(\S+)',
    re.IGNORECASE
)


def _validate_ip(ip: str) -> bool:
    """Check if an IP address is valid and not trivially uninteresting."""
    parts = ip.split('.')
    if len(parts) != 4:
        return False
    try:
        octets = [int(p) for p in parts]
    except ValueError:
        return False
    if any(o < 0 or o > 255 for o in octets):
        return False
    # Skip broadcast, loopback, all-zeros
    if ip in ('0.0.0.0', '255.255.255.255', '127.0.0.1'):
        return False
    return True


def extract_tool(command: str) -> Optional[str]:
    """Extract the primary tool name from a command string."""
    # Get first token
    parts = command.strip().split()
    if not parts:
        return None

    cmd = parts[0]
    # Handle sudo, proxychains wrappers
    if cmd in ('sudo', 'proxychains', 'proxychains4', 'time', 'nohup'):
        cmd = parts[1] if len(parts) > 1 else None
    if cmd is None:
        return None

    # Normalize: strip path
    cmd = cmd.split('/')[-1]

    if cmd.lower() in _KNOWN_TOOLS or cmd in _KNOWN_TOOLS:
        return cmd
    return cmd  # return anyway, we track all tools


def extract_entities(command: str, output: str) -> Extraction:
    """
    Extract all entities from a command and its output.

    Returns an Extraction with entities separated into those that appear
    in the command (consumed) vs those in the output (produced/discovered).
    """
    extraction = Extraction()

    # --- Command entities (consumed knowledge) ---
    _extract_from_text(command, extraction.command_entities, is_command=True)

    # --- Output entities (produced knowledge) ---
    _extract_from_text(output, extraction.output_entities, is_command=False)

    return extraction


def _extract_from_text(text: str, entities: set[Entity], is_command: bool = False):
    """Extract entities from a text block into the given set."""
    if not text:
        return

    # IPs
    for m in _CIDR_RE.finditer(text):
        entities.add(Entity(EntityType.NETWORK_RANGE, m.group(1)))
    for m in _IP_RE.finditer(text):
        ip = m.group(1)
        if _validate_ip(ip):
            entities.add(Entity(EntityType.IP_ADDRESS, ip))

    # Domains
    for m in _DOMAIN_RE.finditer(text):
        entities.add(Entity(EntityType.DOMAIN, m.group(1).lower()))

    # UNC shares
    for m in _SHARE_RE.finditer(text):
        host, share = m.group(1), m.group(2)
        entities.add(Entity(EntityType.SHARE, f"\\\\{host}\\{share}"))
        entities.add(Entity(EntityType.HOSTNAME, host.upper()))

    # DOMAIN\user
    for m in _DOMAIN_USER_RE.finditer(text):
        val = m.group(1)
        if '\\' in val:
            entities.add(Entity(EntityType.USERNAME, val))

    # URLs
    for m in _URL_RE.finditer(text):
        entities.add(Entity(EntityType.URL, m.group(1)))

    # File paths
    for m in _FILEPATH_RE.finditer(text):
        entities.add(Entity(EntityType.FILE_PATH, m.group(1)))

    # Hashes (only in output - discovered credentials)
    if not is_command:
        for m in _HASH_RE.finditer(text):
            val = m.group(1)
            if len(val) >= 32:  # at least one NTLM hash
                entities.add(Entity(EntityType.HASH, val))

    # SMB/service output
    for m in _SMB_STATUS_RE.finditer(text):
        ip, port, hostname = m.group(1), m.group(2), m.group(3)
        if _validate_ip(ip):
            entities.add(Entity(EntityType.IP_ADDRESS, ip))
            entities.add(Entity(EntityType.HOSTNAME, hostname.upper()))
            entities.add(Entity(EntityType.SERVICE, f"{ip}:{port}"))

    # Service patterns
    for m in _SERVICE_RE.finditer(text):
        ip, port, service = m.group(1), m.group(2), m.group(3)
        if _validate_ip(ip):
            entities.add(Entity(EntityType.SERVICE, f"{ip}:{port}/{service}"))

    # Tool detection (command only)
    if is_command:
        tool = extract_tool(text)
        if tool:
            entities.add(Entity(EntityType.TOOL, tool))


def classify_command(command: str) -> str:
    """
    Classify a command into a high-level operational phase.
    Loosely maps to MITRE ATT&CK tactics.
    """
    cmd_lower = command.lower()
    tool = (extract_tool(command) or '').lower()

    # Reconnaissance
    recon_tools = {'nslookup', 'dig', 'host', 'nmap', 'masscan',
                   'enum4linux', 'enum4linux-ng',
                   'ldapsearch', 'windapsearch', 'adidnsdump', 'dnstool.py',
                   'nltest', 'bloodhound', 'sharphound', 'bloodhound-python',
                   'eyewitness', 'kerbrute',
                   'sccmhunter.py', 'sccmhunter', 'trufflehog', 'snaffler'}
    if tool in recon_tools:
        return 'reconnaissance'

    # Credential access
    cred_tools = {'responder', 'ntlmrelayx.py', 'ntlmrelayx', 'impacket-ntlmrelayx',
                  'hashcat', 'john', 'mimikatz',
                  'secretsdump.py', 'secretsdump', 'impacket-secretsdump',
                  'GetNPUsers.py', 'GetUserSPNs.py',
                  'impacket-GetNPUsers', 'impacket-GetUserSPNs',
                  'lsassy', 'masky', 'donpapi',
                  'targetedKerberoast.py', 'getTGT.py', 'getST.py',
                  'impacket-getTGT', 'impacket-getST',
                  'rubeus', 'petitpotam.py', 'petitpotam', 'coercer',
                  'printerbug.py', 'certipy', 'certipy-ad',
                  'mitm6', 'krbrelayx.py'}
    if tool in cred_tools:
        return 'credential_access'

    # Lateral movement
    lateral_tools = {'psexec.py', 'wmiexec.py', 'smbexec.py', 'atexec.py',
                     'dcomexec.py',
                     'impacket-psexec', 'impacket-wmiexec', 'impacket-smbexec',
                     'evil-winrm', 'ssh', 'xfreerdp',
                     'rdesktop', 'smbclient', 'rpcclient', 'impacket-smbclient'}
    if tool in lateral_tools:
        return 'lateral_movement'

    # Discovery/enumeration
    if tool in ('netexec', 'nxc', 'crackmapexec', 'cme'):
        return 'discovery'

    # Collection
    if tool in ('manspider', 'spider') or 'spider' in cmd_lower:
        return 'collection'

    # Privilege escalation
    if tool in ('bloodyad', 'dacledit.py', 'owneredit.py', 'addcomputer.py',
                'renameMachine.py', 'findDelegation.py', 'zerologon',
                'pachine.py', 'noPac.py', 'slinky'):
        return 'privilege_escalation'

    # Tunneling/C2
    if tool in ('chisel', 'ligolo', 'ligolo-ng', 'proxychains', 'proxychains4',
                'socks', 'socat'):
        return 'command_and_control'

    # File operations
    if any(cmd_lower.startswith(c) for c in ('cat ', 'less ', 'head ', 'tail ',
                                              'vi ', 'vim ', 'nano ', 'grep ')):
        return 'file_operation'

    # Shell operations
    if any(cmd_lower.startswith(c) for c in ('cd ', 'ls ', 'mkdir ', 'cp ',
                                              'mv ', 'rm ', 'clear', 'fish',
                                              'pwd', 'echo ', 'export ')):
        return 'shell_operation'

    return 'other'


if __name__ == '__main__':
    # Quick test
    from ithildin.parser import load_all_engagements

    engagements = load_all_engagements('/Users/bobbykuzma/session-research')
    eng = engagements[2]  # pick one with more data
    eng.parse()

    print(f"Engagement: {eng.engagement_id}")
    print(f"Commands: {len(eng.command_blocks)}")
    print()

    all_entities = set()
    for block in eng.timeline:
        ext = extract_entities(block.command, block.output)
        phase = classify_command(block.command)
        if ext.produced:
            print(f"[{phase}] {block.command[:60]}")
            print(f"  Consumed: {[f'{e.entity_type.value}:{e.value}' for e in ext.consumed][:5]}")
            print(f"  Produced: {[f'{e.entity_type.value}:{e.value}' for e in ext.produced][:5]}")
            print()
        all_entities |= ext.all_entities

    print(f"\nTotal unique entities: {len(all_entities)}")
    by_type = {}
    for e in all_entities:
        by_type.setdefault(e.entity_type.value, []).append(e.value)
    for t, vals in sorted(by_type.items()):
        print(f"  {t}: {len(vals)} (e.g., {vals[:3]})")
