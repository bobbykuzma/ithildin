"""
Asciicast v2 parser and timeline merger.

Parses .cast files, extracts commands and output blocks, and merges
multiple concurrent sessions into a unified wall-clock timeline per engagement.
"""

import json
import re
import glob
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass
class CastHeader:
    version: int
    width: int
    height: int
    timestamp: int  # unix epoch
    shell: str
    term: str
    file_path: str

    @property
    def start_time(self) -> datetime:
        return datetime.fromtimestamp(self.timestamp, tz=timezone.utc)


@dataclass
class Event:
    offset: float        # seconds from session start
    event_type: str      # 'i' (input) or 'o' (output)
    data: str
    session_id: str      # cast file identifier
    wall_time: float     # absolute unix timestamp (header.timestamp + offset)


@dataclass
class CommandBlock:
    """A single command and its output, anchored in time."""
    command: str
    output: str
    session_id: str
    wall_start: float       # when the command was entered
    wall_end: float         # when the output finished
    working_dir: Optional[str] = None
    hostname: Optional[str] = None

    @property
    def start_dt(self) -> datetime:
        return datetime.fromtimestamp(self.wall_start, tz=timezone.utc)

    @property
    def duration(self) -> float:
        return self.wall_end - self.wall_start


# ANSI escape stripping
_ANSI_RE = re.compile(
    r'(\x1b\[[^a-zA-Z]*[a-zA-Z]'     # CSI sequences
    r'|\x1b\][^\x07]*\x07'             # OSC sequences
    r'|\x1b[=>]'                        # keypad mode
    r'|\x1b\[\?[0-9;]*[a-zA-Z]'        # DEC private modes
    r'|\x1b\[>[0-9;]*[a-zA-Z]'         # DEC private modes
    r'|\x1b\[=[0-9;]*[a-zA-Z]'         # screen modes
    r'|\x0f'                            # SI
    r'|\x1b[^[\]()][^\x1b]?'           # other 2-byte escapes
    r')'
)

# Fish/bash prompt pattern: user@host path# or path$
_PROMPT_RE = re.compile(
    r'(?:^|\n|\r)'
    r'(?:(\w+)@([\w.-]+)\s+)?'       # optional user@host
    r'([^\n\r#$]*?)'                   # path/context
    r'[#$]\s+'                          # prompt char
)

# Broader prompt: captures the command after the prompt
_PROMPT_CMD_RE = re.compile(
    r'(\w+@[\w.-]+)\s+([^\n\r#$]*?)[#$]\s+(.+?)(?:\r|\n|$)'
)


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from terminal output."""
    return _ANSI_RE.sub('', text)


def parse_cast_header(filepath: str) -> CastHeader:
    """Parse just the header from an asciicast file (fast)."""
    with open(filepath, encoding='utf-8-sig') as f:
        raw_header = json.loads(f.readline())
    return CastHeader(
        version=raw_header.get('version', 2),
        width=raw_header.get('width', 80),
        height=raw_header.get('height', 24),
        timestamp=raw_header.get('timestamp', 0),
        shell=raw_header.get('env', {}).get('SHELL', ''),
        term=raw_header.get('env', {}).get('TERM', ''),
        file_path=filepath,
    )


def parse_cast_file(filepath: str) -> tuple[CastHeader, list[Event]]:
    """Parse a single asciicast v2 file into header + events."""
    session_id = os.path.splitext(os.path.basename(filepath))[0]

    with open(filepath, encoding='utf-8-sig') as f:
        raw_header = json.loads(f.readline())
        header = CastHeader(
            version=raw_header.get('version', 2),
            width=raw_header.get('width', 80),
            height=raw_header.get('height', 24),
            timestamp=raw_header.get('timestamp', 0),
            shell=raw_header.get('env', {}).get('SHELL', ''),
            term=raw_header.get('env', {}).get('TERM', ''),
            file_path=filepath,
        )

        events = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
                events.append(Event(
                    offset=ev[0],
                    event_type=ev[1],
                    data=ev[2],
                    session_id=session_id,
                    wall_time=header.timestamp + ev[0],
                ))
            except (json.JSONDecodeError, IndexError):
                continue

    return header, events


def parse_cast_file_fast(filepath: str) -> tuple[CastHeader, list[tuple]]:
    """
    Fast parser that returns lightweight tuples instead of Event objects.
    Returns (header, [(wall_time, event_type, data), ...])
    """
    session_id = os.path.splitext(os.path.basename(filepath))[0]

    with open(filepath, encoding='utf-8-sig') as f:
        raw_header = json.loads(f.readline())
        header = CastHeader(
            version=raw_header.get('version', 2),
            width=raw_header.get('width', 80),
            height=raw_header.get('height', 24),
            timestamp=raw_header.get('timestamp', 0),
            shell=raw_header.get('env', {}).get('SHELL', ''),
            term=raw_header.get('env', {}).get('TERM', ''),
            file_path=filepath,
        )

        ts = header.timestamp
        events = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
                events.append((ts + ev[0], ev[1], ev[2]))
            except (json.JSONDecodeError, IndexError):
                continue

    return header, events, session_id


def extract_commands_from_output(header: CastHeader, events: list[Event]) -> list[CommandBlock]:
    """
    Extract command blocks by detecting shell prompts in terminal output.

    Strategy: reconstruct the output stream, find prompt patterns,
    and split into command + output pairs.
    """
    session_id = events[0].session_id if events else ''

    # Build timestamped output chunks
    output_events = [(e.wall_time, e.data) for e in events if e.event_type == 'o']
    if not output_events:
        return []

    # Reconstruct full output with position-to-time mapping
    full_output = ''
    pos_to_time = []  # (start_pos, end_pos, wall_time)
    for wall_time, data in output_events:
        start = len(full_output)
        full_output += data
        pos_to_time.append((start, len(full_output), wall_time))

    clean = strip_ansi(full_output)

    # Map position in clean text back to approximate wall time
    # (simplified: build a clean-pos to wall-time mapping)
    # We do this by stripping ANSI from each chunk and tracking positions
    clean_chunks = []
    clean_pos = 0
    chunk_times = []  # (clean_start, clean_end, wall_time)
    for wall_time, data in output_events:
        stripped = strip_ansi(data)
        start = clean_pos
        clean_pos += len(stripped)
        chunk_times.append((start, clean_pos, wall_time))

    def pos_to_walltime(pos: int) -> float:
        """Map a position in the clean text to approximate wall time."""
        for start, end, wt in chunk_times:
            if start <= pos < end:
                return wt
        # Fallback: return last known time
        return chunk_times[-1][2] if chunk_times else header.timestamp

    # Find commands via prompt detection
    commands = []
    for m in _PROMPT_CMD_RE.finditer(clean):
        user_host = m.group(1)
        path = m.group(2).strip()
        cmd = m.group(3).strip()

        # Skip empty or control-only commands
        if not cmd or len(cmd) < 2:
            continue
        # Skip if it looks like just prompt redraw noise
        if cmd.startswith('\x1b') or cmd.startswith('['):
            continue

        hostname = user_host.split('@')[1] if '@' in user_host else None
        wall_time = pos_to_walltime(m.start())

        commands.append({
            'command': cmd,
            'pos': m.end(),
            'wall_time': wall_time,
            'hostname': hostname,
            'working_dir': path,
        })

    # Now pair each command with its output (text until next prompt)
    blocks = []
    for i, cmd_info in enumerate(commands):
        out_start = cmd_info['pos']
        out_end = commands[i + 1]['pos'] - len(commands[i + 1]['command']) - 5 if i + 1 < len(commands) else len(clean)
        out_end = max(out_start, out_end)

        output_text = clean[out_start:out_end].strip()

        # Determine wall_end from the output region
        wall_end = pos_to_walltime(min(out_end, len(clean) - 1))

        blocks.append(CommandBlock(
            command=cmd_info['command'],
            output=output_text,
            session_id=session_id,
            wall_start=cmd_info['wall_time'],
            wall_end=wall_end,
            working_dir=cmd_info['working_dir'],
            hostname=cmd_info['hostname'],
        ))

    return blocks


def extract_commands_fast(header: CastHeader, raw_events: list[tuple], session_id: str) -> list[CommandBlock]:
    """
    Fast command extraction from raw tuple events (wall_time, type, data).
    Skips Event object creation entirely.
    """
    output_events = [(wt, d) for wt, t, d in raw_events if t == 'o']
    if not output_events:
        return []

    # Build clean text with position-to-time mapping
    clean_parts = []
    chunk_times = []
    clean_pos = 0
    for wall_time, data in output_events:
        stripped = strip_ansi(data)
        start = clean_pos
        clean_pos += len(stripped)
        clean_parts.append(stripped)
        chunk_times.append((start, clean_pos, wall_time))

    clean = ''.join(clean_parts)
    if not clean:
        return []

    def pos_to_walltime(pos: int) -> float:
        # Binary search for efficiency on large files
        lo, hi = 0, len(chunk_times) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            start, end, wt = chunk_times[mid]
            if pos < start:
                hi = mid - 1
            elif pos >= end:
                lo = mid + 1
            else:
                return wt
        return chunk_times[-1][2] if chunk_times else header.timestamp

    commands = []
    for m in _PROMPT_CMD_RE.finditer(clean):
        user_host = m.group(1)
        path = m.group(2).strip()
        cmd = m.group(3).strip()
        if not cmd or len(cmd) < 2:
            continue
        # Skip control sequences and escape noise
        if cmd.startswith('\x1b') or cmd.startswith('['):
            continue
        # Skip prompt-fragment false positives: "root@redremote-XXXXX ..."
        # These are prompt redraws captured as commands
        if re.match(r'^root@[\w.-]+\s+/', cmd):
            continue
        # Skip bare paths, escape fragments, numeric-only
        if re.match(r'^[\d./\\]+$', cmd):
            continue
        if re.match(r'^[\]\[;0-9]+$', cmd):
            continue
        # Skip very short noise (single chars, control fragments)
        if len(cmd.strip()) < 3:
            continue

        hostname = user_host.split('@')[1] if '@' in user_host else None
        wall_time = pos_to_walltime(m.start())
        commands.append({
            'command': cmd, 'pos': m.end(),
            'wall_time': wall_time, 'hostname': hostname,
            'working_dir': path,
        })

    blocks = []
    for i, cmd_info in enumerate(commands):
        out_start = cmd_info['pos']
        out_end = (commands[i+1]['pos'] - len(commands[i+1]['command']) - 5
                   if i+1 < len(commands) else len(clean))
        out_end = max(out_start, out_end)

        # Truncate output to avoid huge strings from long-running tools
        output_text = clean[out_start:min(out_end, out_start + 50000)].strip()
        wall_end = pos_to_walltime(min(out_end, len(clean) - 1))

        blocks.append(CommandBlock(
            command=cmd_info['command'],
            output=output_text,
            session_id=session_id,
            wall_start=cmd_info['wall_time'],
            wall_end=wall_end,
            working_dir=cmd_info['working_dir'],
            hostname=cmd_info['hostname'],
        ))

    return blocks


def extract_commands_from_input(header: CastHeader, events: list[Event]) -> list[CommandBlock]:
    """
    Extract commands from input events (keystrokes typed by operator).
    Fallback when output-based extraction is insufficient.
    """
    session_id = events[0].session_id if events else ''
    input_events = [(e.wall_time, e.data) for e in events if e.event_type == 'i']

    if not input_events:
        return []

    commands = []
    current_cmd = ''
    cmd_start_time = input_events[0][0]

    for wall_time, ch in input_events:
        if ch in ('\r', '\n'):
            if current_cmd.strip():
                commands.append(CommandBlock(
                    command=current_cmd.strip(),
                    output='',  # no output association for input-only extraction
                    session_id=session_id,
                    wall_start=cmd_start_time,
                    wall_end=wall_time,
                    hostname=None,
                    working_dir=None,
                ))
            current_cmd = ''
            cmd_start_time = wall_time
        elif ch == '\x7f':  # backspace
            current_cmd = current_cmd[:-1]
        elif ch == '\x03':  # ctrl-c
            current_cmd = ''
            cmd_start_time = wall_time
        elif len(ch) == 1 and ord(ch) >= 32:
            current_cmd += ch
        elif len(ch) > 1:
            current_cmd += ch

    return commands


class Engagement:
    """Represents a complete engagement (folder of cast files)."""

    def __init__(self, folder_path: str):
        self.folder_path = folder_path
        self.engagement_id = os.path.basename(folder_path)
        self.sessions: list[tuple[CastHeader, list[Event]]] = []
        self.command_blocks: list[CommandBlock] = []
        self._parsed = False

    def parse(self):
        """Parse all cast files and extract commands using fast path."""
        cast_files = glob.glob(os.path.join(self.folder_path, '*.cast'))

        for filepath in cast_files:
            try:
                header, raw_events, session_id = parse_cast_file_fast(filepath)
                self.sessions.append((header, []))  # store header only

                # Fast extraction directly from tuples
                blocks = extract_commands_fast(header, raw_events, session_id)
                self.command_blocks.extend(blocks)
            except Exception as e:
                print(f"Warning: failed to parse {filepath}: {e}")
                continue

        # Sort all commands by wall clock time
        self.command_blocks.sort(key=lambda b: b.wall_start)
        self._parsed = True

    @property
    def timeline(self) -> list[CommandBlock]:
        """Unified chronological timeline of all commands."""
        if not self._parsed:
            self.parse()
        return self.command_blocks

    @property
    def start_time(self) -> Optional[float]:
        if not self.sessions:
            return None
        return min(h.timestamp for h, _ in self.sessions)

    @property
    def end_time(self) -> Optional[float]:
        if not self.command_blocks:
            return None
        return max(b.wall_end for b in self.command_blocks)

    @property
    def duration_hours(self) -> Optional[float]:
        if self.start_time and self.end_time:
            return (self.end_time - self.start_time) / 3600
        return None

    @property
    def session_count(self) -> int:
        return len(self.sessions)

    def __repr__(self):
        return (f"Engagement({self.engagement_id}, "
                f"sessions={self.session_count}, "
                f"commands={len(self.command_blocks)})")


def load_all_engagements(base_path: str) -> list[Engagement]:
    """Load all engagements from the base directory."""
    engagements = []
    for folder in sorted(os.listdir(base_path)):
        full_path = os.path.join(base_path, folder)
        if os.path.isdir(full_path):
            # Check if it has cast files
            if glob.glob(os.path.join(full_path, '*.cast')):
                engagements.append(Engagement(full_path))
    return engagements


if __name__ == '__main__':
    import sys
    base = sys.argv[1] if len(sys.argv) > 1 else '/Users/bobbykuzma/session-research'

    print("Loading engagements...")
    engagements = load_all_engagements(base)
    print(f"Found {len(engagements)} engagements")

    # Parse first few as a test
    for eng in engagements[:3]:
        eng.parse()
        print(f"\n{eng}")
        for block in eng.timeline[:5]:
            print(f"  [{block.start_dt:%H:%M:%S}] {block.hostname or '?'}:{block.working_dir or '?'}$ {block.command[:80]}")
