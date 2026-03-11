"""
Aho-Corasick automaton for O(n) multi-pattern string matching.

Used by CAPE v2 for streaming-safe desubstitution: replaces all fake
values with originals in a single pass, handling any chunk boundary
without backtracking.

Properties:
  - Build time: O(Σ|patterns|)
  - Search time: O(|text| + |matches|)
  - Memory: O(Σ|patterns| × alphabet)
  - Streaming: feed character-by-character, emit matches immediately
  - Longest-match: when patterns overlap, the longest match wins
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass(slots=True)
class _Node:
    """A node in the Aho-Corasick trie."""
    children: dict[str, int] = field(default_factory=dict)
    fail: int = 0          # failure link → index in nodes list
    output: str = ""       # if non-empty, this node terminates a pattern
    output_length: int = 0 # length of the matched pattern


class AhoCorasick:
    """
    Aho-Corasick automaton with longest-match replacement.

    Build once with a mapping of {pattern: replacement}, then call
    replace() for full-text or feed()/flush() for streaming.

    Example
    -------
    >>> ac = AhoCorasick({"Michael Davis": "John Smith", "Jane": "Alice"})
    >>> ac.replace("Michael Davis met Jane at the park")
    'John Smith met Alice at the park'
    """

    __slots__ = ("_nodes", "_patterns", "_max_pattern_len")

    # Type alias for match tuples: (start, end, pattern_text)
    Match = tuple[int, int, str]

    def __init__(self, pattern_to_replacement: dict[str, str]) -> None:
        self._nodes: list[_Node] = [_Node()]  # root node at index 0
        self._patterns = pattern_to_replacement
        self._max_pattern_len = 0

        # Build trie
        for pattern in pattern_to_replacement:
            self._insert(pattern)
            if len(pattern) > self._max_pattern_len:
                self._max_pattern_len = len(pattern)

        # Build failure links
        self._build_failure_links()

    def _insert(self, pattern: str) -> None:
        """Insert a pattern into the trie."""
        current = 0
        for ch in pattern:
            if ch not in self._nodes[current].children:
                self._nodes.append(_Node())
                self._nodes[current].children[ch] = len(self._nodes) - 1
            current = self._nodes[current].children[ch]
        self._nodes[current].output = pattern
        self._nodes[current].output_length = len(pattern)

    def _build_failure_links(self) -> None:
        """Build failure links using BFS (standard Aho-Corasick construction)."""
        queue: deque[int] = deque()

        # Initialize: children of root have fail → root
        for child_idx in self._nodes[0].children.values():
            self._nodes[child_idx].fail = 0
            queue.append(child_idx)

        while queue:
            current = queue.popleft()
            for ch, child_idx in self._nodes[current].children.items():
                queue.append(child_idx)

                # Walk up failure links to find the longest proper suffix
                fail = self._nodes[current].fail
                while fail and ch not in self._nodes[fail].children:
                    fail = self._nodes[fail].fail

                self._nodes[child_idx].fail = (
                    self._nodes[fail].children[ch]
                    if ch in self._nodes[fail].children and self._nodes[fail].children[ch] != child_idx
                    else 0
                )

    def _goto(self, state: int, ch: str) -> int:
        """Transition function: follow trie or failure links."""
        while state and ch not in self._nodes[state].children:
            state = self._nodes[state].fail
        return self._nodes[state].children.get(ch, 0)

    def find_matches(self, text: str) -> list[tuple[int, int, str]]:
        """
        Find all non-overlapping pattern matches in text.

        Returns a list of (start, end, pattern) tuples, sorted by start
        position. Uses longest-match semantics with leftmost priority.
        """
        if not self._patterns or not text:
            return []

        # Collect all raw matches
        raw: list[tuple[int, int, str]] = []
        state = 0

        for i, ch in enumerate(text):
            state = self._goto(state, ch)

            node = self._nodes[state]
            if node.output:
                start = i - node.output_length + 1
                raw.append((start, i + 1, node.output))

            fail = node.fail
            while fail:
                fail_node = self._nodes[fail]
                if fail_node.output:
                    start = i - fail_node.output_length + 1
                    raw.append((start, i + 1, fail_node.output))
                fail = fail_node.fail

        if not raw:
            return []

        # Resolve overlaps: longest match wins, leftmost breaks ties
        raw.sort(key=lambda m: (m[0], -(m[1] - m[0])))
        selected: list[tuple[int, int, str]] = []
        last_end = 0
        for start, end, pattern in raw:
            if start >= last_end:
                selected.append((start, end, pattern))
                last_end = end

        return selected

    def replace(self, text: str) -> str:
        """
        Replace all pattern occurrences in text with their replacements.

        Uses longest-match semantics: if "John" and "John Smith" are both
        patterns, "John Smith" wins when the full text is present.
        """
        if not text:
            return text

        matches = self.find_matches(text)
        if not matches:
            return text

        parts: list[str] = []
        prev = 0
        for start, end, pattern in matches:
            parts.append(text[prev:start])
            parts.append(self._patterns[pattern])
            prev = end
        parts.append(text[prev:])

        return "".join(parts)

    @property
    def max_pattern_length(self) -> int:
        """Maximum length of any registered pattern."""
        return self._max_pattern_len


class AhoCorasickStreamer:
    """
    Streaming wrapper around AhoCorasick for chunk-by-chunk processing.

    Finds matches on the full accumulated buffer so patterns that span
    the emit boundary are handled correctly. Only emits text where all
    matches are fully resolved; characters that might be the start of
    an incomplete pattern are held until the next feed() or flush().

    Example
    -------
    >>> ac = AhoCorasick({"Michael Davis": "John Smith"})
    >>> streamer = AhoCorasickStreamer(ac)
    >>> out1 = streamer.feed("Hello Mich")
    >>> out2 = streamer.feed("ael Davis!")
    >>> out3 = streamer.flush()
    >>> out1 + out2 + out3
    'Hello John Smith!'
    """

    __slots__ = ("_ac", "_buffer", "_max_pat_len")

    def __init__(self, ac: AhoCorasick) -> None:
        self._ac = ac
        self._buffer = ""
        self._max_pat_len = ac.max_pattern_length

    def feed(self, chunk: str) -> str:
        """
        Feed a chunk of text. Returns the safe-to-emit portion.

        Runs match-finding on the full buffer so patterns spanning
        the emit boundary are correctly handled. Characters that
        might be the start of an incomplete pattern are held.
        """
        if not chunk:
            return ""

        self._buffer += chunk

        if self._max_pat_len == 0:
            # No patterns — emit everything
            out = self._buffer
            self._buffer = ""
            return out

        if len(self._buffer) <= self._max_pat_len:
            return ""

        # Safe start boundary: a pattern starting at this position or later
        # might extend past the end of the buffer (incomplete match).
        # So we only emit text/matches whose start is before this boundary.
        safe_start_limit = len(self._buffer) - self._max_pat_len + 1

        # Find all matches in the FULL buffer
        matches = self._ac.find_matches(self._buffer)

        # Partition: matches starting before safe_start_limit are fully
        # resolved (their end is at most start + max_pat_len - 1 < buffer end).
        safe_matches = [m for m in matches if m[0] < safe_start_limit]

        # Build output by applying safe matches
        parts: list[str] = []
        pos = 0
        consumed_end = safe_start_limit  # minimum: emit up to safe_start_limit

        for start, end, pattern in safe_matches:
            if start >= pos:
                parts.append(self._buffer[pos:start])
                parts.append(self._ac._patterns[pattern])
                pos = end
                consumed_end = max(consumed_end, end)

        # Emit un-matched text between last match and safe_start_limit
        if pos < safe_start_limit:
            parts.append(self._buffer[pos:safe_start_limit])

        # Keep remaining text as new buffer
        self._buffer = self._buffer[consumed_end:]

        return "".join(parts)

    def flush(self) -> str:
        """
        Flush remaining buffer. Call at end of stream.

        Any remaining buffered text is processed for replacements
        and emitted. After flush(), the streamer is ready for reuse.
        """
        if not self._buffer:
            return ""

        result = self._ac.replace(self._buffer)
        self._buffer = ""
        return result

    def reset(self) -> None:
        """Reset the streamer state for reuse."""
        self._buffer = ""
