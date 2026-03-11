"""Tests for Aho-Corasick automaton — O(n) multi-pattern replacement."""

from src.pipeline.aho_corasick import AhoCorasick, AhoCorasickStreamer


class TestAhoCorasickReplace:
    """Full-text replacement tests."""

    def test_single_pattern(self) -> None:
        ac = AhoCorasick({"John Smith": "Michael Davis"})
        assert ac.replace("Hello John Smith!") == "Hello Michael Davis!"

    def test_multiple_patterns(self) -> None:
        ac = AhoCorasick({
            "John Smith": "Michael Davis",
            "jane@email.com": "fake@example.com",
        })
        result = ac.replace("John Smith emailed jane@email.com")
        assert result == "Michael Davis emailed fake@example.com"

    def test_no_match(self) -> None:
        ac = AhoCorasick({"John Smith": "Michael Davis"})
        assert ac.replace("Hello World") == "Hello World"

    def test_empty_text(self) -> None:
        ac = AhoCorasick({"John Smith": "Michael Davis"})
        assert ac.replace("") == ""

    def test_empty_patterns(self) -> None:
        ac = AhoCorasick({})
        assert ac.replace("Hello World") == "Hello World"

    def test_overlapping_patterns_longest_wins(self) -> None:
        ac = AhoCorasick({
            "John": "Mike",
            "John Smith": "Michael Davis",
        })
        result = ac.replace("Hello John Smith!")
        assert result == "Hello Michael Davis!"

    def test_multiple_occurrences(self) -> None:
        ac = AhoCorasick({"John": "Mike"})
        result = ac.replace("John met John at John's house")
        assert result == "Mike met Mike at Mike's house"

    def test_adjacent_patterns(self) -> None:
        ac = AhoCorasick({"AB": "XY", "CD": "WZ"})
        assert ac.replace("ABCD") == "XYWZ"

    def test_pattern_at_boundaries(self) -> None:
        ac = AhoCorasick({"Hello": "Hi", "World": "Earth"})
        assert ac.replace("Hello World") == "Hi Earth"

    def test_replacement_different_length(self) -> None:
        ac = AhoCorasick({"SSN": "Social Security Number"})
        assert ac.replace("Your SSN is here") == "Your Social Security Number is here"

    def test_unicode_patterns(self) -> None:
        ac = AhoCorasick({"José García": "John Smith"})
        assert ac.replace("Patient José García") == "Patient John Smith"

    def test_special_characters(self) -> None:
        ac = AhoCorasick({"123-45-6789": "987-65-4321"})
        assert ac.replace("SSN: 123-45-6789") == "SSN: 987-65-4321"

    def test_case_sensitive(self) -> None:
        ac = AhoCorasick({"John": "Mike"})
        assert ac.replace("john JOHN John") == "john JOHN Mike"

    def test_pattern_is_entire_text(self) -> None:
        ac = AhoCorasick({"Hello": "Hi"})
        assert ac.replace("Hello") == "Hi"

    def test_max_pattern_length(self) -> None:
        ac = AhoCorasick({"a": "b", "longer pattern": "replacement"})
        assert ac.max_pattern_length == len("longer pattern")


class TestAhoCorasickStreamer:
    """Streaming replacement tests — handles chunk boundaries."""

    def test_single_chunk(self) -> None:
        ac = AhoCorasick({"John Smith": "Michael Davis"})
        streamer = AhoCorasickStreamer(ac)
        out = streamer.feed("Hello John Smith!")
        out += streamer.flush()
        assert out == "Hello Michael Davis!"

    def test_split_across_chunks(self) -> None:
        ac = AhoCorasick({"Michael Davis": "John Smith"})
        streamer = AhoCorasickStreamer(ac)
        out1 = streamer.feed("Hello Mich")
        out2 = streamer.feed("ael Davis!")
        out3 = streamer.flush()
        result = out1 + out2 + out3
        assert result == "Hello John Smith!"

    def test_many_small_chunks(self) -> None:
        ac = AhoCorasick({"ABC": "XYZ"})
        streamer = AhoCorasickStreamer(ac)
        text = "before ABC after"
        result_parts = []
        for ch in text:
            result_parts.append(streamer.feed(ch))
        result_parts.append(streamer.flush())
        result = "".join(result_parts)
        assert result == "before XYZ after"

    def test_no_match_streaming(self) -> None:
        ac = AhoCorasick({"XYZ": "ABC"})
        streamer = AhoCorasickStreamer(ac)
        out1 = streamer.feed("Hello ")
        out2 = streamer.feed("World!")
        out3 = streamer.flush()
        assert out1 + out2 + out3 == "Hello World!"

    def test_empty_chunks(self) -> None:
        ac = AhoCorasick({"John": "Mike"})
        streamer = AhoCorasickStreamer(ac)
        assert streamer.feed("") == ""
        out = streamer.feed("John")
        out += streamer.flush()
        assert out == "Mike"

    def test_multiple_patterns_streaming(self) -> None:
        ac = AhoCorasick({
            "John Smith": "Mike Jones",
            "555-0100": "555-9999",
        })
        streamer = AhoCorasickStreamer(ac)
        parts = ["John ", "Smith called ", "555-", "0100 today"]
        result = ""
        for part in parts:
            result += streamer.feed(part)
        result += streamer.flush()
        assert result == "Mike Jones called 555-9999 today"

    def test_reset(self) -> None:
        ac = AhoCorasick({"AB": "XY"})
        streamer = AhoCorasickStreamer(ac)
        streamer.feed("AB")
        streamer.reset()
        out = streamer.feed("AB")
        out += streamer.flush()
        assert out == "XY"

    def test_pattern_at_chunk_boundary_exact(self) -> None:
        ac = AhoCorasick({"ABCD": "1234"})
        streamer = AhoCorasickStreamer(ac)
        out1 = streamer.feed("AB")
        out2 = streamer.feed("CD")
        out3 = streamer.flush()
        assert out1 + out2 + out3 == "1234"

    def test_long_text_streaming(self) -> None:
        patterns = {f"name_{i}": f"fake_{i}" for i in range(50)}
        ac = AhoCorasick(patterns)
        streamer = AhoCorasickStreamer(ac)
        text = " ".join(f"Hello name_{i} world" for i in range(50))
        expected = " ".join(f"Hello fake_{i} world" for i in range(50))

        chunk_size = 13  # odd size to stress boundary handling
        result = ""
        for i in range(0, len(text), chunk_size):
            result += streamer.feed(text[i:i + chunk_size])
        result += streamer.flush()
        assert result == expected
