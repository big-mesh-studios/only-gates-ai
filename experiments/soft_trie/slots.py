"""Value extraction and slot canonicalization for the soft context trie.

The idea is deliberately simple and copy-based:

* scan a prompt for integers, backticked identifiers, and quoted strings;
* replace those values with atomic slot tokens (``<num:0>``, ``<id:2>``, ...)
  in both the prompt and the answer;
* at decode time, substitute the values from the *new* prompt.

This is what makes ``from 1 to 20`` and ``from 1 to 50`` share one template.
Code literals that do not appear in the prompt are left alone, so fixed
constants such as the ``1`` in ``for i = 1, #values`` survive.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

# Token budgets. The dataset has array literals in prompts, so numeric slots
# need a little headroom; unused slots cost almost nothing in the trie.
MAX_NUM_SLOTS = 64
MAX_ID_SLOTS = 32
MAX_STR_SLOTS = 16

SLOT_KINDS = ("num", "id", "str")

SLOT_TOKEN_RE = re.compile(r"<(num|id|str):(\d+)>")
VAR_SLOT_RE = re.compile(
    r"<var:(loop[0-3]|key|value|func|param[0-3]|local[0-7])>"
)
_SPLIT_RE = re.compile(r"(<(?:num|id|str):\d+>|<var:(?:loop[0-3]|key|value|func|param[0-3]|local[0-7])>)")
# A number may be followed by sentence punctuation (``80.``) but not by a
# word character or the fractional part of a float (``1.5``). Identifiers may
# follow a dot (``record.title``) because field access is a copy position.
_WORD_RE = re.compile(
    r"(?:(?<![\w.])(-?\d+(?![\w]|\.\d))"
    r"|(?<![\w])([A-Za-z_][A-Za-z0-9_]*)(?![\w]))"
)
_BACKTICK_RE = re.compile(r"`([^`\n]+)`")
_QUOTED_RE = re.compile(r'"([^"\n]*)"|\'([^\'\n]*)\'')
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# Identifiers that are part of the language/runtime, not user values. Keeping
# these literal avoids turning ``print`` into a copy slot.
_KEYWORDS = {
    "and", "break", "continue", "do", "else", "elseif", "end", "export",
    "false", "for", "function", "if", "in", "local", "nil", "not", "or",
    "repeat", "return", "then", "true", "type", "until", "while",
    "print", "pairs", "ipairs", "table", "string", "math", "tostring",
    "tonumber", "typeof", "require", "task", "wait", "spawn", "game",
    "workspace", "script", "self", "assert", "error", "pcall", "xpcall",
    "select", "next", "rawget", "rawset", "setmetatable", "getmetatable",
}


@dataclass(frozen=True)
class Bindings:
    """Ordered values extracted from one prompt.

    Each list maps a slot index to the literal text it replaces. ``numbers``
    are kept as strings so leading zeros/signs round-trip exactly.
    """

    numbers: Tuple[str, ...] = ()
    identifiers: Tuple[str, ...] = ()
    strings: Tuple[str, ...] = ()

    def slot_values(self) -> Dict[str, str]:
        values: Dict[str, str] = {}
        for kind, items in (
            ("num", self.numbers),
            ("id", self.identifiers),
            ("str", self.strings),
        ):
            for index, value in enumerate(items):
                values[f"<{kind}:{index}>"] = value
        return values

    def value_to_slot(self) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        for kind, items in (
            ("num", self.numbers),
            ("id", self.identifiers),
            ("str", self.strings),
        ):
            for index, value in enumerate(items):
                mapping.setdefault(value, f"<{kind}:{index}>")
        return mapping

    def is_empty(self) -> bool:
        return not (self.numbers or self.identifiers or self.strings)

    def to_json(self) -> Dict[str, List[str]]:
        return {
            "numbers": list(self.numbers),
            "identifiers": list(self.identifiers),
            "strings": list(self.strings),
        }

    @classmethod
    def from_json(cls, data: Mapping[str, Sequence[str]]) -> "Bindings":
        return cls(
            numbers=tuple(data.get("numbers", ())),
            identifiers=tuple(data.get("identifiers", ())),
            strings=tuple(data.get("strings", ())),
        )


def _dedupe(items: Iterable[str]) -> Tuple[str, ...]:
    seen = set()
    out: List[str] = []
    for item in items:
        if not item or item in seen:
            continue
        seen.add(item)
        out.append(item)
    return tuple(out)


def extract_bindings(
    text: str,
    max_numbers: int = MAX_NUM_SLOTS,
    max_identifiers: int = MAX_ID_SLOTS,
    max_strings: int = MAX_STR_SLOTS,
) -> Bindings:
    """Extract copy candidates from a prompt.

    Backticked code (`` `values` ``, `` `score = 95` ``) is the main source of
    identifiers. Plain English words are intentionally *not* extracted.
    """

    # Numbers inside a backticked *table/array literal* are data
    # (`` `values = {1, 2, 3}` ``), not literals the answer should copy. Mask
    # only those spans: `` `add(19, 11)` `` and `` `level = 11` `` are code
    # fragments whose values must stay copyable.
    def mask_table_literal(match: re.Match[str]) -> str:
        content = match.group(1)
        if "{" in content and "}" in content:
            return " " * len(match.group(0))
        return match.group(0)

    prose = _BACKTICK_RE.sub(mask_table_literal, text)
    # Numbers inside quoted strings are string content, not copy values.
    prose = _QUOTED_RE.sub(lambda match: " " * len(match.group(0)), prose)
    # Keep occurrences, not unique values: the same number can play different
    # roles (``from 2 to 6 with a step of 2`` must not collapse start and step).
    numbers = [
        match.group(0)
        for match in _WORD_RE.finditer(prose)
        if match.group(0)[0].isdigit() or match.group(0)[0] == "-"
    ][:max_numbers]

    identifiers: List[str] = []
    for match in _BACKTICK_RE.finditer(text):
        # Quoted text inside a snippet is a string value, not an identifier.
        content = _QUOTED_RE.sub(" ", match.group(1))
        for ident in _IDENT_RE.findall(content):
            if ident not in _KEYWORDS and ident.isascii():
                identifiers.append(ident)
    identifiers = list(_dedupe(identifiers)[:max_identifiers])

    strings: List[str] = []
    for match in _QUOTED_RE.finditer(text):
        content = match.group(1) if match.group(1) is not None else match.group(2)
        # Preserve whitespace exactly: ``"Hello, "`` must keep its space.
        if content and content.strip() and len(content) <= 64:
            strings.append(content)
    strings = list(_dedupe(strings)[:max_strings])

    return Bindings(numbers=tuple(numbers), identifiers=tuple(identifiers),
                    strings=tuple(strings))


def _replace_quoted_strings(text: str, bindings: Bindings) -> str:
    """Replace the *contents* of quoted strings, keeping the quotes.

    The word pass below would handle single-word strings, but this also covers
    multi-word string constants.
    """

    wanted = {value: f"<str:{index}>" for index, value in enumerate(bindings.strings)}
    if not wanted:
        return text

    def repl(match: re.Match[str]) -> str:
        quote = match.group(0)[0]
        content = match.group(1) if match.group(1) is not None else match.group(2)
        slot = wanted.get(content)
        if slot is None:
            return match.group(0)
        return f"{quote}{slot}{quote}"

    return _QUOTED_RE.sub(repl, text)


def _replace_words(text: str, value_to_slot: Mapping[str, str]) -> str:
    if not value_to_slot:
        return text
    return _WORD_RE.sub(
        lambda match: value_to_slot.get(match.group(0), match.group(0)), text
    )


def _is_number_word(word: str) -> bool:
    return bool(word) and (word[0].isdigit() or word[0] == "-")


def _replace_prompt_part(
    part: str, bindings: Bindings, counter: int
) -> Tuple[str, int]:
    """Replace identifiers by value and numbers by occurrence, in order."""
    id_map = {
        value: f"<id:{index}>" for index, value in enumerate(bindings.identifiers)
    }
    # Numbers inside a backticked table literal are data; leave them literal.
    skip = [
        (match.start(), match.end())
        for match in _BACKTICK_RE.finditer(part)
        if "{" in match.group(1) and "}" in match.group(1)
    ]
    out: List[str] = []
    last = 0
    for match in _WORD_RE.finditer(part):
        start, end = match.span()
        out.append(part[last:start])
        word = match.group(0)
        if word in id_map:
            out.append(id_map[word])
        elif _is_number_word(word):
            outside_data = not any(a <= start < b for a, b in skip)
            if outside_data and counter < len(bindings.numbers):
                out.append(f"<num:{counter}>")
                counter += 1
            else:
                out.append(word)
        else:
            out.append(word)
        last = end
    out.append(part[last:])
    return "".join(out), counter


def canonicalize(text: str, bindings: Bindings) -> str:
    """Replace prompt values with slot tokens.

    Numbers are assigned by occurrence so repeated values keep distinct roles.
    Slot tokens are protected from the word pass by splitting on them.
    """

    if bindings.is_empty():
        return text

    text = _replace_quoted_strings(text, bindings)
    parts = _SPLIT_RE.split(text)
    out: List[str] = []
    counter = 0
    for part in parts:
        if not part:
            continue
        if SLOT_TOKEN_RE.fullmatch(part) or VAR_SLOT_RE.fullmatch(part):
            out.append(part)
        else:
            part, counter = _replace_prompt_part(part, bindings, counter)
            out.append(part)
    return "".join(out)


def bind_text(token_id: str, bindings: Bindings, fallback: str = "") -> str:
    """Resolve one slot token string to its bound value."""
    return bindings.slot_values().get(token_id, fallback)


def parse_slot(token: str) -> Tuple[str, int] | None:
    match = SLOT_TOKEN_RE.fullmatch(token)
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def slot_tokens() -> List[str]:
    """The fixed special-token vocabulary added to the BPE tokenizer."""
    tokens: List[str] = []
    for kind, count in (
        ("num", MAX_NUM_SLOTS),
        ("id", MAX_ID_SLOTS),
        ("str", MAX_STR_SLOTS),
    ):
        tokens.extend(f"<{kind}:{index}>" for index in range(count))
    return tokens


VAR_SLOT_TOKENS: Tuple[str, ...] = (
    "<var:loop0>", "<var:loop1>", "<var:loop2>", "<var:loop3>",
    "<var:key>", "<var:value>",
    "<var:func>",
    "<var:param0>", "<var:param1>", "<var:param2>", "<var:param3>",
    "<var:local0>", "<var:local1>", "<var:local2>", "<var:local3>",
    "<var:local4>", "<var:local5>", "<var:local6>", "<var:local7>",
)

DEFAULT_VAR_NAMES: Dict[str, str] = {
    "<var:loop0>": "i", "<var:loop1>": "j",
    "<var:loop2>": "k", "<var:loop3>": "l",
    "<var:key>": "k", "<var:value>": "v",
    "<var:func>": "compute",
    "<var:param0>": "a", "<var:param1>": "b",
    "<var:param2>": "c", "<var:param3>": "d",
    "<var:local0>": "total", "<var:local1>": "count",
    "<var:local2>": "result", "<var:local3>": "found",
    "<var:local4>": "value", "<var:local5>": "entry",
    "<var:local6>": "smallest", "<var:local7>": "largest",
}


def var_slot_tokens() -> List[str]:
    return list(VAR_SLOT_TOKENS)


@dataclass(frozen=True)
class CodeVars:
    """Code-local variable names mapped to role slots."""

    mapping: Dict[str, str]
    defaults: Dict[str, str]

    def is_empty(self) -> bool:
        return not self.mapping


_LOOP_EQ_RE = re.compile(r"\bfor\s+([A-Za-z_]\w*)\s*=")
_LOOP_IN_RE = re.compile(
    r"\bfor\s+([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s+in\b"
)
_FUNC_RE = re.compile(
    r"\b(?:local\s+)?function\s+([A-Za-z_]\w*)\s*\(([^)]*)\)"
)
_LOCAL_RE = re.compile(r"\blocal\s+([A-Za-z_]\w*)\s*=")


def _param_names(text: str) -> List[str]:
    names: List[str] = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        name = part.split(":", 1)[0].strip()
        if _IDENT_RE.fullmatch(name):
            names.append(name)
    return names


def extract_code_vars(code: str, prompt_bindings: Bindings) -> CodeVars:
    """Map code-local variables to stable role slots.

    Prompt copy slots win: if a name came from the prompt (for example a
    function name in backticks), it is left to the copy binding so the value
    still comes from the user. Everything else becomes a template variable and
    gets a readable default at decode time.
    """

    reserved = set(prompt_bindings.identifiers) | set(prompt_bindings.strings)
    mapping: Dict[str, str] = {}
    defaults: Dict[str, str] = {}

    def assign(name: str, slot: str) -> None:
        if name in reserved or name in _KEYWORDS or name in mapping:
            return
        mapping[name] = slot
        defaults[slot] = DEFAULT_VAR_NAMES.get(slot, "v")

    # ``for k, v in`` first: it must not be mistaken for a numeric loop.
    in_spans = []
    for match in _LOOP_IN_RE.finditer(code):
        in_spans.append((match.start(), match.end()))
        assign(match.group(1), "<var:key>")
        assign(match.group(2), "<var:value>")

    def inside_in_span(position: int) -> bool:
        return any(start <= position < end for start, end in in_spans)

    loop_index = 0
    for match in _LOOP_EQ_RE.finditer(code):
        if inside_in_span(match.start()):
            continue
        assign(match.group(1), f"<var:loop{min(loop_index, 3)}>")
        loop_index += 1

    for match in _FUNC_RE.finditer(code):
        assign(match.group(1), "<var:func>")
        for index, name in enumerate(_param_names(match.group(2))):
            if index < 4:
                assign(name, f"<var:param{index}>")

    local_index = 0
    for match in _LOCAL_RE.finditer(code):
        if match.group(1) == "function":
            continue
        if local_index < 8:
            assign(match.group(1), f"<var:local{local_index}>")
            local_index += 1

    return CodeVars(mapping=mapping, defaults=defaults)


def _replace_code_part(
    part: str,
    bindings: Bindings,
    occurrences: Mapping[str, Sequence[int]],
    used: set[int],
) -> str:
    """Match code numbers to unused prompt occurrences with the same value."""
    id_map = {
        value: f"<id:{index}>" for index, value in enumerate(bindings.identifiers)
    }
    out: List[str] = []
    last = 0
    for match in _WORD_RE.finditer(part):
        start, end = match.span()
        out.append(part[last:start])
        word = match.group(0)
        if word in id_map:
            out.append(id_map[word])
        elif _is_number_word(word):
            chosen = None
            for index in occurrences.get(word, ()):
                if index not in used:
                    chosen = index
                    break
            if chosen is None:
                out.append(word)
            else:
                used.add(chosen)
                out.append(f"<num:{chosen}>")
        else:
            out.append(word)
        last = end
    out.append(part[last:])
    return "".join(out)


def canonicalize_code(
    code: str, prompt_bindings: Bindings, code_vars: CodeVars
) -> str:
    """Canonicalize prompt values, then replace remaining code-local variables.

    Prompt numbers are matched by value to an unused prompt occurrence. This
    preserves repeated values in different roles and leaves code constants
    (values not mentioned in the prompt) alone.
    """

    text = _replace_quoted_strings(code, prompt_bindings)
    occurrences: Dict[str, List[int]] = {}
    for index, value in enumerate(prompt_bindings.numbers):
        occurrences.setdefault(value, []).append(index)

    used: set[int] = set()
    parts = _SPLIT_RE.split(text)
    out: List[str] = []
    for part in parts:
        if not part:
            continue
        if SLOT_TOKEN_RE.fullmatch(part) or VAR_SLOT_RE.fullmatch(part):
            out.append(part)
        else:
            out.append(_replace_code_part(part, prompt_bindings, occurrences, used))
    text = "".join(out)

    if code_vars.is_empty():
        return text
    parts = _SPLIT_RE.split(text)
    out = []
    for part in parts:
        if not part:
            continue
        if SLOT_TOKEN_RE.fullmatch(part) or VAR_SLOT_RE.fullmatch(part):
            out.append(part)
        else:
            out.append(_replace_words(part, code_vars.mapping))
    return "".join(out)


INTENT_TOKENS: Tuple[str, ...] = (
    "<|intent:loop|>", "<|intent:iterate|>", "<|intent:sum|>",
    "<|intent:sum_above|>", "<|intent:count|>", "<|intent:count_above|>",
    "<|intent:countsum|>", "<|intent:max|>",
    "<|intent:min|>", "<|intent:minmax|>", "<|intent:product|>",
    "<|intent:filter|>", "<|intent:find|>", "<|intent:transform|>",
    "<|intent:grade|>", "<|intent:health|>", "<|intent:table|>",
    "<|intent:string|>", "<|intent:function|>", "<|intent:nested|>",
    "<|intent:nestedsum|>",
)

# Ordered rules: first match wins. Ordering is deliberate; for example
# "sums the elements greater than 10" must pick sum before filter.
_INTENT_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("nestedsum", ("nested for loops", "nested for loop", "nested loops")),
    ("minmax", ("smallest and largest", "minimum and maximum",
                "both the smallest", "both the largest", "min and max")),
    ("countsum", ("also sums", "count and sum", "sums those elements")),
    ("function", ("function", "returns")),
    ("product", ("product", "multipl", "multiply", "times")),
    ("min", ("smallest", "minimum", "find_min", "least")),
    ("max", ("largest", "maximum", "greatest", "find_max")),
    ("count", ("count", "how many")),
    ("sum", ("sum", "total", "add the numbers", "adds", "sums")),
    ("filter", ("greater than", "above", "less than", "below", "filter",
                "copies every value", "keeps")),
    ("find", ("first index", "first position", "find the first", "search")),
    ("transform", ("double", "doubled", "scaled", "transform")),
    ("grade", ("grade", "prints a for", "letter grade")),
    ("health", ("health", "low", "ok")),
    ("string", ("string", "concat", "interpolation", "join")),
    ("table", ("table", "fields", "field")),
    ("iterate", ("each index and value", "each key and value", "iterates")),
    ("nested", ("nested",)),
)


def _has_word(text: str, *words: str) -> bool:
    return any(
        re.search(rf"(?<![A-Za-z0-9_]){re.escape(word)}(?![A-Za-z0-9_])", text)
        for word in words
    )


def _has_phrase(text: str, *phrases: str) -> bool:
    return any(phrase in text for phrase in phrases)


def classify_intent(instruction: str) -> str:
    """Cheap, inspectable router over the task families.

    Word-boundary matching matters: without it ``account`` looks like
    ``count`` and ``at least`` looks like ``least`` (min).
    """
    text = instruction.lower()
    threshold = _has_phrase(text, "greater than", "above", "less than", "below")
    has_count = _has_word(text, "count", "counts", "counting")
    has_sum = _has_word(text, "sum", "sums", "summed", "total", "totals",
                        "add", "adds")
    has_function = _has_word(text, "function", "returns", "return") or _has_phrase(
        text, "return type"
    )
    has_table = _has_phrase(
        text, "create a table", "build a table", "table named", "table called",
        "with the fields", "with a field",
    ) or _has_word(text, "field", "fields")
    has_nested = _has_word(text, "nested") or _has_phrase(
        text, "outer loop", "inner loop", "two loops"
    )
    is_min = _has_word(text, "smallest", "minimum", "min") or _has_phrase(
        text, "least value", "find_min"
    )
    is_max = _has_word(text, "largest", "maximum", "greatest", "max") or _has_phrase(
        text, "find_max"
    )

    if has_count and has_sum:
        return "countsum"
    if has_function:
        return "function"
    if has_nested:
        return "nestedsum" if has_sum else "nested"
    if is_min and is_max:
        return "minmax"
    if is_min:
        return "min"
    if is_max:
        return "max"
    if _has_word(text, "product", "multiply", "multiplies", "multiplying"):
        return "product"
    if _has_word(text, "double", "doubles", "doubled", "scaled", "transform"):
        return "transform"
    if _has_word(text, "grade") or _has_phrase(
        text, "letter grade", "prints a for", "a at 90", "b at 80"
    ):
        return "grade"
    if _has_phrase(text, "prints low", "prints ok", "low when", "ok otherwise"):
        return "health"
    if _has_word(text, "low") and _has_word(text, "ok"):
        return "health"
    if _has_word(text, "string") or _has_phrase(text, "concat", "interpolation",
                                                "join"):
        return "string"
    if threshold:
        if has_count:
            return "count_above"
        if has_sum:
            return "sum_above"
        return "filter"
    if has_table:
        return "table"
    if _has_phrase(text, "counts from", "count from", "counts up from",
                   "count up from") and _has_word(text, "print", "prints") \
            and not _has_word(text, "repeat", "until"):
        return "loop"
    if _has_word(text, "repeat") or _has_word(text, "until"):
        return "count"
    if has_count or _has_phrase(text, "how many"):
        return "count"
    if has_sum:
        return "sum"
    if _has_phrase(text, "first index", "first position", "first occurrence",
                   "search", "position where", "index where"):
        return "find"
    if _has_phrase(text, "each index and value", "each key and value",
                   "index and value", "key and value", "each entry") \
            or _has_word(text, "iterates"):
        return "iterate"
    return "loop"


def intent_token(intent: str) -> str:
    return f"<|intent:{intent}|>"


def intent_signature(instruction: str) -> str:
    return intent_token(classify_intent(instruction))


def intent_tokens() -> List[str]:
    return list(INTENT_TOKENS)


def slot_count_tokens() -> List[str]:
    """Compact control tokens describing how many slots a prompt bound.

    These sit immediately before ``<|assistant|>``. They let a finite-context
    trie see facts that appeared earlier in the prompt, such as whether a step
    value was present at all (2 numeric slots vs 3).
    """
    tokens: List[str] = []
    for kind, count in (
        ("nslots", MAX_NUM_SLOTS),
        ("islots", MAX_ID_SLOTS),
        ("sslots", MAX_STR_SLOTS),
    ):
        tokens.extend(f"<|{kind}:{index}|>" for index in range(count + 1))
    return tokens


def count_signature(bindings: Bindings) -> str:
    return (
        f"<|nslots:{len(bindings.numbers)}|>"
        f"<|islots:{len(bindings.identifiers)}|>"
        f"<|sslots:{len(bindings.strings)}|>"
    )


def unbound_slot_tokens(bindings: Bindings) -> List[str]:
    """Slot tokens that must not be sampled for this prompt."""
    bound = set(bindings.slot_values())
    return [token for token in slot_tokens() if token not in bound]


def decode_with_slots(
    tokenizer,
    ids: Sequence[int],
    bindings: Bindings,
    var_defaults: Mapping[str, str] | None = None,
) -> str:
    """Detokenize a token stream, expanding slot tokens to prompt values.

    Non-slot runs are decoded together so multi-token UTF-8 sequences still
    round-trip. Unknown/special tokens are skipped. Code-local ``<var:...>``
    slots use readable defaults (``i``, ``total``, ...) or the supplied map.
    """

    slot_values = bindings.slot_values()
    var_defaults = dict(var_defaults or DEFAULT_VAR_NAMES)
    out: List[str] = []
    pending: List[int] = []

    def flush() -> None:
        if pending:
            out.append(tokenizer.decode(pending))
            pending.clear()

    for token_id in ids:
        if not (0 <= token_id < len(tokenizer.vocab)):
            continue
        token = tokenizer.vocab[token_id]
        if SLOT_TOKEN_RE.fullmatch(token):
            flush()
            out.append(slot_values.get(token, ""))
        elif VAR_SLOT_RE.fullmatch(token):
            flush()
            out.append(var_defaults.get(token, "v"))
        elif token.startswith("<|") and token.endswith("|>"):
            # Chat/control token: not part of the answer text.
            continue
        else:
            pending.append(token_id)
    flush()
    return "".join(out)
