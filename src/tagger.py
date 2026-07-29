import re

NUMBER_START = set("-0123456789")
BOOLEAN_START = set("tfn")


def _expected_schema(schema: dict, stack: list[dict]) -> dict:
    if not stack:
        return schema

    frame = stack[-1]
    current = frame.get("schema", {})
    if frame["kind"] == "object":
        key = frame.get("key")
        return current.get("properties", {}).get(key, {})
    return current.get("items", {})


def _value_finished(stack: list[dict]) -> None:
    if stack:
        stack[-1]["expect"] = "comma"


def scan_prefix(prefix: str, schema: dict) -> dict:
    stack = []
    in_string = False
    escaped = False
    string_role = None
    string_text = []
    primitive = None
    i = 0

    while i < len(prefix):
        char = prefix[i]

        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
                text = "".join(string_text)
                if string_role == "key" and stack:
                    stack[-1]["key"] = text
                    stack[-1]["expect"] = "colon"
                else:
                    _value_finished(stack)
                string_text = []
            else:
                string_text.append(char)
            i += 1
            continue

        if primitive is not None:
            if char not in ",]} \n\t\r":
                i += 1
                continue
            primitive = None
            _value_finished(stack)
            continue

        if char.isspace():
            i += 1
            continue
        if char == '"':
            expected = stack[-1]["expect"] if stack else "value"
            string_role = "key" if expected == "key" else "value"
            in_string = True
            string_text = []
        elif char == "{":
            child_schema = _expected_schema(schema, stack)
            stack.append({"kind": "object", "expect": "key", "schema": child_schema})
        elif char == "[":
            child_schema = _expected_schema(schema, stack)
            stack.append({"kind": "array", "expect": "value", "schema": child_schema})
        elif char == ":" and stack:
            stack[-1]["expect"] = "value"
        elif char == "," and stack:
            stack[-1]["expect"] = "key" if stack[-1]["kind"] == "object" else "value"
        elif char in "]}":
            if stack:
                stack.pop()
            _value_finished(stack)
        elif char in NUMBER_START:
            primitive = "number"
        elif char in BOOLEAN_START:
            primitive = "boolean"
        i += 1

    return {
        "stack": stack,
        "in_string": in_string,
        "string_role": string_role,
        "primitive": primitive,
        "escaped": escaped,
    }


def tag_prefix(prefix: str, schema: dict) -> str:
    state = scan_prefix(prefix, schema)
    stack = state["stack"]

    if state["in_string"]:
        if state["string_role"] == "key":
            return "key_name"
        expected = _expected_schema(schema, stack)
        return "enum" if "enum" in expected else "string_value"

    if state["primitive"]:
        return state["primitive"]
    if prefix and prefix[-1].isspace():
        return "whitespace"
    if not stack:
        return "structural_literal"

    frame = stack[-1]
    expected = frame["expect"]
    value_schema = _expected_schema(schema, stack)
    if expected == "key":
        return "key_name"
    if expected == "colon":
        return "structural_literal"
    if expected == "comma":
        return "array_delimiter" if frame["kind"] == "array" else "structural_literal"

    if "enum" in value_schema:
        return "enum"
    value_type = value_schema.get("type")
    if value_type in {"integer", "number"}:
        return "number"
    if value_type == "boolean":
        return "boolean"
    if value_type == "string":
        return "string_value"
    if value_type == "array":
        return "array_delimiter"
    return "structural_literal"


def field_path(prefix: str) -> str:
    # TODO: replace this with offsets from the matcher when XGrammar exposes them.
    keys = re.findall(r'"((?:[^"\\]|\\.)*)"\s*:', prefix)
    return ".".join(keys[-3:])
