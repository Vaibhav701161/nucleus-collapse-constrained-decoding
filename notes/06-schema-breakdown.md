# 2026-07-29, schema breakdown

The six schemas are in `configs/schemas/`.

I chose one enum, one integer, one free string, one pattern string, a mixed
object, and the same object with a reasoning string first. The ordering is
intentional. I want the enum and free string to act as opposite ends, then see
where the other four land.

The position tagger reads the decoded prefix. It distinguishes key names,
string values, numbers, enums, booleans, array delimiters, whitespace, and
other structural text. It is approximate. Escaped strings and a token that
crosses two grammar positions can give it trouble.

No schema comparison belongs here until the real E1 run finishes.
