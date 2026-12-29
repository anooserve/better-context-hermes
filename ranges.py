"""Range parsing for better_context_reduce: "3-5,8,12-15" -> [3,4,5,8,12,13,14,15]."""


def parse_range_string(spec: str) -> list[int]:
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("drop must be a non-empty string like '3-5,8'")
    out: list[int] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            raise ValueError(f"empty segment in range spec {spec!r}")
        if "-" in chunk:
            lo_s, _, hi_s = chunk.partition("-")
            try:
                lo, hi = int(lo_s), int(hi_s)
            except ValueError:
                raise ValueError(f"invalid range {chunk!r}") from None
            if lo < 1 or hi < lo:
                raise ValueError(f"invalid range {chunk!r}")
            out.extend(range(lo, hi + 1))
        else:
            try:
                n = int(chunk)
            except ValueError:
                raise ValueError(f"invalid tag {chunk!r}") from None
            if n < 1:
                raise ValueError(f"invalid tag {chunk!r}")
            out.append(n)
    return out
