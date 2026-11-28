"""Split plain text into overlapping character windows."""


def chunks(text, size=400, overlap=80):
    """Return ~size-char pieces with `overlap` chars shared between neighbours."""
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    step = size - overlap
    out = []
    start = 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            out.append(piece)
        if start + size >= len(text):
            break  # tail already covered by this window
        start += step
    return out
