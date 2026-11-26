import re


def chunk_text(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[str]:
    """
    Semantic paragraph-aware splitter that preserves paragraph and sentence
    boundaries while keeping chunks near `chunk_size` characters with `chunk_overlap`.
    """
    if not text or not text.strip():
        return []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
    chunks: list[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if current:
                chunks.append(current.strip())
                current = ""
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) + 1 <= chunk_size:
                    buf = f"{buf} {sent}".strip()
                else:
                    if buf:
                        chunks.append(buf)
                    overlap_prefix = buf[-chunk_overlap:] if chunk_overlap and buf else ""
                    buf = f"{overlap_prefix} {sent}".strip()
            if buf:
                chunks.append(buf)
        elif len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip() if current else para
        else:
            chunks.append(current.strip())
            overlap_prefix = current[-chunk_overlap:] if chunk_overlap else ""
            current = f"{overlap_prefix}\n\n{para}".strip() if overlap_prefix else para

    if current.strip():
        chunks.append(current.strip())

    return chunks
