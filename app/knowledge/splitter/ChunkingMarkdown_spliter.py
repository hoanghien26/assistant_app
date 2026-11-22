"""
Chunker cho markdown xuất từ pymupdf4llm.

Hỗ trợ artifact:
    * heading bọc **bold**: `# **Title**`
    * heading giả do bold text: `#### stack operations.`
    * table title dạng heading: `#### _Table 1. Title_` hoặc text: `_Table 2. Title_`
    * code fence bị chẻ bởi page-break (merge lại)
    * image: `![](./extracted_images/xxx.png)` hoặc `[image]`
    * formula: `$$ ... $$` (display, kể cả multi-line) và `\begin{env}...\end{env}`
    * inline formula `$...$` giữ trong text chunk
    * highlight `<mark>...</mark>`
"""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ---------------------------------------------------------------------------
# Public chunk object
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    chunk_id: str
    chunk_type: str                # text | code | table | image | formula
    page_content: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Regex
# ---------------------------------------------------------------------------

_HEADING_RE         = re.compile(r'^(#{1,4})\s+(.+?)\s*$', re.MULTILINE)

_TABLE_TITLE_RE     = re.compile(r'^_?\s*Table\s+\d+.*_?$', re.IGNORECASE)
_TABLE_ROW_RE       = re.compile(r'^\s*\|.*\|\s*$')
_TABLE_SEP_RE       = re.compile(r'^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)+\|?\s*$')

_IMAGE_RE           = re.compile(r'!\[([^\]]*)\]\(\s*([^)\s]+)(?:\s+"[^"]*")?\s*\)')
_IMAGE_PLACEHOLDER_RE = re.compile(r'^\s*\[image\]\s*$', re.IGNORECASE)

_DISPLAY_FORMULA_LINE_RE = re.compile(r'^\s*\$\$\s*$')                  # dòng chỉ có $$
_DISPLAY_FORMULA_INLINE_RE = re.compile(r'\$\$(.+?)\$\$', re.DOTALL)    # $$...$$ cùng dòng
_LATEX_ENV_START_RE     = re.compile(r'\\begin\{([^}]+)\}')
_LATEX_ENV_RE           = re.compile(r'\\begin\{([^}]+)\}.*?\\end\{\1\}', re.DOTALL)

_HEADING_BOLD_RE    = re.compile(r'\*\*(.+?)\*\*')
_MARK_RE            = re.compile(r'</?mark>')
_FALSE_HEADER_RE    = re.compile(r'^[a-z].*[.,;:!?]$')


def _clean_heading(text: Optional[str]) -> Optional[str]:
    if not text:
        return text
    text = _HEADING_BOLD_RE.sub(r'\1', text)
    text = _MARK_RE.sub('', text)
    text = text.strip(" *_")
    return text.strip() or None


# ---------------------------------------------------------------------------
# Heading split với offset tuyệt đối
# ---------------------------------------------------------------------------

def _split_markdown_by_heading(md: str) -> List[dict]:
    """
    Trả về list các block dạng:
        {"heading_path": [...], "content": str, "start": int, "end": int}
    start/end là vị trí tuyệt đối của `content` trong `md`.
    """
    matches = list(_HEADING_RE.finditer(md))

    # Không có heading nào → trả về toàn bộ md như 1 block
    if not matches:
        if md.strip():
            lead = len(md) - len(md.lstrip())
            trail = len(md) - len(md.rstrip())
            return [{
                "heading_path": [],
                "content": md.strip(),
                "start": lead,
                "end": len(md) - trail,
            }]
        return []

    blocks: List[dict] = []

    # Nội dung trước heading đầu tiên
    if matches[0].start() > 0:
        pre_raw = md[: matches[0].start()]
        if pre_raw.strip():
            lead = len(pre_raw) - len(pre_raw.lstrip())
            trail = len(pre_raw) - len(pre_raw.rstrip())
            blocks.append({
                "heading_path": [],
                "content": pre_raw.strip(),
                "start": lead,
                "end": len(pre_raw) - trail,
            })

    stack: List[Tuple[int, str]] = []   # [(level, title), ...]

    for i, m in enumerate(matches):
        level = len(m.group(1))
        title = m.group(2).strip()

        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))

        body_start = m.end()
        if body_start < len(md) and md[body_start] == '\n':
            body_start += 1
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(md)

        raw = md[body_start:body_end]
        if not raw.strip():
            continue

        lead = len(raw) - len(raw.lstrip())
        trail = len(raw) - len(raw.rstrip())
        blocks.append({
            "heading_path": [t for _, t in stack],
            "content": raw.strip(),
            "start": body_start + lead,
            "end": body_end - trail,
        })

    return blocks


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class ChunkingMarkdownDocument:
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        keep_marks: bool = True,
        image_base_path: Optional[str] = None,
        formula_mode: str = "separate",   # "separate" | "inline"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.keep_marks = keep_marks
        self.image_base_path = image_base_path
        self.formula_mode = formula_mode

        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            add_start_index=True,
            separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""],
        )
        self.code_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            add_start_index=True,
            separators=["\n\n", "\n", " ", ""],
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def split_documents(self, markdown: str) -> List[Chunk]:
        blocks = _split_markdown_by_heading(markdown)
        chunks: List[Chunk] = []
        for block in blocks:
            chunks.extend(self._process_block(block))
        return chunks

    # ------------------------------------------------------------------ #
    # Block → segments → chunks
    # ------------------------------------------------------------------ #

    def _process_block(self, block: dict) -> Iterator[Chunk]:
        heading_path = [_clean_heading(t) for t in block["heading_path"]]
        heading_path = [t for t in heading_path if t]
        heading_context = " > ".join(heading_path)

        metadata: dict = {
            "heading_path": list(heading_path),
            "heading_context": heading_context,
        }
        for i, t in enumerate(heading_path, start=1):
            metadata[f"h{i}"] = t

        if heading_path and _TABLE_TITLE_RE.match(heading_path[-1]):
            metadata["is_table_section"] = True
            metadata.setdefault("table_title", heading_path[-1])

        if heading_path and _FALSE_HEADER_RE.match(heading_path[-1]):
            metadata["suspicious_heading"] = True

        for seg in self._segment(block["content"], block["start"]):
            seg_type = seg["type"]
            seg_meta = {**metadata, **seg["extra"]}
            seg_text = seg["text"]
            seg_start = seg["start"]

            if seg_type == "text":
                yield from self._emit_text_chunks(seg_text, seg_start, heading_context, seg_meta)
            elif seg_type == "code":
                yield from self._emit_code_chunks(seg_text, seg_start, heading_context, seg_meta)
            elif seg_type == "table":
                yield from self._emit_table_chunks(seg_text, seg_start, heading_context, seg_meta)
            elif seg_type == "image":
                yield from self._emit_image_chunks(seg_text, seg_start, heading_context, seg_meta)
            elif seg_type == "formula":
                yield from self._emit_formula_chunks(seg_text, seg_start, heading_context, seg_meta)

    # ------------------------------------------------------------------ #
    # Segmentation state machine
    # ------------------------------------------------------------------ #

    def _segment(self, content: str, content_start: int) -> List[dict]:
        """
        Split `content` thành list segment:
            {"type", "text", "start", "end", "extra"}
        start/end là offset tuyệt đối trong markdown gốc.
        """
        lines = content.splitlines(keepends=True)

        line_offsets: List[int] = []
        off = content_start
        for line in lines:
            line_offsets.append(off)
            off += len(line)
        line_offsets.append(off)   # sentinel
        n = len(lines)

        segments: List[dict] = []
        i = 0

        while i < n:
            line = lines[i]
            stripped = line.strip()

            # ---------------- code fence ----------------
            if stripped.startswith("```") or stripped.startswith("~~~"):
                fence = stripped[:3]
                j = i + 1
                while j < n and not lines[j].lstrip().startswith(fence):
                    j += 1
                j = min(j + 1, n)
                segments.append({
                    "type": "code",
                    "text": "".join(lines[i:j]),
                    "start": line_offsets[i],
                    "end": line_offsets[j],
                    "extra": {},
                })
                i = j
                continue

            # ---------------- display formula: $$ trên dòng riêng ----------------
            if _DISPLAY_FORMULA_LINE_RE.match(line):
                j = i + 1
                while j < n and not lines[j].strip().startswith("$$"):
                    j += 1
                j = min(j + 1, n)
                segments.append({
                    "type": "formula",
                    "text": "".join(lines[i:j]),
                    "start": line_offsets[i],
                    "end": line_offsets[j],
                    "extra": {"is_display": True},
                })
                i = j
                continue

            # ---------------- display formula inline $$...$$ ----------------
            m = _DISPLAY_FORMULA_INLINE_RE.search(line)
            if m:
                prefix = line[:m.start()]
                formula = line[m.start():m.end()]
                suffix = line[m.end():]
                if prefix.strip():
                    segments.append({
                        "type": "text",
                        "text": prefix,
                        "start": line_offsets[i],
                        "end": line_offsets[i] + len(prefix),
                        "extra": {},
                    })
                segments.append({
                    "type": "formula",
                    "text": formula,
                    "start": line_offsets[i] + m.start(),
                    "end": line_offsets[i] + m.end(),
                    "extra": {"is_display": True},
                })
                if suffix.strip():
                    segments.append({
                        "type": "text",
                        "text": suffix,
                        "start": line_offsets[i] + m.end(),
                        "end": line_offsets[i + 1] if i + 1 < n else off,
                        "extra": {},
                    })
                i += 1
                continue

            # ---------------- LaTeX environment đa dòng ----------------
            env_m = _LATEX_ENV_START_RE.search(line)
            if env_m:
                env_name = env_m.group(1)
                end_marker = f"\\end{{{env_name}}}"
                j = i
                while j < n and end_marker not in lines[j]:
                    j += 1
                if j < n:
                    segments.append({
                        "type": "formula",
                        "text": "".join(lines[i:j + 1]),
                        "start": line_offsets[i],
                        "end": line_offsets[j + 1],
                        "extra": {"is_display": True, "formula_env": env_name},
                    })
                    i = j + 1
                    continue
                # không tìm thấy \end → để nguyên làm text

            # ---------------- table title dạng text ----------------
            if _TABLE_TITLE_RE.match(stripped):
                k = i + 1
                while k < n and not lines[k].strip():
                    k += 1
                table_lines = [line]
                j = k
                if j < n and _TABLE_ROW_RE.match(lines[j]):
                    while j < n and _TABLE_ROW_RE.match(lines[j]):
                        table_lines.append(lines[j])
                        j += 1
                if len(table_lines) > 1:
                    segments.append({
                        "type": "table",
                        "text": "".join(table_lines),
                        "start": line_offsets[i],
                        "end": line_offsets[j],
                        "extra": {"table_title": _clean_heading(stripped) or stripped},
                    })
                    i = j
                    continue
                # title đứng riêng → coi là text
                segments.append({
                    "type": "text",
                    "text": line,
                    "start": line_offsets[i],
                    "end": line_offsets[i + 1] if i + 1 < n else off,
                    "extra": {},
                })
                i += 1
                continue

            # ---------------- table row không có title ----------------
            if _TABLE_ROW_RE.match(line):
                table_lines = [line]
                j = i + 1
                while j < n and _TABLE_ROW_RE.match(lines[j]):
                    table_lines.append(lines[j])
                    j += 1
                segments.append({
                    "type": "table",
                    "text": "".join(table_lines),
                    "start": line_offsets[i],
                    "end": line_offsets[j],
                    "extra": {},
                })
                i = j
                continue

            # ---------------- image (markdown syntax, standalone line) ----------------
            img_m = _IMAGE_RE.search(stripped)
            if img_m and _IMAGE_RE.fullmatch(stripped):
                segments.append({
                    "type": "image",
                    "text": line,
                    "start": line_offsets[i],
                    "end": line_offsets[i + 1] if i + 1 < n else off,
                    "extra": {"image_alt": img_m.group(1), "image_path": img_m.group(2)},
                })
                i += 1
                continue

            # ---------------- image placeholder [image] ----------------
            if _IMAGE_PLACEHOLDER_RE.match(stripped):
                segments.append({
                    "type": "image",
                    "text": line,
                    "start": line_offsets[i],
                    "end": line_offsets[i + 1] if i + 1 < n else off,
                    "extra": {"image_alt": None, "image_path": None},
                })
                i += 1
                continue

            # ---------------- text ----------------
            segments.append({
                "type": "text",
                "text": line,
                "start": line_offsets[i],
                "end": line_offsets[i + 1] if i + 1 < n else off,
                "extra": {},
            })
            i += 1

        return self._merge_segments(segments)

    @staticmethod
    def _merge_segments(segments: List[dict]) -> List[dict]:
        merged: List[dict] = []
        for seg in segments:
            if seg["type"] == "text" and not seg["text"].strip():
                # bỏ whitespace; nếu ngay sau code → bỏ luôn để merge code
                if merged and merged[-1]["type"] == "code":
                    continue
                if not merged or merged[-1]["type"] != "text":
                    continue
            if merged and merged[-1]["type"] == seg["type"] == "code":
                merged[-1]["text"] = merged[-1]["text"].rstrip("\n") + "\n" + seg["text"].lstrip("\n")
                merged[-1]["end"] = seg["end"]
                continue
            if merged and merged[-1]["type"] == seg["type"] == "text":
                merged[-1]["text"] += seg["text"]
                merged[-1]["end"] = seg["end"]
                continue
            merged.append(seg)
        return merged

    # ------------------------------------------------------------------ #
    # Emit: text
    # ------------------------------------------------------------------ #

    def _emit_text_chunks(self, text: str, start: int, heading_context: str,
                          metadata: dict) -> Iterator[Chunk]:
        if not text.strip():
            return
        if not self.keep_marks:
            text = _MARK_RE.sub("", text)

        prefix = f"Section: {heading_context}\n\n" if heading_context else ""
        docs = self.text_splitter.split_documents(
            [Document(page_content=text, metadata={})]
        )

        for d in docs:
            raw = d.page_content
            if not raw.strip():
                continue
            # body đã strip -> tính offset thực của strip
            lead_trim = len(raw) - len(raw.lstrip())
            local_idx = d.metadata.get("start_index", 0) + lead_trim
            body = raw.strip()

            yield Chunk(
                chunk_id=str(uuid.uuid4()),
                chunk_type="text",
                page_content=prefix + body,
                metadata={
                    **metadata,
                    "chunk_type": "text",
                    "start_index": start + local_idx,
                },
            )

    # ------------------------------------------------------------------ #
    # Emit: code
    # ------------------------------------------------------------------ #

    def _emit_code_chunks(self, code: str, start: int, heading_context: str,
                          metadata: dict) -> Iterator[Chunk]:
        if not code.strip():
            return

        prefix = f"Section: {heading_context}\n\n" if heading_context else ""
        trimmed = code.rstrip("\n")

        if len(trimmed) <= self.chunk_size:
            yield Chunk(
                chunk_id=str(uuid.uuid4()),
                chunk_type="code",
                page_content=prefix + trimmed,
                metadata={
                    **metadata,
                    "chunk_type": "code",
                    "start_index": start,
                },
            )
            return

        opening, body_lines = self._split_code_fence(trimmed)
        body = "\n".join(body_lines)
        body_offset = trimmed.find(body)
        if body_offset < 0:
            body_offset = 0

        for d in self.code_splitter.split_documents(
            [Document(page_content=body, metadata={})]
        ):
            raw = d.page_content
            if not raw.strip():
                continue
            lead_trim = len(raw) - len(raw.lstrip())
            piece = raw.strip()
            local_idx = body_offset + d.metadata.get("start_index", 0) + lead_trim
            fenced = f"{opening}\n{piece}\n```"

            yield Chunk(
                chunk_id=str(uuid.uuid4()),
                chunk_type="code",
                page_content=prefix + fenced,
                metadata={
                    **metadata,
                    "chunk_type": "code",
                    "start_index": start + local_idx,
                },
            )

    @staticmethod
    def _split_code_fence(code: str) -> Tuple[str, List[str]]:
        """Tách fenced block thành (opening_line, body_lines)."""
        lines = code.splitlines()
        if not lines:
            return "```", []
        first = lines[0]
        if first.lstrip().startswith(("```", "~~~")):
            body = lines[1:]
            if body and body[-1].strip() in ("```", "~~~"):
                body = body[:-1]
            return first.strip(), body
        return "```", lines

    # ------------------------------------------------------------------ #
    # Emit: table
    # ------------------------------------------------------------------ #

    def _emit_table_chunks(self, table_text: str, start: int, heading_context: str,
                           metadata: dict) -> Iterator[Chunk]:
        lines = [l for l in table_text.splitlines() if l.strip()]
        if not lines:
            return

        sep_idx = next(
            (i for i, l in enumerate(lines) if _TABLE_SEP_RE.match(l)),
            None,
        )
        if sep_idx is None or sep_idx < 1:
            # không phải markdown table thực sự → fallback text
            yield from self._emit_text_chunks(table_text, start, heading_context, metadata)
            return

        title: Optional[str] = None
        if sep_idx == 2 and not _TABLE_ROW_RE.match(lines[0]):
            title = lines[0]
            header = lines[1:3]
            header_offset = start + len(lines[0]) + 1
        elif sep_idx == 1:
            header = lines[0:2]
            header_offset = start
        else:
            header = lines[: sep_idx + 1]
            header_offset = start

        rows = lines[sep_idx + 1:]
        row_offset = header_offset + sum(len(h) + 1 for h in header)

        table_meta = {**metadata, "chunk_type": "table"}
        if title:
            cleaned = _clean_heading(title)
            if cleaned:
                table_meta["table_title"] = cleaned

        prefix = f"Section: {heading_context}\n\n" if heading_context else ""

        # Bảng nhỏ → giữ nguyên
        if len(table_text) <= self.chunk_size:
            yield Chunk(
                chunk_id=str(uuid.uuid4()),
                chunk_type="table",
                page_content=prefix + "\n".join(header + rows),
                metadata={**table_meta, "start_index": header_offset},
            )
            return

        # Bảng lớn → chia row, lặp header
        header_str = "\n".join(header)
        base_len = len(header_str) + 1 + len(prefix)

        current: List[str] = []
        current_len = base_len
        current_start = row_offset
        cursor = row_offset

        for row in rows:
            add = len(row) + 1
            if current and current_len + add > self.chunk_size:
                yield Chunk(
                    chunk_id=str(uuid.uuid4()),
                    chunk_type="table",
                    page_content=prefix + "\n".join(header + current),
                    metadata={**table_meta, "start_index": current_start},
                )
                current = [row]
                current_len = base_len + add
                current_start = cursor
            else:
                if not current:
                    current_start = cursor
                current.append(row)
                current_len += add
            cursor += add

        if current:
            yield Chunk(
                chunk_id=str(uuid.uuid4()),
                chunk_type="table",
                page_content=prefix + "\n".join(header + current),
                metadata={**table_meta, "start_index": current_start},
            )

    # ------------------------------------------------------------------ #
    # Emit: image
    # ------------------------------------------------------------------ #

    def _emit_image_chunks(self, text: str, start: int, heading_context: str,
                           metadata: dict) -> Iterator[Chunk]:
        if not text.strip():
            return

        img_meta = {**metadata, "chunk_type": "image"}
        path = metadata.get("image_path")
        img_meta["image_alt"] = metadata.get("image_alt")

        if path:
            if self.image_base_path:
                abs_path = os.path.join(self.image_base_path, os.path.basename(path))
            else:
                abs_path = os.path.abspath(path)
            img_meta["image_path"] = path
            img_meta["image_absolute_path"] = os.path.normpath(abs_path)
        else:
            img_meta["image_path"] = None
            img_meta["image_absolute_path"] = None

        prefix = f"Section: {heading_context}\n\n" if heading_context else ""
        yield Chunk(
            chunk_id=str(uuid.uuid4()),
            chunk_type="image",
            page_content=prefix + text.strip(),
            metadata={**img_meta, "start_index": start},
        )

    # ------------------------------------------------------------------ #
    # Emit: formula
    # ------------------------------------------------------------------ #

    def _emit_formula_chunks(self, text: str, start: int, heading_context: str,
                             metadata: dict) -> Iterator[Chunk]:
        if not text.strip():
            return

        if self.formula_mode == "inline":
            # giữ nguyên như text (không tách)
            yield from self._emit_text_chunks(text, start, heading_context, metadata)
            return

        m = re.search(r'\$\$(.+?)\$\$', text, re.DOTALL)
        latex = m.group(1).strip() if m else text.strip()

        prefix = f"Section: {heading_context}\n\n" if heading_context else ""
        formula_meta = {
            **metadata,
            "chunk_type": "formula",
            "formula_latex": latex,
            "is_display": True,
        }
        yield Chunk(
            chunk_id=str(uuid.uuid4()),
            chunk_type="formula",
            page_content=prefix + text.strip(),
            metadata={**formula_meta, "start_index": start},
        )