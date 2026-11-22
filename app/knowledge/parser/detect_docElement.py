
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID, uuid4

# tương lai sẽ detect theo từng elêmnt để hiển thị lên trình duyệt và tối ưu spliter xử lý riêng từng khối emplement
# hiện tại gắn liền khối detect vào chunking để release mvp, và gộp chung chunking mardown. Tương lai sẽ viết hàm chunking cho
# từng emblement và cho từng tài liệu riêng biệt.

ElementType = Literal[
    "heading",
    "paragraph",
    "list",
    "table",
    "code",
    "image",
    "formula",
    "caption",
    "footnote",
]


@dataclass
class DocumentElement:
    type: ElementType
    content: Any

    id: UUID = field(default_factory=uuid4)
    parent_id: UUID | None = None

    page_number: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ParsedDocument:
    document_id: UUID
    source: str
    file_type: str
    elements: list[DocumentElement]

    metadata: dict[str, Any] = field(default_factory=dict)
