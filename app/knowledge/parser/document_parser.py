
from abc import ABC, abstractmethod
from pathlib import Path
import asyncio
import pymupdf4llm


class DocumentParser(ABC):

    @abstractmethod
    async def parse(
        self,
        file_path: str,
        image_path: str | None = None
    ) -> str:
        pass


class PyMuPDF4LLMParser(DocumentParser):

    async def parse(
        self,
        file_path: str,
        image_path: str | None = None
    ) -> str:

        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        if image_path is not None:
            image_path = Path(image_path)
            image_path.mkdir(parents=True, exist_ok=True)

        md = await asyncio.to_thread(
            pymupdf4llm.to_markdown,
            str(file_path),
            write_images=True,
            image_path=str(image_path) if image_path else None,
            image_format="png",
            dpi=150,
            table_strategy="lines_strict",
            header=False,
            footer=False,
        )

        return md
