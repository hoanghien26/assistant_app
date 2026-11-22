import uuid
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
from sqlalchemy.pool import StaticPool

from app.db.base import Base
from app.db.model.user import User
from app.db.model.documents.document import Document
from app.db.model.documents.chunk import DocumentChunk
from app.db.repository.documents.document_repo import DocumentRepository
from app.db.repository.documents.chunk_repo import DocumentChunkRepository


@pytest_asyncio.fixture
async def sqlite_engine():
    """Tạo SQLite in-memory engine với StaticPool cho unit test repository."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        echo=False,
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def test_session(sqlite_engine):
    session_factory = async_sessionmaker(
        bind=sqlite_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with session_factory() as session:
        yield session


@pytest_asyncio.fixture
async def sample_user(test_session: AsyncSession) -> User:
    u = User(
        UserID=uuid.uuid4(),
        Email="user_test@example.com",
    )
    test_session.add(u)
    await test_session.commit()
    await test_session.refresh(u)
    return u


@pytest.mark.asyncio
async def test_document_repository_crud(test_session: AsyncSession, sample_user: User):
    doc_repo = DocumentRepository(test_session)

    # 1. Create document
    doc = await doc_repo.create_document(
        user_id=sample_user.UserID,
        filename="lecture_math.pdf",
        storage_path="/storage/docs/lecture_math.pdf",
        embedding_model="text-embedding-3-small",
        collection_name="math_grade_12",
        status="pending",
    )
    assert doc is not None
    assert doc.document_id is not None
    assert doc.user_id == sample_user.UserID
    assert doc.filename == "lecture_math.pdf"
    assert doc.status == "pending"

    # 2. Get document by id
    fetched = await doc_repo.get_document_by_id(doc.document_id)
    assert fetched is not None
    assert fetched.document_id == doc.document_id

    # 3. Tenant isolation test
    random_user_id = uuid.uuid4()
    not_found = await doc_repo.get_document_by_id(doc.document_id, user_id=random_user_id)
    assert not_found is None

    authorized = await doc_repo.get_document_by_id(doc.document_id, user_id=sample_user.UserID)
    assert authorized is not None
    assert authorized.document_id == doc.document_id

    # 4. Update status
    updated_doc = await doc_repo.update_status(doc.document_id, "processing")
    assert updated_doc.status == "processing"

    # 5. Update document general fields
    updated_doc = await doc_repo.update_document(
        doc.document_id,
        user_id=sample_user.UserID,
        filename="lecture_math_v2.pdf",
        status="completed",
    )
    assert updated_doc.filename == "lecture_math_v2.pdf"
    assert updated_doc.status == "completed"

    # 6. List documents with pagination and filters
    res = await doc_repo.list_documents_by_user(
        user_id=sample_user.UserID,
        status="completed",
        collection_name="math_grade_12",
        limit=10,
    )
    assert len(res["documents"]) == 1
    assert res["has_more"] is False

    # 7. Delete document
    deleted = await doc_repo.delete_document(doc.document_id, user_id=sample_user.UserID)
    assert deleted is True

    # Verify deleted
    assert await doc_repo.get_document_by_id(doc.document_id) is None


@pytest.mark.asyncio
async def test_chunk_repository_crud(test_session: AsyncSession, sample_user: User):
    doc_repo = DocumentRepository(test_session)
    chunk_repo = DocumentChunkRepository(test_session)

    # Setup parent document
    doc = await doc_repo.create_document(
        user_id=sample_user.UserID,
        filename="physics.txt",
    )

    # 1. Single chunk create
    chunk0 = await chunk_repo.create_chunk(
        document_id=doc.document_id,
        chunk_index=0,
        content="Định luật I Newton: Một vật giữ nguyên trạng thái đứng yên hoặc chuyển động thẳng đều...",
        metadata={"page": 1, "topic": "mechanics"},
    )
    assert chunk0.chunk_id is not None
    assert chunk0.chunk_index == 0
    assert chunk0.content.startswith("Định luật I")
    assert chunk0.metadata_ == {"page": 1, "topic": "mechanics"}

    # 2. Bulk create chunks
    bulk_data = [
        {"chunk_index": 1, "content": "Định luật II Newton: F = ma", "metadata": {"page": 2}},
        {"chunk_index": 2, "content": "Định luật III Newton: Lực và phản lực", "metadata": {"page": 3}},
    ]
    bulk_chunks = await chunk_repo.bulk_create_chunks(doc.document_id, bulk_data)
    assert len(bulk_chunks) == 2

    # 3. Count chunks
    total_chunks = await chunk_repo.count_chunks_by_document(doc.document_id)
    assert total_chunks == 3

    # 4. List chunks
    chunks_list = await chunk_repo.list_chunks_by_document(doc.document_id)
    assert len(chunks_list) == 3
    assert [c.chunk_index for c in chunks_list] == [0, 1, 2]

    # 5. Get chunk by index
    c1 = await chunk_repo.get_chunk_by_index(doc.document_id, 1)
    assert c1 is not None
    assert c1.chunk_index == 1
    assert "F = ma" in c1.content

    # 6. Update chunk
    updated_c1 = await chunk_repo.update_chunk(
        c1.chunk_id,
        content="Định luật II Newton: Gia tốc a = F / m",
        metadata={"page": 2, "formula": "a = F/m"},
    )
    assert updated_c1.content == "Định luật II Newton: Gia tốc a = F / m"
    assert updated_c1.metadata_["formula"] == "a = F/m"

    # 7. Eager load document with chunks
    doc_with_chunks = await doc_repo.get_document_with_chunks(doc.document_id)
    assert doc_with_chunks is not None
    assert len(doc_with_chunks.chunks) == 3

    # 8. Delete single chunk
    deleted_c0 = await chunk_repo.delete_chunk_by_id(chunk0.chunk_id)
    assert deleted_c0 is True
    assert await chunk_repo.get_chunk_by_id(chunk0.chunk_id) is None
    assert await chunk_repo.count_chunks_by_document(doc.document_id) == 2

    # 9. Delete all chunks of document
    deleted_count = await chunk_repo.delete_chunks_by_document(doc.document_id)
    assert deleted_count == 2
    assert await chunk_repo.count_chunks_by_document(doc.document_id) == 0

