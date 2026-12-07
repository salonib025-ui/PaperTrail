import pytest

from conftest import PDF, FakeStore
from papertrail.service import DocumentError, NoDocumentsError, PaperTrailService, safe_filename


def test_safe_filename_drops_folders_and_odd_characters_and_requires_pdf():
    assert safe_filename("C:\\Users\\me\\My Paper (v2).pdf") == "My Paper _v2_.pdf"
    assert safe_filename("../../etc/passwd.pdf") == "passwd.pdf"
    for bad in ("notes.txt", ".pdf", "", "paper.pdf.exe"):
        with pytest.raises(DocumentError):
            safe_filename(bad)


def test_upload_indexes_the_document(make_service):
    service = make_service()
    result = service.add_pdf("a.pdf", PDF + b"kinase inhibitors block EGFR")
    assert result == {"document": "a.pdf", "replaced": False, "chunks": 1, "total_chunks": 1, "documents": 1}
    assert service.documents() == [{"name": "a.pdf", "chunks": 1, "last_page": 1}]


def test_uploading_the_same_name_replaces_it(make_service):
    service = make_service()
    service.add_pdf("a.pdf", PDF + b"first version")
    result = service.add_pdf("a.pdf", PDF + b"second version")
    assert result["replaced"] is True and result["documents"] == 1


def test_bad_uploads_are_rejected_and_leave_no_trace(make_service, tmp_path):
    service = make_service()
    with pytest.raises(DocumentError):
        service.add_pdf("a.pdf", b"not a pdf at all")
    with pytest.raises(DocumentError):
        service.add_pdf("a.pdf", PDF)                      # no extractable text
    with pytest.raises(DocumentError):
        service.add_pdf("a.pdf", PDF + b"BROKEN file")     # unreadable
    assert not (tmp_path / "papers" / "a.pdf").exists()
    assert service.documents() == []


def test_a_failed_replacement_restores_the_previous_file(make_service, tmp_path):
    service = make_service()
    service.add_pdf("a.pdf", PDF + b"good content")
    with pytest.raises(DocumentError):
        service.add_pdf("a.pdf", PDF + b"BROKEN")
    assert b"good content" in (tmp_path / "papers" / "a.pdf").read_bytes()
    assert service.documents()[0]["name"] == "a.pdf"


def test_ask_needs_documents(make_service):
    with pytest.raises(NoDocumentsError):
        make_service().ask("What is EGFR?")


def test_ask_returns_answer_citations_and_passages(make_service):
    service = make_service()
    service.add_pdf("a.pdf", PDF + b"kinase inhibitors block EGFR signalling")
    result = service.ask("which kinase inhibitors block EGFR signalling")
    assert result["answered"] is True
    assert result["citations"] == [{"marker": "S1", "doc": "a.pdf", "page": 1}]
    assert result["passages"][0]["marker"] == "S1" and result["passages"][0]["doc"] == "a.pdf"
    assert result["mode"] == "hybrid" and result["model"] == "fake-llm"


def test_removing_the_last_document_empties_the_index(make_service):
    service = make_service()
    service.add_pdf("a.pdf", PDF + b"alpha beta")
    service.remove_document("a.pdf")
    assert service.documents() == []
    with pytest.raises(NoDocumentsError):
        service.ask("alpha beta")
    with pytest.raises(FileNotFoundError):
        service.remove_document("a.pdf")


def test_a_new_service_loads_the_saved_index(make_service):
    first = make_service()
    first.add_pdf("a.pdf", PDF + b"alpha beta gamma")
    second = make_service()
    assert second.documents() == first.documents()


def test_questions_are_logged_and_the_history_is_readable(make_service):
    store = FakeStore()
    service = make_service(store=store)
    service.add_pdf("a.pdf", PDF + b"alpha beta gamma")
    service.ask("alpha beta gamma")
    assert store.synced == 1 and store.logged == [("alpha beta gamma", "hybrid", "fake-llm")]
    assert service.history()[0]["asked_at"] == "2026-12-07T10:00:00"
    assert make_service().history() == []  # no store -> empty history


def test_a_broken_database_never_breaks_uploading_or_answering(make_service):
    service = make_service(store=FakeStore(fail=True))
    service.add_pdf("a.pdf", PDF + b"alpha beta gamma")
    assert service.ask("alpha beta gamma")["answered"] is True


def test_invalid_modes_are_rejected(make_service, tmp_path):
    with pytest.raises(ValueError):
        make_service(mode="magic")
    with pytest.raises(ValueError):
        make_service(mode="rerank")  # needs a reranker
