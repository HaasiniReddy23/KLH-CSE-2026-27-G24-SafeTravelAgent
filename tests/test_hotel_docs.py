import pytest

from src.rag.build_hotel_docs import build
from src.rag.embedder import Embedder
from src.rag.hotel_router import HotelRouter
from src.rag.vector_store import VectorStore
from src.rag.chunker import chunk_documents
from src.rag.loader import load_documents

HOTEL = {
    "name": "Test Stay", "city": "Udaipur", "state": float("nan"), "locality": "nan", "property_type": "Hotel",
    "star_rating": 3, "review_score": float("nan"), "room_types": ["nan"], "amenities": ["{{value}}", "Parking"],
    "policies": {
        "check_in_time": "14:00", "check_out_time": "12:00", "minimum_checkin_age": 18,
        "pets_allowed": False, "couple_friendly": True, "smoking_policy": "No smoking.",
        "cancellation": {"free_cancellation_hours_before_checkin": 24,
                         "penalty_after_deadline": "One night.", "no_show_penalty": "Full amount."},
        "id_proof": {"accepted_ids": ["Passport"], "pan_card_accepted": False},
        "children_and_extra_beds": {"children_stay_free_under_age": 5, "extra_bed_charge_per_night": 1000},
    },
}


def test_junk_is_removed_and_every_chunk_names_its_hotel(tmp_path):
    assert build([HOTEL], tmp_path) == 1
    chunks = chunk_documents(load_documents(tmp_path))
    assert len(chunks) == 2
    for chunk in chunks:
        assert "Test Stay" in chunk.text
        assert "nan" not in chunk.text.lower().split() and "{{value}}" not in chunk.text


def test_policy_is_labelled_as_sample(tmp_path):
    build([HOTEL], tmp_path)
    assert any(c.text.startswith("SAMPLE POLICY") for c in chunk_documents(load_documents(tmp_path)))


def test_two_hotels_with_the_same_name_do_not_overwrite(tmp_path):
    build([HOTEL, HOTEL], tmp_path)
    assert len(list(tmp_path.glob("*.txt"))) == 4


def router_for(tmp_path, hotels):
    build(hotels, tmp_path / "hotels")
    core = tmp_path / "core"
    core.mkdir()
    (core / "a.txt").write_text("Hotel Sunrise Goa policy. Refunds and booking terms.", encoding="utf-8")
    return HotelRouter(tmp_path / "hotels", core)


def test_a_named_hotel_searches_only_its_own_files(tmp_path):
    router = router_for(tmp_path, [HOTEL, {**HOTEL, "name": "Other Palace"}])
    assert router.where("Are pets allowed at TEST STAY, Udaipur?")["source"]["$in"] == [
        "udaipur_test_stay_info.txt", "udaipur_test_stay_policy.txt"]


def test_other_questions_hide_the_extra_hotels(tmp_path):
    router = router_for(tmp_path, [HOTEL])
    assert len(router.where("What are the refund terms?")["source"]["$nin"]) == 2


def test_a_new_city_opens_that_citys_files(tmp_path):
    router = router_for(tmp_path, [HOTEL])
    assert router.where("any hotels in udaipur?")["source"]["$nin"] == []


def test_chroma_search_obeys_the_router(tmp_path):
    pytest.importorskip("chromadb")

    class Flat(Embedder):
        def embed_passages(self, texts):
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, text):
            return [1.0, 0.0]

    router = router_for(tmp_path, [HOTEL, {**HOTEL, "name": "Other Palace"}])
    store = VectorStore(Flat(), tmp_path / "index")
    store.router = router
    store.rebuild(chunk_documents(load_documents(tmp_path / "hotels") + load_documents(tmp_path / "core")))
    assert {r.source for r in store.search("pets at Other Palace?", 3)} == {
        "udaipur_other_palace_info.txt", "udaipur_other_palace_policy.txt"}
    assert {r.source for r in store.search("refund terms", 3)} == {"a.txt"}
