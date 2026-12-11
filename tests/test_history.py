from core.history import HistoryStore, MAX_HISTORY_EVENTS


def test_history_unique_ids_and_single_delete(tmp_path):
    store = HistoryStore(tmp_path / "history.json")

    e1 = store.add_event("rename", {"new_name": "A"})
    e2 = store.add_event("rename", {"new_name": "B"})
    e3 = store.add_event("rename", {"new_name": "C"})

    assert len({e1["id"], e2["id"], e3["id"]}) == 3
    assert e1["id"] < e2["id"] < e3["id"]

    assert store.delete_event(e2["id"]) is True
    remaining = store.get_all_events()
    assert [e["id"] for e in remaining] == [e3["id"], e1["id"]]


def test_history_caps_at_max_events(tmp_path):
    store = HistoryStore(tmp_path / "history.json")
    for i in range(MAX_HISTORY_EVENTS + 25):
        store.add_event("move", {"idx": i})

    events = store.get_all_events()
    assert len(events) == MAX_HISTORY_EVENTS
    assert events[0]["details"]["idx"] == MAX_HISTORY_EVENTS + 24
