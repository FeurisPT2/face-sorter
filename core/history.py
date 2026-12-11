import json
import os
import threading
import time
from pathlib import Path

MAX_HISTORY_EVENTS = 1000


class HistoryStore:
    def __init__(self, filepath):
        self.filepath = Path(filepath)
        self.filepath.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._ensure_file()

    def _write_events(self, events):
        tmp_path = self.filepath.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(events, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.filepath)

    def _read_events(self):
        self._ensure_file()
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _ensure_file(self):
        if not self.filepath.exists() or self.filepath.stat().st_size == 0:
            self._write_events([])

    def add_event(self, event_type, details):
        """Adds a new historical event atomically with a unique monotonic ID."""
        with self._lock:
            events = self._read_events()
            now_ms = int(time.time() * 1000)
            max_existing = max((int(e.get("id", 0)) for e in events if isinstance(e, dict)), default=0)
            event_id = max(now_ms, max_existing + 1)

            new_event = {
                "id": event_id,
                "timestamp": int(time.time()),
                "event_type": event_type,
                "details": details,
            }
            events.insert(0, new_event)  # Prepend for newest-first order
            if len(events) > MAX_HISTORY_EVENTS:
                events = events[:MAX_HISTORY_EVENTS]

            self._write_events(events)
            return new_event

    def get_all_events(self):
        """Returns all events."""
        with self._lock:
            return self._read_events()

    def clear_history(self):
        """Clears all historical events."""
        with self._lock:
            self._write_events([])

    def delete_event(self, event_id):
        """Deletes a historical event by ID."""
        with self._lock:
            events = self._read_events()
            filtered_events = [e for e in events if e.get("id") != event_id]
            deleted = len(events) != len(filtered_events)
            if deleted:
                self._write_events(filtered_events)
            return deleted
