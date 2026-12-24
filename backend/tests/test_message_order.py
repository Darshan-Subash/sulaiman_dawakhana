import asyncio
import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from backend.core.database.repositories import MessageRepository


class FakeMessages:
    """Stores times to the millisecond, as MongoDB does."""

    def __init__(self):
        self.documents = []

    def insert_one(self, document):
        stored = dict(document)
        at = stored["created_at"]
        stored["created_at"] = at.replace(microsecond=at.microsecond // 1000 * 1000)
        stored["_id"] = len(self.documents)
        self.documents.append(stored)
        return SimpleNamespace(inserted_id=stored["_id"])

    def find_one(self, query, sort=None):
        found = [d for d in self.documents if d["conversation_id"] == query["conversation_id"]]
        return max(found, key=lambda d: (d["created_at"], d["_id"])) if found else None


class MessageOrderTest(unittest.TestCase):
    def test_reply_saved_in_the_same_millisecond_comes_after_the_question(self):
        collection = FakeMessages()
        repository = MessageRepository({"messages": collection})
        at = datetime(2026, 12, 23, 17, 10, 0, 123400, tzinfo=timezone.utc)

        async def save():
            await repository.insert({"conversation_id": "c", "role": "user", "created_at": at})
            return await repository.insert(
                {"conversation_id": "c", "role": "assistant", "created_at": at + timedelta(microseconds=300)}
            )

        reply = asyncio.run(save())

        question_at, reply_at = (d["created_at"] for d in collection.documents)
        self.assertLess(question_at, reply_at)
        self.assertEqual(reply["created_at"], reply_at)


if __name__ == "__main__":
    unittest.main()
