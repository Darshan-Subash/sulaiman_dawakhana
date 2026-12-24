import unittest
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from pymongo import ReturnDocument

from backend.core.database.repositories import ConversationRepository
from backend.core.database.schema import COLLECTED_VALUE_FIELDS
from backend.shared.preprocessing.text_preprocessing import MIN_VALUES_FOR_PREDICTION


class ConversationCollectedValuesTests(unittest.IsolatedAsyncioTestCase):
    async def test_get_returns_saved_values_or_empty_when_absent(self) -> None:
        collection = MagicMock()
        collection.find_one = AsyncMock(
            return_value={
                "conversation_id": "conv_1",
                "collected_values": {"age": 42, "confirmation_status": "collecting"},
            }
        )
        repository = ConversationRepository({"conversations": collection})

        values = await repository.get_collected_values("conv_1")

        self.assertEqual(
            values,
            {"age": 42, "confirmation_status": "collecting"},
        )
        collection.find_one.assert_awaited_once_with({"conversation_id": "conv_1"})

        collection.find_one.reset_mock()
        collection.find_one.return_value = {"conversation_id": "conv_2"}
        self.assertEqual(await repository.get_collected_values("conv_2"), {})

    async def test_merge_uses_atomic_dotted_sets_and_computes_status(self) -> None:
        saved_values = {
            "age": 42,
            "confirmation_status": "awaiting_confirmation",
        }
        collection = MagicMock()
        collection.find_one_and_update = AsyncMock(
            return_value={"collected_values": saved_values}
        )
        repository = ConversationRepository({"conversations": collection})

        result = await repository.merge_collected_values("conv_1", {"age": 42})

        self.assertEqual(result, saved_values)
        collection.find_one_and_update.assert_awaited_once()
        args, kwargs = collection.find_one_and_update.await_args
        self.assertEqual(args[0], {"conversation_id": "conv_1"})
        pipeline = args[1]
        self.assertEqual(
            pipeline[0]["$set"]["collected_values.age"],
            {"$literal": 42},
        )
        self.assertEqual(
            set(pipeline[0]["$set"]),
            {"collected_values.age", "updated_at"},
        )
        self.assertIsInstance(pipeline[0]["$set"]["updated_at"], datetime)
        self.assertEqual(kwargs["return_document"], ReturnDocument.AFTER)

        status_expression = pipeline[1]["$set"][
            "collected_values.confirmation_status"
        ]
        self.assertEqual(
            status_expression["$cond"][1:],
            ["awaiting_confirmation", "collecting"],
        )
        counted, minimum = status_expression["$cond"][0]["$gte"]
        self.assertEqual(len(counted["$add"]), len(COLLECTED_VALUE_FIELDS))
        self.assertEqual(minimum, MIN_VALUES_FOR_PREDICTION)
        self.assertIn(
            "$collected_values.sex",
            str(status_expression["$cond"][0]),
        )

    async def test_merge_awaits_async_find_one_and_update(self) -> None:
        collection = MagicMock()
        collection.find_one_and_update = AsyncMock(
            return_value={
                "collected_values": {
                    "age": 42,
                    "confirmation_status": "collecting",
                }
            }
        )
        repository = ConversationRepository({"conversations": collection})

        result = await repository.merge_collected_values("conv_1", {"age": 42})

        self.assertEqual(result["age"], 42)
        collection.find_one_and_update.assert_awaited_once()

    async def test_confirm_is_conditional_and_updates_timestamp(self) -> None:
        collection = MagicMock()
        collection.update_one = AsyncMock(
            return_value=SimpleNamespace(matched_count=1)
        )
        repository = ConversationRepository({"conversations": collection})

        confirmed = await repository.confirm_collected_values("conv_1")

        self.assertTrue(confirmed)
        collection.update_one.assert_awaited_once()
        query, update = collection.update_one.await_args.args
        self.assertEqual(
            query,
            {
                "conversation_id": "conv_1",
                "collected_values.confirmation_status": "awaiting_confirmation",
            },
        )
        self.assertEqual(
            update["$set"]["collected_values.confirmation_status"],
            "confirmed",
        )
        self.assertIsInstance(update["$set"]["updated_at"], datetime)

    async def test_confirm_returns_false_when_status_no_longer_matches(self) -> None:
        collection = MagicMock()
        collection.update_one = AsyncMock(
            return_value=SimpleNamespace(matched_count=0)
        )
        repository = ConversationRepository({"conversations": collection})

        self.assertFalse(await repository.confirm_collected_values("conv_1"))

    async def test_reset_confirmation_recomputes_status_atomically(self) -> None:
        collection = MagicMock()
        collection.update_one = AsyncMock(
            return_value=SimpleNamespace(matched_count=1)
        )
        repository = ConversationRepository({"conversations": collection})

        reset = await repository.reset_confirmation("conv_1")

        self.assertTrue(reset)
        collection.update_one.assert_awaited_once()
        query, pipeline = collection.update_one.await_args.args
        self.assertEqual(query, {"conversation_id": "conv_1"})
        update_set = pipeline[0]["$set"]
        status_expression = update_set["collected_values.confirmation_status"]
        self.assertEqual(
            status_expression["$cond"][1:],
            ["awaiting_confirmation", "collecting"],
        )
        counted, minimum = status_expression["$cond"][0]["$gte"]
        self.assertEqual(len(counted["$add"]), len(COLLECTED_VALUE_FIELDS))
        self.assertEqual(minimum, MIN_VALUES_FOR_PREDICTION)
        self.assertIsInstance(update_set["updated_at"], datetime)

    async def test_merge_rejects_non_feature_fields_without_writing(self) -> None:
        collection = MagicMock()
        collection.find_one_and_update = AsyncMock()
        repository = ConversationRepository({"conversations": collection})

        with self.assertRaisesRegex(ValueError, "Unsupported"):
            await repository.merge_collected_values(
                "conv_1", {"confirmation_status": "confirmed"}
            )

        collection.find_one_and_update.assert_not_awaited()

    async def test_merge_raises_when_conversation_does_not_exist(self) -> None:
        collection = MagicMock()
        collection.find_one_and_update = AsyncMock(return_value=None)
        repository = ConversationRepository({"conversations": collection})

        with self.assertRaisesRegex(LookupError, "Conversation not found"):
            await repository.merge_collected_values("missing", {"age": 42})


if __name__ == "__main__":
    unittest.main()
