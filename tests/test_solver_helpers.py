"""Регрессионные тесты вспомогательной логики оптимизатора."""

import copy
import unittest
from pathlib import Path

from solver import (
    AvailabilityInterval,
    Courier,
    Instance,
    daily_patterns,
    score_solution,
    validate_instance_data,
)


class InstanceValidationTests(unittest.TestCase):
    def setUp(self):
        self.data = {
            "instance_id": "test",
            "darkstore": {"open": 7, "close": 24},
            "demand": [0] * 17,
            "couriers": [
                {
                    "id": 1,
                    "availability": [{"start": 8, "end": 12}],
                    "max_work_hours": 4,
                    "rating": 2,
                    "is_newcomer": False,
                    "is_watch": False,
                }
            ],
            "weights": {
                "shortage": 80,
                "surplus": 20,
                "rating": 1,
                "newcomer_hours": 6,
            },
        }

    def test_valid_instance_is_accepted(self):
        validate_instance_data(self.data, Path("test.json"))

    def test_duplicate_courier_ids_are_rejected(self):
        data = copy.deepcopy(self.data)
        data["couriers"].append(copy.deepcopy(data["couriers"][0]))
        with self.assertRaisesRegex(ValueError, "повторяется"):
            validate_instance_data(data, Path("test.json"))

    def test_boolean_is_not_accepted_as_integer(self):
        data = copy.deepcopy(self.data)
        data["demand"][0] = True
        with self.assertRaisesRegex(ValueError, "demand\\[0\\]"):
            validate_instance_data(data, Path("test.json"))

    def test_mandatory_watch_hours_must_fit_daily_limit(self):
        data = copy.deepcopy(self.data)
        courier = data["couriers"][0]
        courier["is_watch"] = True
        courier["max_work_hours"] = 3
        with self.assertRaisesRegex(ValueError, "обязательные смены"):
            validate_instance_data(data, Path("test.json"))


class ScheduleHelperTests(unittest.TestCase):
    def test_daily_patterns_respect_total_daily_limit(self):
        courier = Courier(
            id=1,
            availability=(
                AvailabilityInterval(7, 12),
                AvailabilityInterval(14, 19),
            ),
            max_work_hours=5,
            rating=1,
            is_newcomer=False,
            is_watch=False,
        )

        patterns = list(daily_patterns(courier))

        self.assertTrue(patterns)
        for pattern, hours in patterns:
            self.assertLessEqual(hours, courier.max_work_hours)
            self.assertLessEqual(len(pattern), 2)
            for start, end in pattern:
                self.assertTrue(
                    (7 <= start < end <= 12)
                    or (14 <= start < end <= 19)
                )

    def test_objective_matches_task_example(self):
        instance = Instance(
            id="inst_0014",
            opens_at=7,
            closes_at=24,
            demand=(0, 1, 1, 2, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0),
            couriers=(
                Courier(
                    17,
                    (AvailabilityInterval(8, 12), AvailabilityInterval(14, 18)),
                    7,
                    2,
                    False,
                    False,
                ),
                Courier(
                    23, (AvailabilityInterval(10, 16),), 6, 3, True, False
                ),
                Courier(
                    42,
                    (AvailabilityInterval(8, 11), AvailabilityInterval(13, 17)),
                    7,
                    1,
                    False,
                    True,
                ),
            ),
            shortage_weight=80,
            surplus_weight=20,
            rating_weight=1,
            newcomer_bonus=6,
        )
        shifts = [
            {"courier_id": 17, "start": 14, "end": 18},
            {"courier_id": 23, "start": 10, "end": 16},
            {"courier_id": 42, "start": 8, "end": 11},
            {"courier_id": 42, "start": 13, "end": 17},
        ]

        self.assertEqual(score_solution(instance, shifts), 57)


if __name__ == "__main__":
    unittest.main()
