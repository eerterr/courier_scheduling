"""Планирование смен курьеров с доказуемой нижней оценкой."""

# ИМПОРТЫ
import argparse
import csv
import json
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import accumulate, product
from math import floor, isfinite
from pathlib import Path
from typing import Iterator, Optional, TypedDict

from ortools.linear_solver.pywraplp import Constraint, Solver, Variable


# НАСТРОЙКИ
REGULAR_SHIFT_MIN = 4
NEWCOMER_SHIFT_MIN = 8
WATCH_SHIFT_MIN = 12

TIME_LIMIT_SECONDS = 60
TIME_RESERVE_SECONDS = 0.5
LP_TIME_LIMIT_SECONDS = 3.0
REDUCED_SCIP_TIME_LIMIT_SECONDS = 4.0
DUAL_PRICE_SCALE = 1_000_000
INTEGER_TOLERANCE = 1e-6
NUM_SEARCH_WORKERS = 1
RANDOM_SEED = 42

REPORT_COLUMNS = ("instance", "ub", "lb", "gap", "time_seconds")

SOLVER_STATUS = {
    Solver.OPTIMAL: "OPTIMAL",
    Solver.FEASIBLE: "FEASIBLE",
    Solver.INFEASIBLE: "INFEASIBLE",
    Solver.UNBOUNDED: "UNBOUNDED",
    Solver.ABNORMAL: "ABNORMAL",
    Solver.MODEL_INVALID: "MODEL_INVALID",
    Solver.NOT_SOLVED: "NOT_SOLVED",
}

# МОДЕЛИ ДАННЫХ
# Смена задаётся полуоткрытым интервалом [start, end), где end не входит в покрытие
Shift = tuple[int, int]
Pattern = tuple[Shift, ...]


class AssignedShift(TypedDict):
    """Одна смена с идентификатором курьера в выходном JSON."""

    courier_id: int
    start: int
    end: int


@dataclass(frozen=True)
class AvailabilityInterval:
    """Границы одного интервала доступности курьера."""

    start: int
    end: int

    @property
    def duration(self) -> int:
        """Вернуть длину интервала в часах."""
        return self.end - self.start


@dataclass(frozen=True)
class Courier:
    """Доступность, дневной лимит и данные для расчёта стоимости."""

    id: int
    availability: tuple[AvailabilityInterval, ...]
    max_work_hours: int
    rating: int
    is_newcomer: bool
    is_watch: bool

    @property
    def min_shift_hours(self) -> int:
        """Вернуть норматив смены с учётом статуса курьера."""
        if self.is_watch:
            return WATCH_SHIFT_MIN
        return NEWCOMER_SHIFT_MIN if self.is_newcomer else REGULAR_SHIFT_MIN

    def minimum_for(self, interval: AvailabilityInterval) -> int:
        """Ограничить норматив длиной интервала."""
        return min(self.min_shift_hours, interval.duration)

    @property
    def total_available_hours(self) -> int:
        """Посчитать часы во всех интервалах."""
        return sum(interval.duration for interval in self.availability)

    @property
    def mandatory_work_hours(self) -> int:
        """Посчитать часы обязательных смен."""
        if not self.is_watch:
            return 0
        return sum(
            self.minimum_for(interval) for interval in self.availability
        )


@dataclass(frozen=True)
class Instance:
    """Почасовой спрос, курьеры и веса для одного дня."""

    id: str
    opens_at: int
    closes_at: int
    demand: tuple[int, ...]
    couriers: tuple[Courier, ...]
    shortage_weight: int
    surplus_weight: int
    rating_weight: int
    newcomer_bonus: int

    def hourly_cost(self, courier: Courier) -> int:
        """Рассчитать цену часа с учётом бонуса новичка."""
        bonus = self.newcomer_bonus if courier.is_newcomer else 0
        return self.rating_weight * courier.rating - bonus


@dataclass(frozen=True)
class CourierGroup:
    """Взаимозаменяемые курьеры и их варианты расписания."""

    courier_ids: tuple[int, ...]
    required: bool
    hourly_cost: int
    # Для каждого расписания храним смены и суммарную длительность в часах
    patterns: tuple[tuple[Pattern, int], ...]


@dataclass
class AssignmentGroup:
    """Соответствие расписаний группы переменным модели."""

    group: CourierGroup
    # Порядок переменных совпадает с порядком расписаний в group.patterns
    variables: list[Variable]


@dataclass(frozen=True)
class Schedule:
    """Допустимое расписание и его целочисленная оценка."""

    shifts: list[AssignedShift]
    score: int

    def better_of(self, other: Optional["Schedule"]) -> "Schedule":
        """Выбрать расписание с меньшей оценкой."""
        return (
            other if other is not None and other.score < self.score else self
        )


@dataclass(frozen=True)
class Relaxation:
    """Граница LP, целое решение при наличии и сокращённые группы."""

    lower_bound: int
    schedule: Optional[Schedule]
    reduced_groups: list[CourierGroup]


# ЧТЕНИЕ И ВАЛИДАЦИЯ ИНСТАНСА
def validate_instance_data(data: dict, source: Path) -> None:
    """Проверить входной JSON по ограничениям технического задания."""
    def require_integer(
        value: object,
        field: str,
        minimum: Optional[int] = None,
        maximum: Optional[int] = None,
    ) -> None:
        valid = type(value) is int
        if minimum is not None:
            valid = valid and value >= minimum
        if maximum is not None:
            valid = valid and value <= maximum
        if not valid:
            limits = []
            if minimum is not None:
                limits.append(f">= {minimum}")
            if maximum is not None:
                limits.append(f"<= {maximum}")
            suffix = f" ({', '.join(limits)})" if limits else ""
            raise ValueError(f"{source}: {field} должен быть целым числом{suffix}")

    if not isinstance(data, dict):
        raise ValueError(f"{source}: корень JSON должен быть объектом")

    instance_id = data.get("instance_id")
    if not isinstance(instance_id, str) or not instance_id:
        raise ValueError(f"{source}: instance_id должен быть непустой строкой")

    store = data.get("darkstore")
    if not isinstance(store, dict):
        raise ValueError(f"{source}: darkstore должен быть объектом")
    opening = store.get("open")
    closing = store.get("close")
    require_integer(opening, "darkstore.open", 0, 23)
    require_integer(closing, "darkstore.close", opening + 1, 24)

    demand = data.get("demand")
    if not isinstance(demand, list) or len(demand) != closing - opening:
        raise ValueError(
            f"{source}: demand должен содержать close - open элементов"
        )
    for index, need in enumerate(demand):
        require_integer(need, f"demand[{index}]", 0)

    weights = data.get("weights")
    if not isinstance(weights, dict):
        raise ValueError(f"{source}: weights должен быть объектом")
    for field in ("shortage", "surplus", "rating", "newcomer_hours"):
        require_integer(weights.get(field), f"weights.{field}", 0)

    records = data.get("couriers")
    if not isinstance(records, list):
        raise ValueError(f"{source}: couriers должен быть массивом")

    seen_ids = set()
    for index, record in enumerate(records):
        label = f"couriers[{index}]"
        if not isinstance(record, dict):
            raise ValueError(f"{source}: {label} должен быть объектом")

        courier_id = record.get("id")
        require_integer(courier_id, f"{label}.id", 0)
        if courier_id in seen_ids:
            raise ValueError(f"{source}: повторяется {label}.id={courier_id}")
        seen_ids.add(courier_id)

        require_integer(record.get("max_work_hours"), f"{label}.max_work_hours", 0, 24)
        require_integer(record.get("rating"), f"{label}.rating")
        for field in ("is_newcomer", "is_watch"):
            if type(record.get(field)) is not bool:
                raise ValueError(f"{source}: {label}.{field} должен быть bool")

        availability = record.get("availability")
        if not isinstance(availability, list) or not availability:
            raise ValueError(
                f"{source}: {label}.availability должен быть непустым массивом"
            )

        last_end = opening - 1
        mandatory_hours = 0
        for interval_index, interval in enumerate(availability):
            interval_label = f"{label}.availability[{interval_index}]"
            if not isinstance(interval, dict):
                raise ValueError(f"{source}: {interval_label} должен быть объектом")
            start = interval.get("start")
            end = interval.get("end")
            require_integer(start, f"{interval_label}.start", last_end + 1, closing - 1)
            require_integer(end, f"{interval_label}.end", start + 1, closing)
            last_end = end

            if record["is_watch"]:
                mandatory_hours += min(WATCH_SHIFT_MIN, end - start)

        if mandatory_hours > record["max_work_hours"]:
            raise ValueError(
                f"{source}: обязательные смены курьера {courier_id} "
                "превышают max_work_hours"
            )


def load_instance(path: Path) -> Instance:
    """Прочитать входной JSON и собрать данные одного дня."""
    data = json.loads(path.read_text(encoding="utf-8"))
    validate_instance_data(data, path)

    couriers = tuple(
        Courier(
            id=record["id"],
            availability=tuple(
                AvailabilityInterval(interval["start"], interval["end"])
                for interval in record["availability"]
            ),
            max_work_hours=record["max_work_hours"],
            rating=record["rating"],
            is_newcomer=record["is_newcomer"],
            is_watch=record["is_watch"],
        )
        for record in data["couriers"]
    )
    store = data["darkstore"]
    weights = data["weights"]
    return Instance(
        id=data["instance_id"],
        opens_at=store["open"],
        closes_at=store["close"],
        demand=tuple(data["demand"]),
        couriers=couriers,
        shortage_weight=weights["shortage"],
        surplus_weight=weights["surplus"],
        rating_weight=weights["rating"],
        newcomer_bonus=weights["newcomer_hours"],
    )


# ДНЕВНЫЕ РАСПИСАНИЯ
def possible_shifts(
    interval: AvailabilityInterval, minimum: int, limit: int
) -> Iterator[Shift]:
    """Перебрать допустимые смены в интервале."""
    for start in range(interval.start, interval.end - minimum + 1):
        for end in range(
            start + minimum, min(interval.end, start + limit) + 1
        ):
            yield start, end


def daily_patterns(courier: Courier) -> Iterator[tuple[Pattern, int]]:
    """Перебрать дневные расписания с их длительностью."""
    if len(courier.availability) == 1:
        interval = courier.availability[0]
        minimum = courier.minimum_for(interval)
        for start, end in possible_shifts(
            interval, minimum, courier.max_work_hours
        ):
            yield ((start, end),), end - start
        return

    choices_by_interval: list[list[Optional[Shift]]] = []

    # Для вахтовика заранее резервируем минимальную смену в каждом интервале
    # Предел текущей смены включает её минимум и свободный остаток дневного лимита
    unallocated_hours = courier.max_work_hours - courier.mandatory_work_hours
    for interval in courier.availability:
        minimum = courier.minimum_for(interval)
        limit = (
            unallocated_hours + minimum
            if courier.is_watch
            else unallocated_hours
        )
        choices: list[Optional[Shift]] = list(
            possible_shifts(interval, minimum, limit)
        )
        if not courier.is_watch:
            choices.append(None)
        choices_by_interval.append(choices)

    # После выбора смен по интервалам проверяем общий дневной лимит
    # Пустой день соответствует неназначенному курьеру в необязательной группе
    for selection in product(*choices_by_interval):
        pattern = tuple(shift for shift in selection if shift is not None)
        hours = sum(end - start for start, end in pattern)
        if pattern and hours <= courier.max_work_hours:
            yield pattern, hours


def group_couriers(instance: Instance) -> list[CourierGroup]:
    """Объединить курьеров с общими вариантами смен."""
    # При одинаковых допустимых сменах, обязательности и цене часа курьеры взаимозаменяемы.
    # Для всей группы достаточно хранить количество назначений на каждый вариант
    grouped = defaultdict(list)
    for courier in instance.couriers:
        key = (
            courier.availability,
            courier.max_work_hours,
            courier.min_shift_hours,
            courier.is_watch,
            instance.hourly_cost(courier),
        )
        grouped[key].append(courier)

    return [
        CourierGroup(
            courier_ids=tuple(courier.id for courier in couriers),
            required=couriers[0].is_watch,
            hourly_cost=instance.hourly_cost(couriers[0]),
            patterns=tuple(daily_patterns(couriers[0])),
        )
        for couriers in grouped.values()
    ]


# ПОСТРОЕНИЕ МОДЕЛИ
def build_model(
    model: Solver,
    instance: Instance,
    groups: list[CourierGroup],
    *,
    relaxed: bool = False,
) -> tuple[list[AssignmentGroup], list[Constraint]]:
    """Добавить переменные назначений и почасовые балансы."""
    objective = model.Objective()
    objective.SetMinimization()

    # Назначенные курьеры + дефицит − профицит = спрос для каждого часа
    # Эти ограничения связывают дневные расписания разных групп
    opening = instance.opens_at
    day_length = instance.closes_at - opening
    balance = [
        model.Constraint(need, need) for need in instance.demand[:day_length]
    ]
    new_assignment = model.NumVar if relaxed else model.IntVar

    assignments = []
    for group in groups:
        count = len(group.courier_ids)

        # Для вахтовиков назначаем всех курьеров группы
        # Для остальных достаточно верхнего лимита
        group_limit = model.Constraint(count if group.required else 0, count)
        variables = []
        for pattern, hours in group.patterns:
            assigned = new_assignment(0, count, "")
            group_limit.SetCoefficient(assigned, 1)
            objective.SetCoefficient(assigned, group.hourly_cost * hours)

            # Один экземпляр расписания добавляет одного курьера в каждый покрытый час
            for start, end in pattern:
                for hour_balance in balance[start - opening : end - opening]:
                    hour_balance.SetCoefficient(assigned, 1)
            variables.append(assigned)
        assignments.append(AssignmentGroup(group, variables))

    courier_count = len(instance.couriers)
    infinity = model.infinity()

    # В LP оставляем дефицит и профицит неограниченными сверху
    # Тогда двойственная цена часа лежит между минусом штрафа профицита и штрафом дефицита
    for constraint, need in zip(balance, instance.demand):
        shortage = model.NumVar(0, infinity if relaxed else need, "")
        surplus_limit = infinity if relaxed else max(0, courier_count - need)
        surplus = model.NumVar(0, surplus_limit, "")
        constraint.SetCoefficient(shortage, 1)
        constraint.SetCoefficient(surplus, -1)
        objective.SetCoefficient(shortage, instance.shortage_weight)
        objective.SetCoefficient(surplus, instance.surplus_weight)

    return assignments, balance


# ВОССТАНОВЛЕНИЕ И ОЦЕНКА РАСПИСАНИЯ
def extract_solution(
    assignments: list[AssignmentGroup],
) -> Optional[list[AssignedShift]]:
    """Восстановить смены из целочисленных назначений."""
    shifts: list[AssignedShift] = []
    for assignment in assignments:
        group = assignment.group
        capacity = len(group.courier_ids)
        unassigned = iter(group.courier_ids)
        assigned = 0
        for (pattern, _), variable in zip(
            group.patterns, assignment.variables
        ):
            value = variable.solution_value()

            # Округление убирает только численный шум около целого значения
            # Восстановление смен требует целого числа курьеров на вариант
            count = round(value)
            if abs(value - count) > INTEGER_TOLERANCE or count < 0:
                return None
            assigned += count
            if assigned > capacity:
                return None
            # Берём очередной свободный id внутри группы и назначаем ему все смены варианта
            for _ in range(count):
                courier_id = next(unassigned)
                for start, end in pattern:
                    shifts.append(
                        {"courier_id": courier_id, "start": start, "end": end}
                    )
        if group.required and assigned != capacity:
            return None
    return shifts


def fallback_solution(instance: Instance) -> tuple[list[AssignedShift], int]:
    """Построить резервное расписание и нижнюю оценку."""
    shifts: list[AssignedShift] = []
    lower_bound = 0
    for courier in instance.couriers:
        min_hours = courier.mandatory_work_hours
        max_hours = min(courier.max_work_hours, courier.total_available_hours)
        if min_hours > max_hours:
            raise ValueError(
                f"{instance.id} — обязательные смены превышают лимит "
                f"курьера {courier.id}"
            )

        # Линейная стоимость часов минимальна на одной из границ допустимого диапазона
        # При отрицательной цене выгоднее больше часов, при положительной - меньше
        # -> Сумма этих минимумов даёт нижнюю оценку, поскольку штрафы покрытия неотрицательны
        hourly_cost = instance.hourly_cost(courier)
        lower_bound += min(hourly_cost * min_hours, hourly_cost * max_hours)

        # Резервное расписание покрывает обязательства минимальными сменами вахтовиков
        if courier.is_watch:
            for interval in courier.availability:
                start = interval.start
                end = start + courier.minimum_for(interval)
                shifts.append(
                    {"courier_id": courier.id, "start": start, "end": end}
                )
    return shifts, lower_bound


def score_solution(instance: Instance, shifts: list[AssignedShift]) -> int:
    """Пересчитать исходную цель по готовому расписанию."""
    hourly_costs = {
        courier.id: instance.hourly_cost(courier)
        for courier in instance.couriers
    }
    # Прибавляем курьера в начале смены и убираем в её правой границе
    # Префиксная сумма этих изменений восстанавливает покрытие каждого часа
    staff_changes = [0] * (len(instance.demand) + 1)
    work_cost = 0
    for shift in shifts:
        start, end = shift["start"], shift["end"]
        work_cost += (end - start) * hourly_costs[shift["courier_id"]]
        staff_changes[start - instance.opens_at] += 1
        staff_changes[end - instance.opens_at] -= 1

    shortage = surplus = 0
    for need, staff in zip(instance.demand, accumulate(staff_changes)):
        shortage += max(need - staff, 0)
        surplus += max(staff - need, 0)
    return (
        instance.shortage_weight * shortage
        + instance.surplus_weight * surplus
        + work_cost
    )


# ПОИСК И НИЖНИЕ ОЦЕНКИ
def remaining_ms(
    cpu_deadline: float, phase_limit: float = TIME_LIMIT_SECONDS
) -> int:
    """Вычислить лимит очередной фазы в миллисекундах."""
    # Отсчёт общего бюджета начинается до чтения инстанса
    # Перед вызовом солвера из остатка бюджета вычитаем запас на завершение и запись
    available = cpu_deadline - time.process_time() - TIME_RESERVE_SECONDS
    return max(0, int(1000 * min(phase_limit, available)))


def certify_relaxation(
    instance: Instance, groups: list[CourierGroup], prices: list[int]
) -> tuple[int, list[CourierGroup]]:
    """Пересчитать нижнюю оценку и сократить расписания."""
    # Цены и стоимости в этой функции масштабированы до целых чисел.
    # Префиксные суммы позволяют посчитать суммарную цену смены за одно вычитание
    price_prefix = list(accumulate(prices, initial=0))
    scaled_bound = sum(
        price * need for price, need in zip(prices, instance.demand)
    )
    pattern_gaps = []

    opening = instance.opens_at
    for group in groups:
        scaled_hourly_cost = DUAL_PRICE_SCALE * group.hourly_cost
        adjusted_costs = []
        for pattern, hours in group.patterns:
            coverage_price = sum(
                price_prefix[end - opening] - price_prefix[start - opening]
                for start, end in pattern
            )
            adjusted_costs.append(scaled_hourly_cost * hours - coverage_price)

        # Минимум приведённой стоимости берём по всем расписаниям группы
        # У необязательного курьера есть ещё один вариант — пустой день стоимостью 0
        # Умножаем групповой минимум на число курьеров и добавляем стоимость спроса по ценам
        minimum = min(adjusted_costs, default=0)
        if not group.required:
            minimum = min(0, minimum)
        scaled_bound += len(group.courier_ids) * minimum
        pattern_gaps.append([cost - minimum for cost in adjusted_costs])

    # Цель любого допустимого расписания целая, поэтому границу можно округлить вверх
    lower_bound = -(-scaled_bound // DUAL_PRICE_SCALE)

    # Каждое назначение добавляет к границе разницу со своим групповым минимумом
    # Исключаем вариант из поиска на этом уровне, если даже одно назначение превысит порог
    scaled_allowance = DUAL_PRICE_SCALE * lower_bound - scaled_bound
    reduced_groups = []
    for group, gaps in zip(groups, pattern_gaps):
        patterns = tuple(
            pattern
            for pattern, gap in zip(group.patterns, gaps)
            if gap <= scaled_allowance
        )
        reduced_groups.append(replace(group, patterns=patterns))
    return lower_bound, reduced_groups


def solve_relaxation(
    instance: Instance, groups: list[CourierGroup], cpu_deadline: float
) -> Optional[Relaxation]:
    """Решить LP и получить доказуемую нижнюю оценку."""
    if not remaining_ms(cpu_deadline):
        return None
    model = Solver.CreateSolver("GLOP")
    if model is None:
        return None

    assignments, balance = build_model(model, instance, groups, relaxed=True)
    time_limit_ms = remaining_ms(cpu_deadline, LP_TIME_LIMIT_SECONDS)
    if not time_limit_ms:
        return None
    model.SetTimeLimit(time_limit_ms)
    if model.Solve() != Solver.OPTIMAL:
        return None

    duals = [constraint.dual_value() for constraint in balance]
    if not all(map(isfinite, duals)):
        return None
    
    # Округляем цены GLOP до фиксированного знаменателя и ограничиваем допустимым диапазоном
    # Доказательство границы опирается на допустимость цен и точный пересчёт в целых числах
    lower_price = -instance.surplus_weight * DUAL_PRICE_SCALE
    upper_price = instance.shortage_weight * DUAL_PRICE_SCALE
    prices = [
        max(lower_price, min(upper_price, round(dual * DUAL_PRICE_SCALE)))
        for dual in duals
    ]
    lower_bound, reduced_groups = certify_relaxation(instance, groups, prices)
    shifts = extract_solution(assignments)
    schedule = (
        None
        if shifts is None
        else Schedule(shifts, score_solution(instance, shifts))
    )
    return Relaxation(lower_bound, schedule, reduced_groups)


def solve_scip(
    instance: Instance,
    groups: list[CourierGroup],
    cpu_deadline: float,
    *,
    reduced: bool = False,
) -> tuple[int, Optional[Schedule], Optional[int]]:
    """Выполнить целочисленный поиск в заданном наборе смен."""
    if not remaining_ms(cpu_deadline):
        return Solver.NOT_SOLVED, None, None

    model = Solver.CreateSolver("SCIP")
    if model is None:
        raise RuntimeError("В этой сборке OR-Tools недоступен SCIP")
    assignments, _ = build_model(model, instance, groups)
    if not model.SetNumThreads(NUM_SEARCH_WORKERS):
        raise RuntimeError("Не удалось ограничить SCIP одним рабочим потоком")
    
    # Зазор досрочной остановки равен нулю, время поиска ограничивается отдельно
    if not model.SetSolverSpecificParametersAsString(
        f"randomization/randomseedshift = {RANDOM_SEED}\n"
        "limits/gap = 0\n"
        "limits/absgap = 0"
    ):
        raise RuntimeError("Не удалось настроить SCIP")

    phase_limit = (
        REDUCED_SCIP_TIME_LIMIT_SECONDS if reduced else TIME_LIMIT_SECONDS
    )
    time_limit_ms = remaining_ms(cpu_deadline, phase_limit)
    if not time_limit_ms:
        return Solver.NOT_SOLVED, None, None
    model.SetTimeLimit(time_limit_ms)
    status = model.Solve()
    if status not in (Solver.OPTIMAL, Solver.FEASIBLE):
        return status, None, None

    shifts = extract_solution(assignments)
    if shifts is None:
        raise RuntimeError(
            f"{instance.id} — SCIP вернул недопустимое назначение"
        )
    schedule = Schedule(shifts, score_solution(instance, shifts))
    objective = model.Objective()
    if round(objective.Value()) != schedule.score:
        raise RuntimeError(
            f"{instance.id} — оценка SCIP не совпадает с оценкой расписания"
        )
    if status == Solver.OPTIMAL:
        return status, schedule, schedule.score

    # При остановке до доказательства оптимума SCIP возвращает двойственную границу
    # Округляем численное значение вниз, чтобы сохранить нижнюю оценку
    bound = objective.BestBound()
    return status, schedule, floor(bound) if isfinite(bound) else None


def optimize(
    instance: Instance, cpu_deadline: float
) -> tuple[list[AssignedShift], int, int, str]:
    """Сопоставить результаты фаз и вернуть расписание с оценками."""
    shifts, lb = fallback_solution(instance)
    fallback = Schedule(shifts, score_solution(instance, shifts))
    best = fallback
    groups = group_couriers(instance)
    relaxation = solve_relaxation(instance, groups, cpu_deadline)

    if relaxation is not None:
        lb = max(lb, relaxation.lower_bound)
        best = best.better_of(relaxation.schedule)
        if best.score == lb:
            return best.shifts, best.score, lb, "OPTIMAL (GLOP)"

        has_reduction = any(
            len(short.patterns) < len(full.patterns)
            for short, full in zip(relaxation.reduced_groups, groups)
        )
        if has_reduction:
            # Сокращённая модель проверяет достижимость доказанной нижней оценки
            # Найденное расписание даёт ub полной задачи после пересчёта по исходным весам
            _, schedule, _ = solve_scip(
                instance, relaxation.reduced_groups, cpu_deadline, reduced=True
            )
            best = best.better_of(schedule)
            if best.score == lb:
                return best.shifts, best.score, lb, "OPTIMAL (reduced SCIP)"

    # Если быстрыми фазами оптимум ещё не доказан, проверяем полный набор вариантов
    # Сохраняем лучшее ранее найденное расписание на случай остановки по времени
    status, schedule, bound = solve_scip(instance, groups, cpu_deadline)
    status_name = SOLVER_STATUS.get(status, str(status))
    if status not in (Solver.OPTIMAL, Solver.FEASIBLE, Solver.NOT_SOLVED):
        raise RuntimeError(
            f"{instance.id} — SCIP завершился со статусом {status_name}"
        )

    best = best.better_of(schedule)
    lb = max(lb, bound) if bound is not None else lb
    if best.score == lb:
        status_name = "OPTIMAL"
    elif status == Solver.NOT_SOLVED and best is not fallback:
        status_name = "FEASIBLE"
    return best.shifts, best.score, lb, status_name


# ЗАПУСК И ОТЧЁТ
def solve_instance(
    path: Path, solutions_dir: Path
) -> tuple[str, int, int, float, float]:
    """Решить один инстанс и записать его расписание."""
    # Учитываем процессорное время подготовки, поиска и записи расписания
    started = time.process_time()
    instance = load_instance(path)
    shifts, ub, lb, status = optimize(instance, started + TIME_LIMIT_SECONDS)
    if lb > ub:
        raise RuntimeError(
            f"{instance.id} — нижняя оценка {lb} превышает верхнюю {ub}"
        )
    
    # Делим на модуль ub, так как бонус новичка может сделать цель отрицательной
    gap = (ub - lb) / max(1, abs(ub))

    solution = {"instance_id": instance.id, "shifts": shifts}
    output_path = solutions_dir / f"{instance.id}_sol.json"
    output_path.write_text(
        json.dumps(solution, indent=2) + "\n", encoding="utf-8"
    )

    elapsed = time.process_time() - started
    logging.info(
        "%s %s | ub=%d lb=%d gap=%.6f CPU=%.3fs",
        instance.id, status, ub, lb, gap, elapsed,
    )
    return instance.id, ub, lb, gap, elapsed


def main() -> None:
    """Разобрать аргументы и записать отчёт по инстансам."""
    parser = argparse.ArgumentParser(description="Оптимизация смен курьеров")
    parser.add_argument("instances_dir", type=Path)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()

    paths = sorted(
        path for path in args.instances_dir.glob("inst_*.json")
        if path.is_file()
    )
    if not paths:
        parser.error(f"Нет файлов inst_*.json в каталоге {args.instances_dir}")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    solutions_dir = args.out_dir / "solutions"
    solutions_dir.mkdir(parents=True, exist_ok=True)

    # Буферизация по строкам сразу сохраняет отчёт при остановке прогона
    with (args.out_dir / "report.csv").open(
        "w", buffering=1, encoding="utf-8", newline=""
    ) as file:
        writer = csv.writer(file)
        writer.writerow(REPORT_COLUMNS)
        for path in paths:
            writer.writerow(solve_instance(path, solutions_dir))


if __name__ == "__main__":
    main()