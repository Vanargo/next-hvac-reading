"""Read the pinned laboratory archive and validate 30-minute input files.

Rules and pinned archive: docs/data.md, sections Source and identity and Selection rules.
"""

import csv
import hashlib
import io
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from statistics import median, quantiles
from zipfile import ZipFile

from .io import InputError

ARCHIVE_SHA256 = "883cdd70f50e4cf55179c3ea793b8baec92dda60b55821e537fc4b5f92b251f8"
DATA_DOI = "10.25984/1881324"
SEASONS = ("Fall_2020", "Spring_2021", "Summer_2021", "Winter_2022")
CLASSES = ("normal", "economizer_setpoint", "outdoor_damper", "supply_temperature_control")
SCENARIOS = (
    ("ERTU", ("",)),
    ("Inc_Eco_SP", ("-4", "-2", "2", "4")),
    ("OA_damper_stuck", ("005", "010", "050", "100")),
    ("SA_temp_bias", ("-4", "-2", "2", "4")),
)
BASE = ("RTU_OA_TEMP", "RTU_RA_TEMP", "RTU_SA_TEMP")
EXTRA = ("RTU_MA_TEMP", "RTU_SA_FLOW", "RTU_TOT_WATT")
UNITS = ("degF", "ACFM", "W")
ALL_CHANNELS = BASE + EXTRA
BASE_HEADER = ("Datetime", "OCCU_MOD") + BASE
MINUTE = timedelta(minutes=1)
TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}[ T][0-9]{2}:[0-9]{2}:[0-9]{2}")
FLAGGED_FILE = "ORNL_RTU/SA_temp_bias_-4_Winter_2022.csv"
FLAGGED_MINUTE = datetime(2022, 3, 4, 10, 41)


@dataclass(frozen=True)
class Interval:
    source: str
    start: datetime
    season: str
    label: int
    level: str
    base: tuple
    extras: tuple

    def identity(self):
        return {
            "id": f"{self.source}#{self.start.isoformat()}",
            "source": self.source,
            "start": self.start.isoformat(),
            "day": self.start.date().isoformat(),
            "season": self.season,
            "class": CLASSES[self.label],
            "level": self.level,
        }


@dataclass(frozen=True)
class Dataset:
    primary: tuple
    sensitivity: tuple
    audit: dict


def timestamp(raw):
    if not TIMESTAMP.fullmatch(raw):
        raise InputError(f"Invalid local timestamp: {raw!r}")
    return datetime.fromisoformat(raw)


def finite(raw):
    try:
        value = float(raw)
    except ValueError as exc:
        raise InputError(f"Not a number: {raw!r}") from exc
    if not math.isfinite(value):
        raise InputError(f"Nonfinite measurement: {raw!r}")
    return value


def rows(stream, required, *, exact=False):
    reader = csv.reader(stream, strict=True)
    header = next(reader, ())
    if len(set(header)) != len(header) or not set(required).issubset(header):
        raise InputError(f"Invalid CSV header. Required fields: {', '.join(required)}")
    if exact and len(header) != len(required):
        raise InputError(f"Unexpected CSV columns. Required fields: {', '.join(required)}")
    indices = [header.index(field) for field in required]
    for row in reader:
        if len(row) != len(header):
            raise InputError(f"CSV line {reader.line_num} has {len(row)} columns, expected {len(header)}")
        try:
            yield timestamp(row[indices[0]]), tuple(row[i] for i in indices[1:])
        except ValueError as exc:
            raise InputError(f"CSV line {reader.line_num}: {exc}") from exc


def minutes(start):
    return tuple(start + i * MINUTE for i in range(30))


def daytime_start(start):
    return (
        time(7) <= start.time() <= time(21, 30)
        and start.minute in (0, 30)
        and start.second == 0
    )


def features(columns):
    output = []
    for values in columns:
        q1, _, q3 = quantiles(values, n=4, method="inclusive")
        output.extend((median(values), q3 - q1))
    if not all(map(math.isfinite, output)):
        raise InputError("Measurement range produces a nonfinite interval statistic")
    return tuple(output)


def zero_pair(values):
    return values[0] == values[1] == 0.0


def read_base(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        entries = sorted(rows(stream, BASE_HEADER, exact=True))
    if not entries:
        raise InputError("Base CSV is empty")
    start = entries[0][0]
    if not daytime_start(start) or tuple(t for t, _ in entries) != minutes(start):
        raise InputError("Base CSV must contain one complete daytime interval of 30 unique minutes")
    if any(finite(values[0]) != 1 for _, values in entries):
        raise InputError("OCCU_MOD must equal 1 throughout the base interval")
    values = tuple(tuple(map(finite, row[1:])) for _, row in entries)
    if any(map(zero_pair, values)):
        raise InputError("Outdoor and return temperatures both equal zero in the base interval")
    return start, values


def read_extra(path, channel, start):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        entries = sorted(rows(stream, ("Datetime", channel), exact=True))
    if tuple(t for t, _ in entries) != minutes(start):
        raise InputError("Extra CSV minutes must match the recommended interval")
    return features((tuple(finite(row[0]) for _, row in entries),))


def archive_inventory():
    return {
        f"ORNL_RTU/{prefix}{'_' + level if level else ''}_{season}.csv": (season, label, level)
        for season in SEASONS
        for label, (prefix, levels) in enumerate(SCENARIOS)
        for level in levels
    }


def separate_intervals(name, identities, file_rows, counts, excluded):
    season, label, level = identities
    days = defaultdict(list)
    for stamp, raw in file_rows:
        days[stamp.date()].append((stamp, raw))

    for day, entries in sorted(days.items()):
        counts["days"] += 1
        counts["rows"] += len(entries)
        half_hours = defaultdict(list)
        for stamp, raw in entries:
            start = stamp.replace(minute=30 * (stamp.minute // 30), second=0, microsecond=0)
            half_hours[start].append((stamp, raw))
        for hour in range(7, 22):
            for minute in (0, 30):
                start = datetime.combine(day, time(hour, minute))
                counts["daytime"] += 1
                block = sorted(half_hours[start])
                reason, interval = assess_block(name, start, block, season, label, level, counts)
                if reason:
                    excluded.append({
                        "source": name, "start": start.isoformat(), "reason": reason,
                        "season": season, "class": CLASSES[label], "day": day.isoformat(),
                    })
                if interval is not None:
                    yield reason, interval


def assess_block(name, start, entries, season, label, level, counts):
    times = tuple(stamp for stamp, _ in entries)
    if len(set(times)) != len(times):
        return "duplicate_minute", None
    if times != minutes(start):
        return "incomplete_or_misaligned_minutes", None
    try:
        occupied = all(finite(row[0]) == 1 for _, row in entries)
    except InputError:
        occupied = False
    if not occupied:
        return "invalid_occupancy_mode", None
    counts["valid_time_and_mode"] += 1
    try:
        values = tuple(tuple(map(finite, row[1:])) for _, row in entries)
    except InputError:
        return "incomplete_or_nonfinite_measurements", None
    counts["complete_measurements"] += 1
    suspicious = tuple(stamp for stamp, row in zip(times, values, strict=True) if zero_pair(row))
    if suspicious and (name, suspicious) != (FLAGGED_FILE, (FLAGGED_MINUTE,)):
        return "simultaneous_zero_temperatures", None

    vector = features(zip(*values, strict=True))
    extra = tuple(vector[i:i + 2] for i in range(len(BASE) * 2, len(vector), 2))
    interval = Interval(name, start, season, label, level, vector[:len(BASE) * 2], extra)
    return ("flagged_zero_temperatures" if suspicious else None), interval


def read_archive(path):
    inventory = archive_inventory()
    counts = Counter()
    excluded, primary, sensitivity = [], [], []
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
        if checksum != ARCHIVE_SHA256:
            raise InputError(f"Archive SHA-256 mismatch: got {checksum}, expected {ARCHIVE_SHA256}")
        stream.seek(0)
        with ZipFile(stream) as archive:
            invalid = archive.testzip()
            if invalid is not None:
                raise InputError(f"Archive CRC check failed for {invalid}")
            names = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
            csv_names = [name for name in names if name.lower().endswith(".csv")]
            actual = {name for name in csv_names if name.startswith("ORNL_RTU/")}
            if len(names) != len(set(names)) or actual != inventory.keys():
                raise InputError("Archive member list does not match the laboratory inventory")
            for name in sorted(inventory, key=lambda member: (SEASONS.index(inventory[member][0]), member)):
                with archive.open(name) as member, io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as csv_stream:
                    try:
                        for reason, interval in separate_intervals(
                            name, inventory[name], rows(csv_stream, BASE_HEADER + EXTRA), counts, excluded
                        ):
                            sensitivity.append(interval)
                            if reason is None:
                                primary.append(interval)
                    except (ValueError, csv.Error) as exc:
                        raise InputError(f"{name}: {exc}") from exc

    groups = defaultdict(list)
    for item in primary:
        groups[item.season, item.label].append(item)
    audit = {
        "doi": DATA_DOI,
        "archive": path.name,
        "sha256": checksum,
        "zip_entries": len(names),
        "csv_entries": len(csv_names),
        "laboratory_csv_entries": len(actual),
        "counts": dict(counts, primary=len(primary), sensitivity=len(sensitivity)),
        "by_season_and_class": [
            {
                "season": season, "class": label, "intervals": len(groups[season, i]),
                "days": len({(item.source, item.start.date()) for item in groups[season, i]}),
            }
            for season in SEASONS for i, label in enumerate(CLASSES)
        ],
        "included": [item.identity() for item in primary],
        "excluded": excluded,
        "exclusion_counts": dict(sorted(Counter(row["reason"] for row in excluded).items())),
    }
    return Dataset(tuple(primary), tuple(sensitivity), audit)
