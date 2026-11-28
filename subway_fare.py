import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
FARE_CSV_PATH = PROJECT_ROOT / "data" / "서울교통공사_운임표_20260901.csv"
REQUIRED_COLUMNS = (
    "출발역번호",
    "출발역명",
    "도착역번호",
    "도착역명",
    "운임",
)


class FareDataError(ValueError):
    """Raised when the fare CSV is missing or invalid."""


class FareLookupError(ValueError):
    """Base error for station and fare lookup failures."""


class StationNotFoundError(FareLookupError):
    """Raised when a station name is not present in the fare CSV."""


class StationSelectionError(FareLookupError):
    """Raised when a station ID does not match the requested station name."""


class RouteNotFoundError(FareLookupError):
    """Raised when the requested directed station pair is absent."""


@dataclass(frozen=True)
class FareQuote:
    origin_station_id: str
    origin_name: str
    destination_station_id: str
    destination_name: str
    fare: str


class AmbiguousFareError(FareLookupError):
    """Raised when station names match multiple fare rows."""

    def __init__(self, candidates: tuple[FareQuote, ...]):
        self.candidates = candidates
        details = "; ".join(
            f"{item.origin_name}({item.origin_station_id}) → "
            f"{item.destination_name}({item.destination_station_id}): "
            f"{item.fare}원"
            for item in candidates
        )
        super().__init__(
            "역명만으로 운임 행을 하나로 정할 수 없습니다. "
            "역 번호를 지정해 주세요. 후보: " + details
        )


class SubwayFareTable:
    def __init__(self, rows: list[dict[str, str]]):
        self._routes_by_names: dict[
            tuple[str, str], list[dict[str, str]]
        ] = defaultdict(list)
        self._station_ids_by_name: dict[str, set[str]] = defaultdict(set)

        for row in rows:
            origin_name = row["출발역명"]
            destination_name = row["도착역명"]
            self._routes_by_names[(origin_name, destination_name)].append(row)
            self._station_ids_by_name[origin_name].add(row["출발역번호"])
            self._station_ids_by_name[destination_name].add(
                row["도착역번호"]
            )

    @classmethod
    def from_csv(cls, csv_path: Path = FARE_CSV_PATH) -> "SubwayFareTable":
        rows = []
        seen_route_ids = set()

        try:
            with csv_path.open("r", encoding="cp949", newline="") as fare_file:
                reader = csv.DictReader(fare_file)
                if reader.fieldnames is None:
                    raise FareDataError("CSV에 헤더가 없습니다.")
                if len(reader.fieldnames) != len(set(reader.fieldnames)):
                    raise FareDataError("CSV 헤더에 중복된 열 이름이 있습니다.")

                missing_columns = [
                    column for column in REQUIRED_COLUMNS
                    if column not in reader.fieldnames
                ]
                if missing_columns:
                    raise FareDataError(
                        "필수 열이 없습니다: " + ", ".join(missing_columns)
                    )

                for line_number, row in enumerate(reader, start=2):
                    if None in row:
                        raise FareDataError(
                            f"{line_number}행의 열 개수가 헤더와 다릅니다."
                        )

                    fare_row = {}
                    for column in REQUIRED_COLUMNS:
                        value = row.get(column)
                        if value is None or not value.strip():
                            raise FareDataError(
                                f"{line_number}행의 '{column}' 값이 비어 있습니다."
                            )
                        fare_row[column] = value.strip()

                    route_key = (
                        fare_row["출발역번호"],
                        fare_row["도착역번호"],
                    )
                    if route_key in seen_route_ids:
                        raise FareDataError(
                            f"{line_number}행에 중복된 역 번호 경로가 있습니다."
                        )
                    seen_route_ids.add(route_key)
                    rows.append(fare_row)
        except (OSError, UnicodeError, csv.Error) as error:
            raise FareDataError(
                f"운임 CSV를 읽을 수 없습니다: {error}"
            ) from error

        if not rows:
            raise FareDataError("CSV에 운임 데이터가 없습니다.")
        return cls(rows)

    def station_ids(self, station_name: str) -> tuple[str, ...]:
        name = station_name.strip()
        station_ids = self._station_ids_by_name.get(name)
        if not station_ids:
            raise StationNotFoundError(
                f"운임 CSV에서 '{name}' 역을 찾을 수 없습니다."
            )
        return tuple(sorted(station_ids))

    def lookup(
        self,
        origin_name: str,
        destination_name: str,
        *,
        origin_station_id: str | None = None,
        destination_station_id: str | None = None,
    ) -> FareQuote:
        origin_name = origin_name.strip()
        destination_name = destination_name.strip()
        origin_ids = self.station_ids(origin_name)
        destination_ids = self.station_ids(destination_name)

        if origin_station_id is not None:
            origin_station_id = str(origin_station_id).strip()
            if origin_station_id not in origin_ids:
                raise StationSelectionError(
                    f"역 번호 '{origin_station_id}'는 "
                    f"'{origin_name}' 역에 해당하지 않습니다."
                )
        if destination_station_id is not None:
            destination_station_id = str(destination_station_id).strip()
            if destination_station_id not in destination_ids:
                raise StationSelectionError(
                    f"역 번호 '{destination_station_id}'는 "
                    f"'{destination_name}' 역에 해당하지 않습니다."
                )

        rows = self._routes_by_names.get((origin_name, destination_name), [])
        matches = [
            row for row in rows
            if (
                origin_station_id is None
                or row["출발역번호"] == origin_station_id
            )
            and (
                destination_station_id is None
                or row["도착역번호"] == destination_station_id
            )
        ]
        if not matches:
            raise RouteNotFoundError(
                f"CSV에 '{origin_name}'에서 '{destination_name}' 방향의 "
                "운임 정보가 없습니다."
            )

        quotes = tuple(
            FareQuote(
                origin_station_id=row["출발역번호"],
                origin_name=row["출발역명"],
                destination_station_id=row["도착역번호"],
                destination_name=row["도착역명"],
                fare=row["운임"],
            )
            for row in matches
        )
        if len(quotes) > 1:
            raise AmbiguousFareError(quotes)
        return quotes[0]


def load_fare_table(csv_path: Path = FARE_CSV_PATH) -> SubwayFareTable:
    return SubwayFareTable.from_csv(csv_path)


def lookup_fare(
    origin_name: str,
    destination_name: str,
    *,
    origin_station_id: str | None = None,
    destination_station_id: str | None = None,
    csv_path: Path = FARE_CSV_PATH,
    fare_table: SubwayFareTable | None = None,
) -> FareQuote:
    table = fare_table or load_fare_table(csv_path)
    return table.lookup(
        origin_name,
        destination_name,
        origin_station_id=origin_station_id,
        destination_station_id=destination_station_id,
    )
