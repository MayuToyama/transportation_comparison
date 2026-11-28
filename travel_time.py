import csv
import heapq
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


SUBWAY_TIME_FILENAME = "서울교통공사_역간거리.csv"
REQUIRED_COLUMNS = ("호선", "역명", "시간(분)")


class TravelTimeDataError(ValueError):
    """Raised when the subway segment-time CSV cannot be interpreted safely."""


@dataclass
class SubwayTimeNetwork:
    graph_by_line: dict[str, dict[str, dict[str, int]]]
    lines_by_station: dict[str, set[str]]

    @classmethod
    def from_csv(cls, csv_path: Path) -> "SubwayTimeNetwork":
        graph_by_line = defaultdict(lambda: defaultdict(dict))
        lines_by_station = defaultdict(set)
        previous_station_by_line = {}

        with csv_path.open("r", encoding="cp949", newline="") as csv_file:
            reader = csv.DictReader(csv_file)
            if not reader.fieldnames:
                raise TravelTimeDataError("CSV 헤더를 읽을 수 없습니다.")

            fieldnames = [name.lstrip("\ufeff") for name in reader.fieldnames]
            reader.fieldnames = fieldnames
            missing = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
            if missing:
                raise TravelTimeDataError(
                    "필수 열이 없습니다: " + ", ".join(missing)
                )

            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise TravelTimeDataError(
                        f"{row_number}행에 예상보다 많은 열이 있습니다."
                    )

                line = (row.get("호선") or "").strip()
                station = (row.get("역명") or "").strip()
                duration_text = (row.get("시간(분)") or "").strip()
                if not line or not station:
                    raise TravelTimeDataError(
                        f"{row_number}행의 호선 또는 역명이 비어 있습니다."
                    )
                duration_seconds = cls._parse_duration(duration_text, row_number)

                graph = graph_by_line[line]
                graph.setdefault(station, {})
                normalized_station = cls._normalize_station_name(station)
                for station_alias in {
                    station,
                    normalized_station,
                    f"{normalized_station}역",
                }:
                    lines_by_station[station_alias].add(line)

                previous_station = previous_station_by_line.get(line)
                if previous_station is None:
                    if duration_seconds != 0:
                        raise TravelTimeDataError(
                            f"{row_number}행은 해당 호선의 첫 역이지만 "
                            "시간이 0:00이 아닙니다."
                        )
                elif line == "2" and previous_station == "시청" and station == "용답":
                    # The CSV closes the 2호선 loop at 시청, then lists 지선 stations
                    # without identifying the 지선's actual connection to 성수.
                    pass
                elif previous_station != station:
                    cls._add_undirected_segment(
                        graph,
                        previous_station,
                        station,
                        duration_seconds,
                    )

                previous_station_by_line[line] = station

        if not graph_by_line:
            raise TravelTimeDataError("시간 데이터 행이 없습니다.")

        return cls(
            graph_by_line={
                line: {station: dict(neighbors) for station, neighbors in graph.items()}
                for line, graph in graph_by_line.items()
            },
            lines_by_station=dict(lines_by_station),
        )

    @staticmethod
    def _parse_duration(value: str, row_number: int) -> int:
        parts = value.split(":")
        if (
            len(parts) != 2
            or not all(part.isdigit() for part in parts)
            or int(parts[1]) >= 60
        ):
            raise TravelTimeDataError(
                f"{row_number}행의 시간 형식이 분:초가 아닙니다: {value!r}"
            )
        return int(parts[0]) * 60 + int(parts[1])

    @staticmethod
    def _normalize_station_name(station: str) -> str:
        station = station.strip()
        if station.endswith("역") and len(station) > 1:
            return station[:-1].rstrip()
        return station

    @staticmethod
    def _add_undirected_segment(graph, first, second, duration_seconds):
        existing = graph[first].get(second)
        if existing is None or duration_seconds < existing:
            graph[first][second] = duration_seconds
            graph[second][first] = duration_seconds

    def common_lines(self, origin: str, destination: str) -> list[str]:
        origin_lines = self.lines_by_station.get(origin, set())
        destination_lines = self.lines_by_station.get(destination, set())
        return sorted(origin_lines & destination_lines)

    def shortest_route(self, line: str, origin: str, destination: str):
        graph = self.graph_by_line.get(line)
        if graph is None:
            return None

        origin = self._resolve_station(graph, origin)
        destination = self._resolve_station(graph, destination)
        if origin is None or destination is None:
            return None

        distances = {origin: 0}
        previous = {}
        pending = [(0, origin)]
        while pending:
            total_seconds, station = heapq.heappop(pending)
            if total_seconds != distances[station]:
                continue
            if station == destination:
                break

            for neighbor, segment_seconds in graph[station].items():
                candidate = total_seconds + segment_seconds
                if candidate < distances.get(neighbor, float("inf")):
                    distances[neighbor] = candidate
                    previous[neighbor] = station
                    heapq.heappush(pending, (candidate, neighbor))

        if destination not in distances:
            return None

        route = [destination]
        while route[-1] != origin:
            route.append(previous[route[-1]])
        route.reverse()
        return distances[destination], route

    @classmethod
    def _resolve_station(
        cls,
        graph: dict[str, dict[str, int]],
        station: str,
    ) -> str | None:
        if station in graph:
            return station

        normalized_station = cls._normalize_station_name(station)
        matches = [
            graph_station
            for graph_station in graph
            if cls._normalize_station_name(graph_station) == normalized_station
        ]
        return matches[0] if len(matches) == 1 else None


def find_subway_time_csv(project_root: Path) -> Path | None:
    candidates = (
        project_root / "data" / SUBWAY_TIME_FILENAME,
        Path.home() / "Downloads" / "data" / SUBWAY_TIME_FILENAME,
    )
    return next((path for path in candidates if path.is_file()), None)
