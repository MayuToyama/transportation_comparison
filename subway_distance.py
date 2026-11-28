import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SUBWAY_DISTANCE_FILENAME = "서울교통공사_역간거리.csv"
REQUIRED_COLUMNS = ("호선", "역명", "거리(km)")

# The CSV lists the 2호선 branch after the loop without recording its endpoint.
UNRESOLVED_TRANSITIONS = {("2", "시청", "용답")}
KNOWN_LOOP_STATIONS = {("2", "시청"), ("6", "응암")}

Node = tuple[str, int]
Edge = tuple[Node, Decimal]


class SubwayDistanceError(ValueError):
    """Base error for subway distance data and route lookups."""


class DistanceDataError(SubwayDistanceError):
    """Raised when the distance CSV is missing or invalid."""


class LineNotFoundError(SubwayDistanceError):
    """Raised when the requested line is not present in the distance graph."""


class StationNotFoundError(SubwayDistanceError):
    """Raised when a station is not present on the requested line."""


class AmbiguousStationError(SubwayDistanceError):
    """Raised when repeated station names cannot be mapped safely."""


class RouteNotFoundError(SubwayDistanceError):
    """Raised when the CSV does not provide a connected route."""


class AmbiguousRouteError(SubwayDistanceError):
    """Raised when more than one route exists between the requested stations."""

    def __init__(self, route_options):
        self.route_options = tuple(route_options)
        distances = ", ".join(
            f"{option['distance_km']:.1f}km"
            for option in self.route_options
        )
        super().__init__(
            "경로가 여러 개라 하나의 거리를 정할 수 없습니다. "
            f"경로별 거리 후보: {distances}"
        )


def find_distance_csv(project_root: Path = PROJECT_ROOT) -> Path | None:
    candidates = (
        project_root / "data" / SUBWAY_DISTANCE_FILENAME,
        Path.home() / "Downloads" / "data" / SUBWAY_DISTANCE_FILENAME,
    )
    return next((path for path in candidates if path.is_file()), None)


def _normalize_station_name(station: str) -> str:
    station = station.strip()
    if station.endswith("역") and len(station) > 1:
        return station[:-1].rstrip()
    return station


def _normalize_line_name(line: str) -> str:
    line = line.strip()
    if line.endswith("호선"):
        return line[:-2].strip()
    return line


class SubwayDistanceNetwork:
    def __init__(self):
        self.graph_by_line: dict[str, dict[Node, list[Edge]]] = {}
        self.station_positions: dict[tuple[str, str], tuple[int, ...]] = {}
        self.station_labels: dict[tuple[str, str], frozenset[str]] = {}
        self.node_by_position: dict[tuple[str, int], Node] = {}
        self.station_by_node: dict[Node, str] = {}
        self.loop_stations: set[tuple[str, str]] = set()

    @classmethod
    def from_csv(cls, csv_path: Path) -> "SubwayDistanceNetwork":
        rows_by_line: dict[str, list[tuple[str, Decimal]]] = defaultdict(list)

        try:
            with csv_path.open("r", encoding="cp949", newline="") as csv_file:
                reader = csv.DictReader(csv_file)
                if not reader.fieldnames:
                    raise DistanceDataError("CSV 헤더를 읽을 수 없습니다.")

                fieldnames = [name.lstrip("\ufeff") for name in reader.fieldnames]
                reader.fieldnames = fieldnames
                missing_columns = [
                    column for column in REQUIRED_COLUMNS
                    if column not in fieldnames
                ]
                if missing_columns:
                    raise DistanceDataError(
                        "필수 열이 없습니다: " + ", ".join(missing_columns)
                    )

                for row_number, row in enumerate(reader, start=2):
                    if None in row:
                        raise DistanceDataError(
                            f"{row_number}행의 열 개수가 헤더와 다릅니다."
                        )

                    line = (row.get("호선") or "").strip()
                    station = (row.get("역명") or "").strip()
                    distance_text = (row.get("거리(km)") or "").strip()
                    if not line or not station:
                        raise DistanceDataError(
                            f"{row_number}행의 호선 또는 역명이 비어 있습니다."
                        )
                    try:
                        distance = Decimal(distance_text)
                    except InvalidOperation as error:
                        raise DistanceDataError(
                            f"{row_number}행의 거리 형식이 올바르지 않습니다."
                        ) from error
                    if not distance.is_finite() or distance < 0:
                        raise DistanceDataError(
                            f"{row_number}행의 거리가 유효하지 않습니다."
                        )

                    rows_by_line[line].append((station, distance))
        except (OSError, UnicodeError, csv.Error) as error:
            raise DistanceDataError(
                f"역간 거리 CSV를 읽을 수 없습니다: {error}"
            ) from error

        if not rows_by_line:
            raise DistanceDataError("CSVに距離データがありません。")

        network = cls()
        network._build_graph(rows_by_line)
        return network

    def _build_graph(self, rows_by_line):
        positions_by_station = defaultdict(list)
        labels_by_station = defaultdict(set)

        for line, rows in rows_by_line.items():
            for position, (station, _) in enumerate(rows):
                normalized = _normalize_station_name(station)
                key = (line, normalized)
                positions_by_station[key].append(position)
                labels_by_station[key].add(station)

        for key, positions in positions_by_station.items():
            if (
                key in KNOWN_LOOP_STATIONS
                and len(positions) == 2
                and positions[0] == 0
            ):
                self.loop_stations.add(key)

        for line, rows in rows_by_line.items():
            line_graph = self.graph_by_line.setdefault(line, {})
            previous_station = None

            for position, (station, distance) in enumerate(rows):
                normalized_station = _normalize_station_name(station)
                station_key = (line, normalized_station)
                positions = positions_by_station[station_key]
                canonical_position = (
                    positions[0]
                    if station_key in self.loop_stations
                    else position
                )
                node = (line, canonical_position)
                self.node_by_position[(line, position)] = node
                self.station_by_node[node] = normalized_station
                line_graph.setdefault(node, [])

                if position == 0:
                    if distance != 0:
                        raise DistanceDataError(
                            f"{line}호선 첫 행의 구간 거리는 0이어야 합니다."
                        )
                elif previous_station is not None:
                    previous_normalized = _normalize_station_name(
                        previous_station
                    )
                    transition = (
                        line,
                        previous_normalized,
                        normalized_station,
                    )
                    if transition not in UNRESOLVED_TRANSITIONS:
                        previous_node = self.node_by_position[
                            (line, position - 1)
                        ]
                        if previous_node != node:
                            self._add_edge(
                                line_graph,
                                previous_node,
                                node,
                                distance,
                            )

                previous_station = station

        self.station_positions = {
            key: tuple(positions)
            for key, positions in positions_by_station.items()
        }
        self.station_labels = {
            key: frozenset(labels)
            for key, labels in labels_by_station.items()
        }

    @staticmethod
    def _add_edge(graph, first: Node, second: Node, distance: Decimal):
        graph[first].append((second, distance))
        graph[second].append((first, distance))

    def _resolve_station(self, line: str, station: str) -> Node:
        normalized = _normalize_station_name(station)
        key = (line, normalized)
        positions = self.station_positions.get(key)
        if not positions:
            raise StationNotFoundError(
                f"{line}호선에서 '{station}' 역을 찾을 수 없습니다."
            )

        labels = self.station_labels[key]
        nodes = {
            self.node_by_position[(line, position)]
            for position in positions
        }
        if len(labels) > 1 or len(nodes) > 1:
            raise AmbiguousStationError(
                f"{line}호선의 '{station}' 역은 CSV에서 여러 위치로 "
                "확인되어 위치를 안전하게 결정할 수 없습니다."
            )
        return next(iter(nodes))

    def _find_path_options(self, line: str, start: Node, end: Node):
        if start == end:
            return [((), Decimal("0"))]

        graph = self.graph_by_line[line]
        pending = [(start, (start,), Decimal("0"))]
        options = []
        while pending and len(options) < 2:
            node, path, total_distance = pending.pop()
            for neighbor, edge_distance in reversed(graph[node]):
                if neighbor in path:
                    continue
                next_path = path + (neighbor,)
                next_distance = total_distance + edge_distance
                if neighbor == end:
                    options.append((next_path, next_distance))
                    if len(options) == 2:
                        break
                else:
                    pending.append((neighbor, next_path, next_distance))
        return options

    def distance_between(
        self,
        line: str,
        origin: str,
        destination: str,
    ) -> float:
        line = _normalize_line_name(line)
        if line not in self.graph_by_line:
            raise LineNotFoundError(f"{line}호선 거리 데이터가 없습니다.")

        start = self._resolve_station(line, origin)
        end = self._resolve_station(line, destination)
        options = self._find_path_options(line, start, end)
        if not options:
            raise RouteNotFoundError(
                f"{line}호선 CSV에서 '{origin}'과 '{destination}' 사이의 "
                "연결된 경로를 확인할 수 없습니다."
            )
        if len(options) > 1:
            route_options = []
            for path, distance in options:
                route_options.append({
                    "stations": tuple(
                        self.station_by_node[node] for node in path
                    ),
                    "distance_km": float(distance),
                })
            raise AmbiguousRouteError(route_options)

        return float(options[0][1])


def calculate_distance(
    line: str,
    origin: str,
    destination: str,
    csv_path: Path | None = None,
) -> float:
    if csv_path is None:
        csv_path = find_distance_csv()
    if csv_path is None:
        raise DistanceDataError(
            "data 또는 Downloads/data에서 역간 거리 CSV를 찾을 수 없습니다."
        )

    network = SubwayDistanceNetwork.from_csv(csv_path)
    return network.distance_between(line, origin, destination)
