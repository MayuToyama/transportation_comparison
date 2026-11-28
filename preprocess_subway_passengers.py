import argparse
import csv
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data"
    / "서울시 지하철 호선별 역별 시간대별 승하차 인원 정보.csv"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "processed" / "subway_passengers_processed.csv"
)

TIME_COLUMN_PATTERN = re.compile(r"^(\d{2}시-\d{2}시) (승차|하차)인원$")
OUTPUT_COLUMNS = [
    "사용월",
    "호선명",
    "지하철역",
    "시간대",
    "승차인원",
    "하차인원",
]


def find_columns(fieldnames):
    required = ("사용월", "호선명", "지하철역")
    missing = [name for name in required if name not in fieldnames]
    if missing:
        raise ValueError(f"필수 열이 없습니다: {', '.join(missing)}")

    time_columns = {}
    time_periods = []
    for name in fieldnames:
        match = TIME_COLUMN_PATTERN.fullmatch(name)
        if match is None:
            continue

        period, passenger_type = match.groups()
        if period not in time_columns:
            time_columns[period] = {}
            time_periods.append(period)
        if passenger_type in time_columns[period]:
            raise ValueError(f"시간대 열이 중복되었습니다: {name}")
        time_columns[period][passenger_type] = name

    incomplete = [
        period
        for period, columns in time_columns.items()
        if set(columns) != {"승차", "하차"}
    ]
    if incomplete:
        raise ValueError(
            "승차·하차 열 쌍이 완전하지 않은 시간대가 있습니다: "
            + ", ".join(incomplete)
        )
    if len(time_periods) != 24:
        raise ValueError(
            f"시간대가 24개가 아닙니다. 확인된 시간대: {len(time_periods)}개"
        )

    return time_columns, time_periods


def preprocess(input_path, output_path):
    input_path = input_path.resolve(strict=True)
    output_path = output_path.resolve()
    if input_path == output_path:
        raise ValueError("출력 파일이 원본과 같습니다. 원본은 덮어쓸 수 없습니다.")

    unique_rows = []
    seen_rows = set()
    source_row_count = 0
    duplicate_count = 0
    source_missing_count = 0

    with input_path.open("r", encoding="cp949", newline="") as source_file:
        reader = csv.DictReader(source_file)
        if not reader.fieldnames:
            raise ValueError("CSV 헤더를 읽을 수 없습니다.")

        fieldnames = list(reader.fieldnames)
        fieldnames[0] = fieldnames[0].lstrip("\ufeff")
        reader.fieldnames = fieldnames

        time_columns, time_periods = find_columns(fieldnames)
        required_indices = {
            name: fieldnames.index(name) for name in OUTPUT_COLUMNS[:3]
        }
        time_indices = {
            period: {
                kind: fieldnames.index(column)
                for kind, column in columns.items()
            }
            for period, columns in time_columns.items()
        }
        passenger_indices = [
            index
            for period in time_periods
            for index in (
                time_indices[period]["승차"],
                time_indices[period]["하차"],
            )
        ]

        for row in reader:
            source_row_count += 1
            if None in row:
                raise ValueError(
                    f"{source_row_count}번째 데이터 행에 예상보다 많은 열이 있습니다."
                )

            values = tuple(row.get(name) or "" for name in fieldnames)
            source_missing_count += sum(
                not value.strip() for value in values
            )

            month = values[required_indices["사용월"]].strip()
            if len(month) != 6 or not month.isdigit():
                raise ValueError(
                    f"{source_row_count}번째 데이터 행의 사용월이 "
                    f"YYYYMM 형식이 아닙니다: {month!r}"
                )

            if values in seen_rows:
                duplicate_count += 1
                continue
            seen_rows.add(values)
            unique_rows.append(values)

    rows_by_station_month = {}
    for values in unique_rows:
        key = tuple(values[index] for index in range(3))
        rows_by_station_month.setdefault(key, []).append(values)

    kept_rows = []
    conflicting_group_count = 0
    excluded_source_row_count = 0
    identical_measurement_row_count = 0
    for rows in rows_by_station_month.values():
        passenger_signatures = {
            tuple(row[index] for index in passenger_indices) for row in rows
        }
        if len(passenger_signatures) > 1:
            conflicting_group_count += 1
            excluded_source_row_count += len(rows)
            continue

        kept_rows.append(rows[0])
        identical_measurement_row_count += len(rows) - 1

    kept_rows.sort(
        key=lambda values: int(values[required_indices["사용월"]].strip())
    )

    output_missing_counts = {name: 0 for name in OUTPUT_COLUMNS}
    output_row_count = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(OUTPUT_COLUMNS)

        for values in kept_rows:
            month = values[required_indices["사용월"]].strip()
            line = values[required_indices["호선명"]].strip()
            station = values[required_indices["지하철역"]].strip()

            for period in time_periods:
                row = [
                    month,
                    line,
                    station,
                    period,
                    values[time_indices[period]["승차"]].strip(),
                    values[time_indices[period]["하차"]].strip(),
                ]
                for name, value in zip(OUTPUT_COLUMNS, row):
                    if not value:
                        output_missing_counts[name] += 1
                writer.writerow(row)
                output_row_count += 1

    print(f"원본 데이터 행 수(헤더 제외): {source_row_count:,}")
    print(f"완전 중복 제거 건수: {duplicate_count:,}")
    print(f"승하차 값이 다른 역·월 그룹 수: {conflicting_group_count:,}")
    print(
        "서로 다른 승하차 값이 있어 제외한 원본 행 수: "
        f"{excluded_source_row_count:,}"
    )
    print(
        "서로 다른 승하차 값이 있어 제외한 long-format 행 수: "
        f"{excluded_source_row_count * len(time_periods):,}"
    )
    print(
        "승하차 값이 같아 한 행으로 정리한 추가 행 수: "
        f"{identical_measurement_row_count:,}"
    )
    print(f"전처리 후 원본 행 수: {len(kept_rows):,}")
    print(f"전처리 결과 행 수(long format): {output_row_count:,}")
    print(f"원본 결측 셀 수(중복 제거 전): {source_missing_count:,}")
    print(f"전처리 결과 결측 셀 수: {sum(output_missing_counts.values()):,}")
    print("전처리 결과 열별 결측 셀 수:")
    for name, count in output_missing_counts.items():
        print(f"  {name}: {count:,}")
    print(f"저장 위치: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="지하철 승하차 자료를 long format CSV로 전처리합니다."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="원본 CSV 경로 (기본값: 프로젝트 data 폴더)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="결과 CSV 경로 (기본값: data/processed/subway_passengers_processed.csv)",
    )
    args = parser.parse_args()
    preprocess(args.input, args.output)


if __name__ == "__main__":
    main()
