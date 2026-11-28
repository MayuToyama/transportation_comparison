import argparse
import csv
import re
import sqlite3
import tempfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "subway_passengers_processed.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
REQUIRED_COLUMNS = (
    "사용월",
    "호선명",
    "지하철역",
    "시간대",
    "승차인원",
)
MONTH_PATTERN = re.compile(r"^\d{6}$")
OUTPUT_COLUMNS = (
    "사용월",
    "호선명",
    "지하철역",
    "시간대",
    "승차인원_1개월전",
    "승차인원_2개월전",
    "승차인원_3개월전",
    "승차인원",
)


def month_parts(value, row_number):
    if not MONTH_PATTERN.fullmatch(value):
        raise ValueError(
            f"{row_number}번째 데이터 행의 사용월이 YYYYMM 형식이 아닙니다: "
            f"{value!r}"
        )
    year = int(value[:4])
    month = int(value[4:])
    if not 1 <= month <= 12:
        raise ValueError(
            f"{row_number}번째 데이터 행의 사용월이 유효하지 않습니다: "
            f"{value!r}"
        )
    return year * 12 + month - 1, year * 100 + month


def prepare(input_path, output_dir, test_months):
    input_path = input_path.resolve(strict=True)
    output_dir = output_dir.resolve()
    if test_months < 1:
        raise ValueError("--test-months는 1 이상이어야 합니다.")

    train_path = output_dir / "subway_passengers_train.csv"
    test_path = output_dir / "subway_passengers_test.csv"
    if input_path in (train_path.resolve(), test_path.resolve()):
        raise ValueError("전처리된 입력 파일을 출력 파일로 덮어쓸 수 없습니다.")

    output_dir.mkdir(parents=True, exist_ok=True)
    temp_file = tempfile.NamedTemporaryFile(
        prefix="subway_training_",
        suffix=".sqlite3",
        dir=output_dir,
        delete=False,
    )
    temp_path = Path(temp_file.name)
    temp_file.close()

    connection = None
    try:
        connection = sqlite3.connect(temp_path)
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        connection.execute(
            """
            CREATE TABLE source_rows (
                month_text TEXT NOT NULL,
                month_order INTEGER NOT NULL,
                line TEXT NOT NULL,
                station TEXT NOT NULL,
                time_period TEXT NOT NULL,
                passengers INTEGER NOT NULL
            )
            """
        )

        source_row_count = 0
        batch = []
        with input_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as input_file:
            reader = csv.DictReader(input_file)
            if not reader.fieldnames:
                raise ValueError("입력 CSV의 헤더를 읽을 수 없습니다.")
            missing_columns = [
                name for name in REQUIRED_COLUMNS if name not in reader.fieldnames
            ]
            if missing_columns:
                raise ValueError(
                    "필수 열이 없습니다: " + ", ".join(missing_columns)
                )

            for row_number, row in enumerate(reader, start=2):
                if None in row:
                    raise ValueError(
                        f"{row_number}번째 CSV 행에 예상보다 많은 열이 있습니다."
                    )

                values = {
                    name: (row.get(name) or "").strip()
                    for name in REQUIRED_COLUMNS
                }
                empty = [name for name, value in values.items() if not value]
                if empty:
                    raise ValueError(
                        f"{row_number}번째 CSV 행에 필수값이 비어 있습니다: "
                        + ", ".join(empty)
                    )

                month_order, month_number = month_parts(
                    values["사용월"], row_number
                )
                try:
                    passengers = int(values["승차인원"])
                except ValueError as error:
                    raise ValueError(
                        f"{row_number}번째 행의 승차인원이 정수가 아닙니다: "
                        f"{values['승차인원']!r}"
                    ) from error
                if passengers < 0:
                    raise ValueError(
                        f"{row_number}번째 행의 승차인원이 음수입니다."
                    )

                batch.append(
                    (
                        f"{month_number:06d}",
                        month_order,
                        values["호선명"],
                        values["지하철역"],
                        values["시간대"],
                        passengers,
                    )
                )
                source_row_count += 1
                if len(batch) >= 10_000:
                    connection.executemany(
                        "INSERT INTO source_rows VALUES (?, ?, ?, ?, ?, ?)",
                        batch,
                    )
                    batch.clear()

        if batch:
            connection.executemany(
                "INSERT INTO source_rows VALUES (?, ?, ?, ?, ?, ?)",
                batch,
            )
        connection.commit()

        duplicate_group_count = connection.execute(
            """
            SELECT COUNT(*)
            FROM (
                SELECT 1
                FROM source_rows
                GROUP BY month_order, line, station, time_period
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()[0]
        if duplicate_group_count:
            raise ValueError(
                f"전처리 입력에 월·노선·역·시간대 중복 "
                f"{duplicate_group_count:,}개가 남아 있습니다. "
                "먼저 전처리 스크립트를 다시 실행하세요."
            )

        connection.execute(
            """
            CREATE TABLE monthly_counts AS
            SELECT
                month_text,
                month_order,
                line,
                station,
                time_period,
                passengers
            FROM source_rows
            """
        )
        connection.execute(
            """
            CREATE INDEX monthly_counts_series_month
            ON monthly_counts (line, station, time_period, month_order)
            """
        )
        connection.commit()

        months = [
            row[0]
            for row in connection.execute(
                "SELECT DISTINCT month_order FROM monthly_counts "
                "ORDER BY month_order"
            )
        ]
        if len(months) <= test_months:
            raise ValueError(
                f"월 데이터가 {len(months)}개뿐이므로 최근 {test_months}개월을 "
                "테스트로 분리할 수 없습니다."
            )
        test_start = months[-test_months]

        query = """
            SELECT
                current.month_text,
                current.line,
                current.station,
                current.time_period,
                lag1.passengers,
                lag2.passengers,
                lag3.passengers,
                current.passengers
            FROM monthly_counts AS current
            JOIN monthly_counts AS lag1
              ON lag1.line = current.line
             AND lag1.station = current.station
             AND lag1.time_period = current.time_period
             AND lag1.month_order = current.month_order - 1
            JOIN monthly_counts AS lag2
              ON lag2.line = current.line
             AND lag2.station = current.station
             AND lag2.time_period = current.time_period
             AND lag2.month_order = current.month_order - 2
            JOIN monthly_counts AS lag3
              ON lag3.line = current.line
             AND lag3.station = current.station
             AND lag3.time_period = current.time_period
             AND lag3.month_order = current.month_order - 3
            WHERE current.month_order {comparison} ?
            ORDER BY current.month_order, current.line,
                     current.station, current.time_period
        """

        output_counts = {}
        for split_name, comparison, output_path in (
            ("train", "<", train_path),
            ("test", ">=", test_path),
        ):
            count = 0
            with output_path.open(
                "w", encoding="utf-8-sig", newline=""
            ) as output_file:
                writer = csv.writer(output_file)
                writer.writerow(OUTPUT_COLUMNS)
                cursor = connection.execute(
                    query.format(comparison=comparison), (test_start,)
                )
                while True:
                    rows = cursor.fetchmany(10_000)
                    if not rows:
                        break
                    writer.writerows(rows)
                    count += len(rows)
            output_counts[split_name] = count

        print(f"입력 데이터 행 수: {source_row_count:,}")
        print(
            "중복 검증 후 유효한 역·시간대·월 관측 행 수: "
            f"{connection.execute('SELECT COUNT(*) FROM monthly_counts').fetchone()[0]:,}"
        )
        print(f"입력에서 발견된 월·노선·역·시간대 중복 그룹 수: {duplicate_group_count:,}")
        print(
            f"테스트 시작 월: "
            f"{test_start // 12:04d}{test_start % 12 + 1:02d}"
        )
        print(f"학습 데이터 행 수: {output_counts['train']:,} ({train_path})")
        print(f"테스트 데이터 행 수: {output_counts['test']:,} ({test_path})")
        print("중복 집계: 없음 (중복 입력은 오류로 처리)")
    finally:
        if connection is not None:
            connection.close()
        temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description="다음 달 지하철 승차인원 예측용 시계열 학습 데이터를 만듭니다."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="long format 전처리 CSV 경로",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="학습·테스트 CSV를 저장할 폴더",
    )
    parser.add_argument(
        "--test-months",
        type=int,
        default=12,
        help="최신 테스트 기간의 월 수 (기본값: 12)",
    )
    args = parser.parse_args()
    prepare(args.input, args.output_dir, args.test_months)


if __name__ == "__main__":
    main()
