import csv
from pathlib import Path


FARE_COLUMNS = (
    "교통수단",
    "요금 유형",
    "승객 구분",
    "결제 방식",
    "기본요금(원)",
    "출처 URL",
    "확인 날짜",
)


class FareDataError(ValueError):
    pass


def load_fares(csv_path: Path) -> list[dict[str, str]]:
    with csv_path.open(encoding="utf-8-sig", newline="") as fare_file:
        reader = csv.DictReader(fare_file)
        if reader.fieldnames is None:
            raise FareDataError("CSV에 헤더가 없습니다.")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise FareDataError("CSV 헤더에 중복된 열 이름이 있습니다.")

        missing_columns = [column for column in FARE_COLUMNS if column not in reader.fieldnames]
        if missing_columns:
            raise FareDataError(
                "필수 열이 없습니다: " + ", ".join(missing_columns)
            )

        fares = []
        seen_keys = set()
        for line_number, row in enumerate(reader, start=2):
            if None in row:
                raise FareDataError(f"{line_number}행의 열 개수가 헤더와 다릅니다.")

            fare = {}
            for column in FARE_COLUMNS:
                value = row.get(column)
                if value is None or not value.strip():
                    raise FareDataError(
                        f"{line_number}행의 '{column}' 값이 비어 있습니다."
                    )
                fare[column] = value.strip()

            try:
                amount = int(fare["기본요금(원)"])
            except ValueError as error:
                raise FareDataError(
                    f"{line_number}행의 기본요금이 정수가 아닙니다."
                ) from error
            if amount < 0:
                raise FareDataError(f"{line_number}행의 기본요금이 음수입니다.")

            key = tuple(fare[column] for column in FARE_COLUMNS[:4])
            if key in seen_keys:
                raise FareDataError(f"{line_number}행에 중복된 요금 조합이 있습니다.")
            seen_keys.add(key)
            fares.append(fare)

    if not fares:
        raise FareDataError("CSV에 요금 데이터가 없습니다.")
    return fares


def _unique_values(fares: list[dict[str, str]], column: str) -> list[str]:
    return list(dict.fromkeys(fare[column] for fare in fares))


def _choose_option(prompt: str, options: list[str]) -> str | None:
    print(prompt)
    for index, option in enumerate(options, start=1):
        print(f"{index}. {option}")

    try:
        choice = input("번호를 입력하세요: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
        return None

    try:
        selected_index = int(choice) - 1
    except ValueError:
        selected_index = -1

    if selected_index < 0 or selected_index >= len(options):
        print("목록에 있는 번호를 선택해 주세요.")
        return None
    return options[selected_index]


def run_fare_comparison(project_root: Path) -> None:
    print("\n[요금 비교]")
    csv_path = project_root / "data" / "seoul_transit_fares.csv"
    if not csv_path.is_file():
        print("요금 데이터 CSV 파일을 찾을 수 없습니다.")
        print(f"필요한 파일 위치: {csv_path}")
        return

    try:
        fares = load_fares(csv_path)
    except (OSError, UnicodeError, csv.Error, FareDataError) as error:
        print(f"요금 데이터를 읽지 못했습니다: {error}")
        return

    transport = _choose_option(
        "교통수단을 선택해 주세요:",
        _unique_values(fares, "교통수단"),
    )
    if transport is None:
        return
    matching_fares = [fare for fare in fares if fare["교통수단"] == transport]

    fare_types = _unique_values(matching_fares, "요금 유형")
    if transport == "버스" or len(fare_types) > 1:
        fare_type = _choose_option("요금 유형을 선택해 주세요:", fare_types)
        if fare_type is None:
            return
        matching_fares = [
            fare for fare in matching_fares if fare["요금 유형"] == fare_type
        ]

    passenger = _choose_option(
        "승객 구분을 선택해 주세요:",
        _unique_values(matching_fares, "승객 구분"),
    )
    if passenger is None:
        return
    matching_fares = [
        fare for fare in matching_fares if fare["승객 구분"] == passenger
    ]

    print(
        "CSV에 등록된 결제 방식만 표시합니다. "
        "목록에 없는 방식의 요금은 확인할 수 없습니다."
    )
    payment_method = _choose_option(
        "결제 방식을 선택해 주세요:",
        _unique_values(matching_fares, "결제 방식"),
    )
    if payment_method is None:
        return

    selected_fares = [
        fare for fare in matching_fares if fare["결제 방식"] == payment_method
    ]
    if len(selected_fares) != 1:
        print("CSV에서 해당 조건에 맞는 요금을 하나로 확인할 수 없습니다.")
        print("임의로 요금을 계산하거나 선택하지 않습니다.")
        return

    fare = selected_fares[0]
    amount = int(fare["기본요금(원)"])
    print(f"\n{fare['교통수단']} - {fare['요금 유형']}")
    print(
        f"{fare['승객 구분']} / {fare['결제 방식']} 기본요금: "
        f"{amount:,}원"
    )
    print(f"확인 날짜: {fare['확인 날짜']}")
    print(f"출처: {fare['출처 URL']}")
    print("안내: CSV에 없는 거리 추가요금이나 환승 요금은 계산하지 않습니다.")
