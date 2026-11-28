import csv
import pickle
from pathlib import Path
import sys

import joblib
import numpy as np

from fare_comparison import run_fare_comparison
from travel_time import (
    SubwayTimeNetwork,
    TravelTimeDataError,
    find_subway_time_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "subway_passenger_model.joblib"


def show_menu():
    print()
    print("=" * 42)
    print("          대중교통 비교 프로그램")
    print("=" * 42)
    print("1. 대중교통 혼잡도 예측")
    print("2. 이동 시간 비교")
    print("3. 요금 비교")
    print("0. 프로그램 종료")
    print("-" * 42)


def choose_option(prompt, options):
    for index, option in enumerate(options, start=1):
        print(f"{index}. {option}")
    print("0. 취소")

    while True:
        try:
            choice = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print("\n선택이 취소되었습니다.")
            return None

        if choice == "0":
            return None
        if choice.isdigit() and 1 <= int(choice) <= len(options):
            return options[int(choice) - 1]
        print(f"1~{len(options)} 사이의 번호를 선택해 주세요. (0: 취소)")


def month_order(month_text):
    if (
        not isinstance(month_text, str)
        or len(month_text) != 6
        or not month_text.isdigit()
        or not 1 <= int(month_text[4:]) <= 12
    ):
        raise ValueError(f"사용월 형식이 올바르지 않습니다: {month_text!r}")
    return int(month_text[:4]) * 12 + int(month_text[4:]) - 1


def format_month(month_index):
    year, month_offset = divmod(month_index, 12)
    return f"{year:04d}-{month_offset + 1:02d}"


def load_recent_passengers(csv_path, selected_key):
    required_columns = {
        "사용월",
        "호선명",
        "지하철역",
        "시간대",
        "승차인원",
    }
    monthly_passengers = {}

    with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
            raise ValueError("가공 승차인원 CSV에 필요한 열이 없습니다.")

        for row in reader:
            row_key = (
                row["호선명"],
                row["지하철역"],
                row["시간대"],
            )
            if row_key != selected_key:
                continue

            month_text = row["사용월"]
            order = month_order(month_text)
            try:
                passengers = int(row["승차인원"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{month_text} 승차인원 값이 정수가 아닙니다."
                ) from error
            if passengers < 0:
                raise ValueError(f"{month_text} 승차인원에 음수가 있습니다.")
            if order in monthly_passengers:
                raise ValueError(
                    f"{month_text}에 선택 조합의 중복 데이터가 있습니다."
                )
            monthly_passengers[order] = passengers

    if len(monthly_passengers) < 3:
        raise ValueError("선택 조합의 월별 데이터가 3개월보다 적습니다.")

    latest_orders = sorted(monthly_passengers)[-3:]
    if (
        latest_orders[1] - latest_orders[0] != 1
        or latest_orders[2] - latest_orders[1] != 1
    ):
        raise ValueError("최근 승차 데이터가 실제 달력 기준 3개월 연속이 아닙니다.")

    input_data = np.asarray(
        [monthly_passengers[order] for order in reversed(latest_orders)],
        dtype=np.float64,
    )
    target_month = format_month(latest_orders[-1] + 1)
    source_months = [format_month(order) for order in reversed(latest_orders)]
    return input_data, target_month, source_months


def predict_passenger_volume():
    print("\n[대중교통 혼잡도 예측]")
    if not MODEL_PATH.is_file():
        print(f"학습된 예측 모델 파일을 찾을 수 없습니다: {MODEL_PATH}")
        return

    try:
        model_data = joblib.load(MODEL_PATH)
        series_models = model_data["series_models"]
    except (
        OSError,
        EOFError,
        ImportError,
        AttributeError,
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
        pickle.UnpicklingError,
    ) as error:
        print(f"예측 모델을 불러오거나 읽지 못했습니다: {error}")
        return

    if not isinstance(series_models, dict) or not series_models:
        print("모델 파일에 예측 가능한 노선·역·시간대 정보가 없습니다.")
        return

    available_keys = list(series_models)
    if any(
        not isinstance(key, tuple)
        or len(key) != 3
        or any(not isinstance(value, str) for value in key)
        for key in available_keys
    ):
        print("모델 파일의 노선·역·시간대 키 형식이 올바르지 않습니다.")
        return

    lines = sorted({key[0] for key in available_keys})
    selected_line = choose_option("노선을 선택하세요 (번호): ", lines)
    if selected_line is None:
        return

    stations = sorted({
        key[1] for key in available_keys if key[0] == selected_line
    })
    selected_station = choose_option("역을 선택하세요 (번호): ", stations)
    if selected_station is None:
        return

    time_periods = sorted({
        key[2]
        for key in available_keys
        if key[0] == selected_line and key[1] == selected_station
    })
    selected_time = choose_option("시간대를 선택하세요 (번호): ", time_periods)
    if selected_time is None:
        return

    selected_key = (selected_line, selected_station, selected_time)
    model_entry = series_models.get(selected_key)
    if model_entry is None:
        print("선택한 조합의 학습 모델이 없어 예측할 수 없습니다.")
        return

    data_path = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "subway_passengers_processed.csv"
    )
    if not data_path.is_file():
        print(f"월별 승차인원 CSV 파일을 찾을 수 없습니다: {data_path}")
        return

    try:
        input_data, target_month, source_months = load_recent_passengers(
            data_path,
            selected_key,
        )
    except (OSError, csv.Error, ValueError) as error:
        print(f"최근 승차인원을 읽을 수 없어 예측하지 않습니다: {error}")
        return

    try:
        model = model_entry["model"]
        x_mean = np.asarray(model["x_mean"], dtype=np.float64)
        x_std = np.asarray(model["x_std"], dtype=np.float64)
        coefficients = np.asarray(model["coefficients"], dtype=np.float64)
        y_mean = float(model["y_mean"])
        y_std = float(model["y_std"])
        thresholds = model_entry["crowding_thresholds"]
        p33 = float(thresholds["p33"])
        p67 = float(thresholds["p67"])
    except (
        KeyError,
        TypeError,
        ValueError,
        OverflowError,
    ) as error:
        print(f"선택 조합의 모델 또는 혼잡 경계값이 올바르지 않습니다: {error}")
        return

    if (
        x_mean.shape != (3,)
        or x_std.shape != (3,)
        or coefficients.shape != (3,)
        or not np.isfinite(x_mean).all()
        or not np.isfinite(x_std).all()
        or not np.isfinite(coefficients).all()
        or not np.isfinite(y_mean)
        or not np.isfinite(y_std)
        or not np.isfinite(p33)
        or not np.isfinite(p67)
        or np.any(x_std == 0)
        or y_std == 0
        or p33 < 0
        or p67 < p33
    ):
        print("선택 조합의 모델 또는 혼잡 경계값 형식이 올바르지 않습니다.")
        return

    x_scaled = (input_data - x_mean) / x_std
    prediction_scaled = x_scaled @ coefficients
    prediction = prediction_scaled * y_std + y_mean
    if not np.isfinite(prediction):
        print("모델이 유효한 예측값을 계산하지 못했습니다.")
        return

    predicted_passengers = max(0, int(np.floor(float(prediction) + 0.5)))
    if float(prediction) < p33:
        crowding_level = "여유"
    elif float(prediction) < p67:
        crowding_level = "보통"
    else:
        crowding_level = "혼잡"

    print(f"\n선택 조합: {selected_line} / {selected_station} / {selected_time}")
    print(f"사용한 승차 데이터 월: {', '.join(source_months)}")
    print(f"예측 대상 월: {target_month}")
    print(f"예상 승차 인원: {predicted_passengers:,}명")
    print(f"과거 이용량 대비 안내: {crowding_level}")
    print(
        "※ 실제 열차 내부 혼잡도가 아니라 동일 역·시간대의 "
        "과거 승차인원 분포에 따른 상대적 이용량 안내입니다. "
        "공식 혼잡도 기준이 아닙니다."
    )


def compare_travel_time():
    print("\n[이동 시간 비교]")
    csv_path = find_subway_time_csv(PROJECT_ROOT)
    if csv_path is None:
        expected = PROJECT_ROOT / "data" / "서울교통공사_역간거리.csv"
        print("지하철 역간 시간 데이터 파일을 찾을 수 없습니다.")
        print(f"파일을 다음 위치에 두면 사용할 수 있습니다: {expected}")
        return

    try:
        network = SubwayTimeNetwork.from_csv(csv_path)
    except (OSError, TravelTimeDataError) as error:
        print(f"역간 시간 데이터를 읽지 못했습니다: {error}")
        return

    print("현재 계산 범위는 같은 지하철 노선 안의 이동입니다.")
    print("환승 시간과 버스 이동 시간은 이 데이터에 없어 계산하지 않습니다.")
    try:
        origin = input("출발역을 입력하세요: ").strip()
        destination = input("도착역을 입력하세요: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되었습니다.")
        return

    if not origin or not destination:
        print("출발역과 도착역을 모두 입력해 주세요.")
        return
    if origin not in network.lines_by_station:
        print(f"'{origin}'은 역간 시간 데이터에서 찾을 수 없습니다.")
        return
    if destination not in network.lines_by_station:
        print(f"'{destination}'은 역간 시간 데이터에서 찾을 수 없습니다.")
        return

    common_lines = network.common_lines(origin, destination)
    if not common_lines:
        print("두 역이 같은 노선에 없습니다.")
        print("환승 연결·환승 시간 데이터가 없어 이 경로는 계산할 수 없습니다.")
        return

    if len(common_lines) == 1:
        line = common_lines[0]
    else:
        print("두 역이 함께 있는 노선을 선택해 주세요:")
        for available_line in common_lines:
            print(f"  {available_line}호선")
        try:
            line = input("호선 번호: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n입력이 취소되었습니다.")
            return
        if line not in common_lines:
            print("목록에 있는 호선 번호를 선택해 주세요.")
            return

    result = network.shortest_route(line, origin, destination)
    if result is None:
        print("CSV에 연결된 경로가 없어 이동 시간을 계산할 수 없습니다.")
        return

    total_seconds, route = result
    minutes, seconds = divmod(total_seconds, 60)
    print(f"\n{line}호선 데이터 기준 이동 시간(추정): {minutes}분 {seconds}초")
    print("경로: " + " → ".join(route))
    print(
        "참고: 방향별 시간이 없어 구간 시간을 양방향 동일하게 적용했습니다. "
        "대기·환승·정차 시간은 포함하지 않습니다."
    )


def compare_fares():
    run_fare_comparison(PROJECT_ROOT)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    actions = {
        "1": predict_passenger_volume,
        "2": compare_travel_time,
        "3": compare_fares,
    }

    print("대중교통 비교 SW에 오신 것을 환영합니다.")
    while True:
        show_menu()
        try:
            choice = input("메뉴 번호를 입력하세요: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n프로그램을 종료합니다.")
            break

        if choice == "0":
            print("프로그램을 종료합니다.")
            break

        action = actions.get(choice)
        if action is None:
            print("올바른 메뉴 번호를 입력해 주세요. (0~3)")
            continue

        action()


if __name__ == "__main__":
    main()