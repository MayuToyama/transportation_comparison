from pathlib import Path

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
    print("1. 대중교통 이용량 예측")
    print("2. 이동 시간 비교")
    print("3. 요금 비교")
    print("0. 프로그램 종료")
    print("-" * 42)


def predict_passenger_volume():
    print("\n[대중교통 이용량 예측]")
    if not MODEL_PATH.is_file():
        print("학습된 예측 모델이 없어 아직 승차 인원을 예측할 수 없습니다.")
        print("모델이 준비되기 전까지 예측 결과를 표시하지 않습니다.")
        return

    print("모델 파일은 있지만 사용자 입력 및 예측 기능은 아직 연결되지 않았습니다.")
    print("현재는 예측 결과를 표시하지 않습니다.")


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
