# transportation_comparison

이 SW는 사용자에게 가장 적합한 교통수단을 분석합니다.

## 지하철 승차 인원 학습 데이터 준비

전처리된 `data/processed/subway_passengers_processed.csv`가 준비된 뒤 다음 명령으로 학습·테스트 CSV를 생성합니다.

```powershell
python .\prepare_subway_training_data.py
```

각 행은 같은 노선·역·시간대의 다음 달 승차 인원을 대상으로 하며, 직전 1·2·3개월 승차 인원을 입력 특성으로 포함합니다. 필요한 과거 월이 연속해서 존재하지 않는 행은 제외합니다. 최신 12개월을 테스트 데이터로 분리하며, `--test-months`로 테스트 기간을 변경할 수 있습니다.

전처리 시 완전히 동일한 원본 행은 한 번만 유지하고, 같은 사용월·노선·역에서 승하차 값이 서로 다른 행이 있으면 해당 역·월 그룹 전체를 제외합니다. 학습 데이터 준비 시 중복된 월·노선·역·시간대 키가 발견되면 합산하지 않고 오류를 냅니다. 결과는 `data/processed/subway_passengers_train.csv`와 `data/processed/subway_passengers_test.csv`에 저장되며 입력 CSV는 수정하지 않습니다.

## 지하철 승차 인원 회귀 모델

필요한 라이브러리를 설치한 뒤 다음 명령으로 Linear Regression, Random Forest, HistGradientBoosting을 비교합니다.

```powershell
python -m pip install -r requirements.txt
python .\train_subway_regression.py
```

세 모델 모두 과거 1·2·3개월 승차 인원만 입력으로 사용합니다. 모델 선택은 학습 CSV의 마지막 12개월을 시간순 검증해 결정하며, 테스트 CSV는 모델을 전체 학습 데이터로 다시 학습한 뒤 최종 성능을 한 번 평가하는 데만 사용합니다. MAE·RMSE·R² 비교표는 `models/subway_model_metrics.csv`, 검증 기준으로 선택된 최종 모델은 `models/subway_passenger_model.joblib`에 저장됩니다.

## 대중교통 비교 프로그램 실행

프로젝트 루트에서 다음 명령으로 한국어 메뉴를 실행합니다.

```powershell
python .\app.py
```

2번 이동 시간 기능은 같은 지하철 노선에서 CSV에 기록된 구간 시간으로 경로를 계산합니다. 데이터 파일은 프로젝트 `data` 폴더를 먼저 확인하고, 없으면 `Downloads/data`에서 찾습니다. 환승·버스 이동 시간과 대기 시간은 계산하지 않습니다. 방향 구분이 없는 구간 시간은 양방향 동일하다고 가정한 추정치로 표시합니다. CSV에 지선 연결역이 명시되지 않은 경로는 연결하지 않고 계산 불가로 안내합니다.

3번 요금 기능은 `data/seoul_transit_fares.csv`에서 교통수단·버스 유형·승객 구분·결제 방식에 맞는 기본요금을 읽습니다. CSV에 없는 요금 조합이나 거리 추가요금·환승 요금은 임의로 계산하지 않습니다.
