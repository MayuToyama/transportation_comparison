import argparse
import csv
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN = (
    PROJECT_ROOT / "data" / "processed" / "subway_passengers_train.csv"
)
DEFAULT_TEST = PROJECT_ROOT / "data" / "processed" / "subway_passengers_test.csv"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

MONTH_COLUMN = "사용월"
FEATURE_COLUMNS = [
    "승차인원_1개월전",
    "승차인원_2개월전",
    "승차인원_3개월전",
]
TARGET_COLUMN = "승차인원"
REQUIRED_COLUMNS = [MONTH_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]


def read_dataset(path):
    frame = pd.read_csv(
        path,
        usecols=REQUIRED_COLUMNS,
        dtype={
            MONTH_COLUMN: "string",
            **{column: "int32" for column in FEATURE_COLUMNS},
            TARGET_COLUMN: "int32",
        },
        encoding="utf-8-sig",
    )
    if frame.empty:
        raise ValueError(f"데이터가 비어 있습니다: {path}")
    if frame.isna().any().any():
        raise ValueError(f"필수 열에 결측치가 있습니다: {path}")
    if (frame[FEATURE_COLUMNS + [TARGET_COLUMN]] < 0).any().any():
        raise ValueError(f"승차 인원에 음수가 있습니다: {path}")
    if not frame[MONTH_COLUMN].str.fullmatch(r"\d{6}").all():
        raise ValueError(f"사용월이 YYYYMM 형식이 아닙니다: {path}")
    return frame


def make_models(n_jobs):
    return {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=40,
            max_depth=14,
            min_samples_leaf=20,
            max_samples=0.05,
            bootstrap=True,
            n_jobs=n_jobs,
            random_state=42,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=100,
            learning_rate=0.1,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        ),
    }


def regression_metrics(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def prepare_arrays(frame):
    features = frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32, copy=True)
    target = frame[TARGET_COLUMN].to_numpy(dtype=np.float64, copy=True)
    months = frame[MONTH_COLUMN].to_numpy(dtype=str, copy=True)
    return features, target, months


def train_and_evaluate(train_path, test_path, model_dir, validation_months, n_jobs):
    train_path = train_path.resolve(strict=True)
    test_path = test_path.resolve(strict=True)
    model_dir = model_dir.resolve()
    if train_path == test_path:
        raise ValueError("학습 파일과 테스트 파일은 서로 달라야 합니다.")
    if validation_months < 1:
        raise ValueError("--validation-months는 1 이상이어야 합니다.")
    if n_jobs < 1:
        raise ValueError("--n-jobs는 1 이상이어야 합니다.")

    train_frame = read_dataset(train_path)
    train_x, train_y, train_months = prepare_arrays(train_frame)
    del train_frame

    months = np.unique(train_months)
    if len(months) <= validation_months:
        raise ValueError(
            f"학습 자료의 월 수({len(months)})가 검증 기간 "
            f"({validation_months}개월)보다 많아야 합니다."
        )
    validation_start = months[-validation_months]
    fit_mask = train_months < validation_start
    validation_mask = ~fit_mask
    if not fit_mask.any() or not validation_mask.any():
        raise ValueError("시간 순 검증 구간을 만들 수 없습니다.")

    fit_x, fit_y = train_x[fit_mask], train_y[fit_mask]
    validation_x, validation_y = train_x[validation_mask], train_y[validation_mask]
    validation_target_months = train_months[validation_mask]
    validation_month_range = (
        validation_target_months.min(),
        validation_target_months.max(),
    )
    del fit_mask, validation_mask, validation_target_months

    print(
        f"학습 데이터: {len(train_x):,}행, "
        f"{train_months.min()}~{train_months.max()}"
    )
    print(
        f"학습 내부 검증: {len(validation_x):,}행, "
        f"{validation_month_range[0]}~{validation_month_range[1]}"
    )
    print(f"입력 특성: {', '.join(FEATURE_COLUMNS)}")
    print(f"예측 대상: {TARGET_COLUMN}")

    models = make_models(n_jobs)
    validation_results = {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(fit_x, fit_y)
        validation_predictions = model.predict(validation_x)
        elapsed = time.perf_counter() - start
        validation_results[name] = regression_metrics(
            validation_y, validation_predictions
        )
        print(
            f"[검증] {name}: MAE={validation_results[name]['mae']:.3f}, "
            f"RMSE={validation_results[name]['rmse']:.3f}, "
            f"R2={validation_results[name]['r2']:.5f}, "
            f"fit+predict={elapsed:.1f}s"
        )
        del validation_predictions

    selected_name = min(
        validation_results,
        key=lambda name: validation_results[name]["rmse"],
    )
    print(f"검증 RMSE 기준 선택 모델: {selected_name}")
    del fit_x, fit_y, validation_x, validation_y

    test_frame = read_dataset(test_path)
    test_x, test_y, test_months = prepare_arrays(test_frame)
    if train_months.max() >= test_months.min():
        raise ValueError(
            "학습 대상 월과 테스트 대상 월이 시간순으로 분리되어 있지 않습니다."
        )
    test_month_range = (test_months.min(), test_months.max())
    del test_frame
    print(
        f"최종 테스트: {len(test_x):,}행, "
        f"{test_month_range[0]}~{test_month_range[1]}"
    )

    result_rows = []
    selected_model = None
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(train_x, train_y)
        fit_seconds = time.perf_counter() - start
        start = time.perf_counter()
        predictions = model.predict(test_x)
        predict_seconds = time.perf_counter() - start
        test_metrics = regression_metrics(test_y, predictions)
        validation_metrics = validation_results[name]
        result_rows.append(
            {
                "model": name,
                "validation_mae": validation_metrics["mae"],
                "validation_rmse": validation_metrics["rmse"],
                "validation_r2": validation_metrics["r2"],
                "test_mae": test_metrics["mae"],
                "test_rmse": test_metrics["rmse"],
                "test_r2": test_metrics["r2"],
                "full_train_fit_seconds": fit_seconds,
                "test_predict_seconds": predict_seconds,
                "selected_by_validation": name == selected_name,
            }
        )
        print(
            f"[최종 테스트] {name}: MAE={test_metrics['mae']:.3f}, "
            f"RMSE={test_metrics['rmse']:.3f}, "
            f"R2={test_metrics['r2']:.5f}, "
            f"fit={fit_seconds:.1f}s, predict={predict_seconds:.1f}s"
        )
        if name == selected_name:
            selected_model = model
        del predictions

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "subway_passenger_model.joblib"
    metrics_path = model_dir / "subway_model_metrics.csv"
    joblib.dump(
        {
            "model": selected_model,
            "model_name": selected_name,
            "feature_columns": FEATURE_COLUMNS,
            "target_column": TARGET_COLUMN,
            "validation_month_range": validation_month_range,
            "test_month_range": test_month_range,
        },
        model_path,
    )
    with metrics_path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)

    print(f"검증 기준 최종 모델 저장: {model_path}")
    print(f"성능 비교표 저장: {metrics_path}")


def main():
    parser = argparse.ArgumentParser(
        description="지하철 승차 인원 회귀 모델을 비교·평가합니다."
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--validation-months",
        type=int,
        default=12,
        help="학습 CSV의 마지막 몇 개월을 시간순 검증에 사용할지",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Random Forest 작업자 수 (메모리 절약 기본값: 1)",
    )
    args = parser.parse_args()
    train_and_evaluate(
        args.train,
        args.test,
        args.model_dir,
        args.validation_months,
        args.n_jobs,
    )


if __name__ == "__main__":
    main()
