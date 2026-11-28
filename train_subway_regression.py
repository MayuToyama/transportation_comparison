import argparse
import csv
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_TRAIN = (
    PROJECT_ROOT / "data" / "processed" / "subway_passengers_train.csv"
)
DEFAULT_TEST = (
    PROJECT_ROOT / "data" / "processed" / "subway_passengers_test.csv"
)
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"

KEY_COLUMNS = ["호선명", "지하철역", "시간대"]
MONTH_COLUMN = "사용월"
FEATURE_COLUMNS = [
    "승차인원_1개월전",
    "승차인원_2개월전",
    "승차인원_3개월전",
]
TARGET_COLUMN = "승차인원"
REQUIRED_COLUMNS = [
    MONTH_COLUMN,
    *KEY_COLUMNS,
    *FEATURE_COLUMNS,
    TARGET_COLUMN,
]

VALIDATION_MONTHS = 12
MIN_TRAINING_SAMPLES = 60
RIDGE_ALPHAS = [0.01, 0.1, 1, 10, 100]


def month_order(month_values, path):
    month_strings = pd.Series(month_values, dtype="string")
    valid_format = month_strings.str.fullmatch(r"\d{6}")
    if not valid_format.all():
        raise ValueError(f"사용월이 YYYYMM 형식이 아닙니다: {path}")

    years = month_strings.str.slice(0, 4).astype(np.int32).to_numpy()
    months = month_strings.str.slice(4, 6).astype(np.int32).to_numpy()
    if ((months < 1) | (months > 12)).any():
        raise ValueError(f"유효하지 않은 사용월이 있습니다: {path}")

    return years.astype(np.int64) * 12 + months.astype(np.int64) - 1


def read_dataset(path):
    frame = pd.read_csv(
        path,
        usecols=REQUIRED_COLUMNS,
        dtype={
            MONTH_COLUMN: "string",
            **{column: "string" for column in KEY_COLUMNS},
            **{column: "int32" for column in FEATURE_COLUMNS},
            TARGET_COLUMN: "int32",
        },
        encoding="utf-8-sig",
    )

    if frame.empty or frame.isna().any().any():
        raise ValueError(f"데이터가 비어 있거나 결측치가 있습니다: {path}")
    if (frame[KEY_COLUMNS].apply(lambda column: column.str.strip() == "")).any().any():
        raise ValueError(f"노선·역·시간대 값이 비어 있습니다: {path}")
    if (frame[FEATURE_COLUMNS + [TARGET_COLUMN]] < 0).any().any():
        raise ValueError(f"승차 인원에 음수가 있습니다: {path}")

    frame["_month_order"] = month_order(frame[MONTH_COLUMN], path)
    if frame.duplicated(KEY_COLUMNS + [MONTH_COLUMN]).any():
        raise ValueError(
            f"같은 월·노선·역·시간대 조합이 중복되어 있습니다: {path}"
        )

    for column in KEY_COLUMNS:
        frame[column] = frame[column].astype("category")

    return frame


def fit_ridge(x, y, alpha):
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    x_std[x_std == 0] = 1

    y_mean = y.mean()
    y_std = y.std()
    if y_std == 0:
        y_std = 1

    x_scaled = (x - x_mean) / x_std
    y_scaled = (y - y_mean) / y_std
    gram = x_scaled.T @ x_scaled
    rhs = x_scaled.T @ y_scaled
    coefficients = np.linalg.lstsq(
        gram + alpha * np.eye(x.shape[1]),
        rhs,
        rcond=None,
    )[0]

    return {
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": float(y_mean),
        "y_std": float(y_std),
        "coefficients": coefficients,
        "alpha": float(alpha),
    }


def fit_ols(x, y):
    x_mean = x.mean(axis=0)
    x_std = x.std(axis=0)
    x_std[x_std == 0] = 1

    y_mean = y.mean()
    y_std = y.std()
    if y_std == 0:
        y_std = 1

    x_scaled = (x - x_mean) / x_std
    y_scaled = (y - y_mean) / y_std
    coefficients = np.linalg.lstsq(
        x_scaled,
        y_scaled,
        rcond=None,
    )[0]

    return {
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": float(y_mean),
        "y_std": float(y_std),
        "coefficients": coefficients,
        "alpha": 0.0,
    }


def predict(model, x):
    x_scaled = (x - model["x_mean"]) / model["x_std"]
    prediction_scaled = x_scaled @ model["coefficients"]
    return prediction_scaled * model["y_std"] + model["y_mean"]


def contiguous_sample_mask(months, x, y, sample_rows=None):
    """Keep only rows whose three lag months exist consecutively and match."""
    row_count = len(months)
    if sample_rows is None:
        sample_rows = np.ones(row_count, dtype=bool)

    valid = np.zeros(row_count, dtype=bool)
    if row_count < 4:
        return valid

    consecutive = (
        (months[1:-2] - months[:-3] == 1)
        & (months[2:-1] - months[1:-2] == 1)
        & (months[3:] - months[2:-1] == 1)
    )
    candidate_indices = np.arange(3, row_count)
    candidates = candidate_indices[consecutive]
    candidates = candidates[sample_rows[candidates]]
    if not len(candidates):
        return valid

    expected_lags = np.column_stack(
        (y[candidates - 1], y[candidates - 2], y[candidates - 3])
    )
    if not np.array_equal(x[candidates], expected_lags):
        mismatch = np.flatnonzero(
            np.any(x[candidates] != expected_lags, axis=1)
        )[0]
        row_index = candidates[mismatch]
        raise ValueError(
            "연속 월의 승차인원과 lag 값이 일치하지 않습니다. "
            f"사용월={format_month(months[row_index])}"
        )

    valid[candidates] = True
    return valid


def format_month(order):
    return f"{order // 12:04d}{order % 12 + 1:02d}"


def series_key(group_key):
    if not isinstance(group_key, tuple):
        group_key = (group_key,)
    return tuple(str(value) for value in group_key)


def metric_accumulator():
    return {
        "count": 0,
        "sum_absolute_error": 0.0,
        "sum_squared_error": 0.0,
        "sum_actual": 0.0,
        "sum_actual_squared": 0.0,
        "series_count": 0,
    }


def add_metrics(accumulator, actual, predicted):
    errors = actual - predicted
    accumulator["count"] += len(actual)
    accumulator["sum_absolute_error"] += float(np.abs(errors).sum())
    accumulator["sum_squared_error"] += float(np.square(errors).sum())
    accumulator["sum_actual"] += float(actual.sum())
    accumulator["sum_actual_squared"] += float(np.square(actual).sum())
    accumulator["series_count"] += 1


def finish_metrics(accumulator):
    count = accumulator["count"]
    if count == 0:
        raise ValueError("평가 가능한 연속 월 데이터가 없습니다.")

    mae = accumulator["sum_absolute_error"] / count
    mse = accumulator["sum_squared_error"] / count
    total_sum_squares = (
        accumulator["sum_actual_squared"]
        - accumulator["sum_actual"] ** 2 / count
    )
    r2 = (
        1 - accumulator["sum_squared_error"] / total_sum_squares
        if total_sum_squares > 0 else 0.0
    )

    return {
        "sample_count": count,
        "series_count": accumulator["series_count"],
        "mae": float(mae),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2),
    }


def train_and_evaluate(train_path, test_path, model_dir):
    start = time.perf_counter()
    train_path = train_path.resolve(strict=True)

    train_frame = read_dataset(train_path)
    train_months = train_frame["_month_order"].to_numpy(dtype=np.int64)
    unique_months = np.unique(train_months)
    if len(unique_months) <= VALIDATION_MONTHS:
        raise ValueError("학습 CSV의 월 수가 시간순 검증에 부족합니다.")

    validation_start = unique_months[-VALIDATION_MONTHS]
    validation_month_values = unique_months[-VALIDATION_MONTHS:]
    validation_start_text = format_month(validation_start)
    validation_end_text = format_month(validation_month_values[-1])

    candidate_names = [("OLS", 0.0)] + [
        (f"Ridge alpha={alpha:g}", alpha) for alpha in RIDGE_ALPHAS
    ]
    validation_stats = {
        name: metric_accumulator() for name, _ in candidate_names
    }

    groups = train_frame.groupby(
        KEY_COLUMNS,
        observed=True,
        sort=False,
    )
    for group_key, group in groups:
        key = series_key(group_key)
        group = group.sort_values("_month_order")
        months = group["_month_order"].to_numpy(dtype=np.int64)
        x = group[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        y = group[TARGET_COLUMN].to_numpy(dtype=np.float64)
        contiguous = contiguous_sample_mask(months, x, y)

        fit_mask = contiguous & (months < validation_start)
        validation_mask = contiguous & (months >= validation_start)
        fit_count = int(fit_mask.sum())
        validation_count = int(validation_mask.sum())

        if fit_count >= MIN_TRAINING_SAMPLES:
            fit_x = x[fit_mask]
            fit_y = y[fit_mask]

        if (
            fit_count < MIN_TRAINING_SAMPLES
            or validation_count != VALIDATION_MONTHS
        ):
            continue

        validation_x = x[validation_mask]
        validation_y = y[validation_mask]
        for name, alpha in candidate_names:
            model = fit_ols(fit_x, fit_y) if alpha == 0 else fit_ridge(
                fit_x, fit_y, alpha
            )
            predictions = predict(model, validation_x)
            add_metrics(validation_stats[name], validation_y, predictions)

    validation_rows = []
    for name, alpha in candidate_names:
        metrics = finish_metrics(validation_stats[name])
        validation_rows.append({
            "split": "validation",
            "model": name,
            "alpha": alpha,
            "start_month": validation_start_text,
            "end_month": validation_end_text,
            **metrics,
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "r2": metrics["r2"],
            "selected_by_validation": False,
        })

    selected_index = min(
        range(len(validation_rows)),
        key=lambda index: validation_rows[index]["rmse"],
    )
    selected_row = validation_rows[selected_index]
    selected_alpha = selected_row["alpha"]
    selected_name = selected_row["model"]
    selected_row["selected_by_validation"] = True

    print(
        f"학습 파일: {len(train_frame):,}행, "
        f"{format_month(int(unique_months[0]))}~"
        f"{format_month(int(unique_months[-1]))}"
    )
    print(
        f"시간순 검증: {validation_start_text}~{validation_end_text}; "
        f"유효 조합 {validation_stats[selected_name]['series_count']:,}개"
    )
    print(f"최소 연속 학습 행 수: {MIN_TRAINING_SAMPLES}")
    print("\n===== 검증 비교 (MAE / RMSE / R²) =====")
    for row in validation_rows:
        print(
            f"{row['model']}: MAE={row['mae']:.3f}, "
            f"RMSE={row['rmse']:.3f}, R²={row['r2']:.5f}"
        )
    print(f"검증 기준 선택: {selected_name}")

    series_models = {}
    series_model_exclusion_reasons = {}
    group_history = {}
    pooled_training_x = []
    pooled_training_y = []
    train_end_order = int(unique_months[-1])
    groups = train_frame.groupby(
        KEY_COLUMNS,
        observed=True,
        sort=False,
    )
    for group_key, group in groups:
        key = series_key(group_key)
        group = group.sort_values("_month_order")
        months = group["_month_order"].to_numpy(dtype=np.int64)
        x = group[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        y = group[TARGET_COLUMN].to_numpy(dtype=np.float64)
        contiguous = contiguous_sample_mask(months, x, y)
        training_mask = contiguous

        if contiguous.any():
            pooled_training_x.append(x[contiguous])
            pooled_training_y.append(y[contiguous])

        training_count = int(training_mask.sum())
        if training_count < MIN_TRAINING_SAMPLES:
            series_model_exclusion_reasons[key] = "insufficient_contiguous_training"
            continue
        if int(months[training_mask].max()) != train_end_order:
            series_model_exclusion_reasons[key] = "training_data_not_current"
            continue

        training_x = x[training_mask]
        training_y = y[training_mask]
        model = (
            fit_ols(training_x, training_y)
            if selected_alpha == 0
            else fit_ridge(training_x, training_y, selected_alpha)
        )
        q33, q67 = np.percentile(training_y, [33, 67])
        group_history[key] = (
            months[-3:].copy(),
            y[-3:].copy(),
        )
        series_models[key] = {
            "model": model,
            "sample_count": int(len(training_y)),
            "train_month_start": format_month(int(months[training_mask].min())),
            "train_month_end": format_month(int(months[training_mask].max())),
            "crowding_thresholds": {
                "p33": float(q33),
                "p67": float(q67),
                "source": "full training CSV",
                "official": False,
            },
        }

    if not series_models:
        raise ValueError("저장할 조합별 모델이 없습니다.")
    expected_train_end = format_month(int(unique_months[-1]))
    if any(
        model["train_month_end"] != expected_train_end
        for model in series_models.values()
    ):
        raise ValueError(
            "저장 모델 중 학습 종료월이 전체 학습 기간과 다른 조합이 있습니다."
        )
    if not pooled_training_x:
        raise ValueError("연속 월 학습 표본이 없습니다.")

    pooled_x = np.concatenate(pooled_training_x, axis=0)
    pooled_y = np.concatenate(pooled_training_y, axis=0)
    legacy_model = (
        fit_ols(pooled_x, pooled_y)
        if selected_alpha == 0
        else fit_ridge(pooled_x, pooled_y, selected_alpha)
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "subway_passenger_model.joblib"
    metrics_path = model_dir / "subway_model_metrics.csv"
    model_data = {
        # 기존 app.py가 기대하는 전역 모델 키도 유지합니다.
        "model": legacy_model,
        "model_name": selected_name,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "series_key_columns": KEY_COLUMNS,
        "series_models": series_models,
        "min_training_samples": MIN_TRAINING_SAMPLES,
        "validation_month_range": (
            validation_start_text,
            validation_end_text,
        ),
        "training_month_range": (
            format_month(int(unique_months[0])),
            format_month(int(unique_months[-1])),
        ),
        "train_month_end": format_month(int(unique_months[-1])),
        "crowding_guideline": (
            "역·노선·시간대별 학습 승차인원의 33·67 백분위 상대 안내이며 "
            "공식 혼잡 기준이 아닙니다."
        ),
    }
    joblib.dump(model_data, model_path, compress=3)

    # 테스트 파일은 모델과 훈련 전용 경계값을 저장한 뒤 읽고 평가합니다.
    test_path = test_path.resolve(strict=True)
    test_frame = read_dataset(test_path)
    test_months = test_frame["_month_order"].to_numpy(dtype=np.int64)
    if train_months.max() >= test_months.min():
        raise ValueError("학습 데이터와 테스트 데이터의 기간이 겹칩니다.")

    test_stats = metric_accumulator()
    test_excluded_by_reason = {
        "insufficient_contiguous_training": 0,
        "training_data_not_current": 0,
        "no_training_series": 0,
    }
    test_rows_nonconsecutive = 0
    test_groups = test_frame.groupby(
        KEY_COLUMNS,
        observed=True,
        sort=False,
    )
    for group_key, group in test_groups:
        key = series_key(group_key)
        series_model = series_models.get(key)
        if series_model is None:
            reason = series_model_exclusion_reasons.get(
                key,
                "no_training_series",
            )
            test_excluded_by_reason[reason] += len(group)
            continue

        group = group.sort_values("_month_order")
        test_series_months = group["_month_order"].to_numpy(dtype=np.int64)
        test_x = group[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        test_y = group[TARGET_COLUMN].to_numpy(dtype=np.float64)
        history_months, history_y = group_history[key]

        combined_months = np.concatenate(
            (history_months, test_series_months)
        )
        combined_y = np.concatenate((history_y, test_y))
        combined_x = np.zeros((len(combined_months), len(FEATURE_COLUMNS)))
        combined_x[len(history_months):] = test_x
        sample_rows = np.zeros(len(combined_months), dtype=bool)
        sample_rows[len(history_months):] = True
        test_contiguous = contiguous_sample_mask(
            combined_months,
            combined_x,
            combined_y,
            sample_rows,
        )[len(history_months):]

        test_rows_nonconsecutive += len(group) - int(test_contiguous.sum())
        if not test_contiguous.any():
            continue
        predictions = predict(
            series_model["model"],
            test_x[test_contiguous],
        )
        add_metrics(
            test_stats,
            test_y[test_contiguous],
            predictions,
        )

    test_rows_evaluated = test_stats["count"]
    test_total_rows = len(test_frame)
    test_rows_without_model = sum(test_excluded_by_reason.values())
    if (
        test_rows_evaluated
        + test_rows_without_model
        + test_rows_nonconsecutive
        != test_total_rows
    ):
        raise ValueError(
            "테스트 행 집계가 일치하지 않습니다: "
            f"전체={test_total_rows}, 평가={test_rows_evaluated}, "
            f"모델없음={test_rows_without_model}, "
            f"연속월불가={test_rows_nonconsecutive}"
        )

    test_metrics = finish_metrics(test_stats)
    if test_metrics["sample_count"] != test_rows_evaluated:
        raise ValueError("테스트 지표의 표본 수가 예측 대상 행 수와 다릅니다.")
    test_row = {
        "split": "test",
        "model": selected_name,
        "alpha": selected_alpha,
        "start_month": format_month(int(test_months.min())),
        "end_month": format_month(int(test_months.max())),
        **test_metrics,
        "mae": test_metrics["mae"],
        "rmse": test_metrics["rmse"],
        "r2": test_metrics["r2"],
        "selected_by_validation": True,
    }
    result_rows = validation_rows + [test_row]
    metrics_columns = [
        "split",
        "model",
        "alpha",
        "start_month",
        "end_month",
        "sample_count",
        "series_count",
        "mae",
        "rmse",
        "r2",
        "total_rows",
        "excluded_no_model",
        "excluded_insufficient_history",
        "excluded_stale_training",
        "excluded_no_training_series",
        "excluded_nonconsecutive",
        "selected_by_validation",
    ]
    for row in validation_rows:
        row["total_rows"] = ""
        row["excluded_no_model"] = ""
        row["excluded_nonconsecutive"] = ""
    test_row["total_rows"] = test_total_rows
    test_row["excluded_no_model"] = test_rows_without_model
    test_row["excluded_insufficient_history"] = test_excluded_by_reason[
        "insufficient_contiguous_training"
    ]
    test_row["excluded_stale_training"] = test_excluded_by_reason[
        "training_data_not_current"
    ]
    test_row["excluded_no_training_series"] = test_excluded_by_reason[
        "no_training_series"
    ]
    test_row["excluded_nonconsecutive"] = test_rows_nonconsecutive
    with metrics_path.open("w", encoding="utf-8-sig", newline="") as output_file:
        writer = csv.DictWriter(
            output_file,
            fieldnames=metrics_columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(result_rows)

    print("\n===== 최종 테스트 (선택 모델만) =====")
    print(
        f"평가 조합: {test_metrics['series_count']:,}개, "
        f"연속 월 표본: {test_metrics['sample_count']:,}행"
    )
    print(
        f"MAE={test_metrics['mae']:.3f}, "
        f"RMSE={test_metrics['rmse']:.3f}, "
        f"R²={test_metrics['r2']:.5f}"
    )
    print(
        f"테스트 전체 {test_total_rows:,}행 = "
        f"평가 {test_rows_evaluated:,}행 + "
        f"연속 학습표본 부족 {test_excluded_by_reason['insufficient_contiguous_training']:,}행 + "
        f"최종 학습월 미달 {test_excluded_by_reason['training_data_not_current']:,}행 + "
        f"학습 조합 없음 {test_excluded_by_reason['no_training_series']:,}행 + "
        f"비연속 입력 {test_rows_nonconsecutive:,}행"
    )
    print(
        f"조합별 모델 저장: {len(series_models):,}개 "
        f"({model_path})"
    )
    print(f"검증·테스트 결과 저장: {metrics_path}")
    print(
        "혼잡 경계: 전체 학습 CSV의 조합별 33·67 백분위 "
        "(공식 기준 아님)"
    )
    print(f"전체 실행 시간: {time.perf_counter() - start:.1f}초")


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="조합별 지하철 승차인원 Ridge 모델을 학습하고 평가합니다."
    )
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()

    train_and_evaluate(
        args.train,
        args.test,
        args.model_dir,
    )


if __name__ == "__main__":
    main()
