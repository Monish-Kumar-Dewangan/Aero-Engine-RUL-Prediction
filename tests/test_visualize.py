from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src import config, error_analysis, evaluate, selection, train, visualize

CAP = 30
PNG = b"\x89PNG\r\n\x1a\n"


@pytest.fixture()
def cfg(small_cfg, raw_files):
    return small_cfg


@pytest.fixture()
def results(cfg):
    for name in ("ridge", "xgboost", "dummy_mean"):
        train.train_model("FD001", name, cfg)
    for name in ("ridge", "xgboost", "dummy_mean"):
        evaluate.evaluate_model("FD001", name, cfg)
    evaluate.build_comparison_table("FD001", cfg)
    return cfg


@pytest.fixture()
def captured(monkeypatch):
    figs = {}

    def fake_save(fig, name):
        figs[name] = fig
        return config.FIG_DIR / name

    monkeypatch.setattr(visualize, "_save", fake_save)
    yield figs
    plt.close("all")


def test_headless_backend():
    assert matplotlib.get_backend().lower() == "agg"


def test_make_all_figures_writes_every_png(results):
    paths = visualize.make_all_figures("FD001", results)
    names = sorted(p.name for p in paths)
    expected = ["engine_lengths_FD001.png", "rul_cap_example_FD001.png", "sensor_rul_correlation_FD001.png",
                "sensor_trends_FD001.png", "model_comparison_FD001.png"]
    for model in ("ridge", "xgboost", "dummy_mean"):
        expected += [f"{k}_FD001_{model}.png" for k in ("pred_vs_true", "residuals", "error_by_rul_bin", "trajectories")]
    assert names == sorted(expected)
    for p in paths:
        assert p.parent == config.FIG_DIR
        data = p.read_bytes()
        assert data[:8] == PNG and len(data) > 3000


def test_works_without_raw_test_files(results):
    for f in config.RAW_DIR.glob("test_*"):
        f.unlink()
    for f in config.RAW_DIR.glob("RUL_*"):
        f.unlink()
    assert len(visualize.make_all_figures("FD001", results)) == 17


def test_only_training_data_gives_only_eda(cfg, caplog):
    with caplog.at_level(logging.WARNING):
        paths = visualize.make_all_figures("FD001", cfg)
    assert sorted(p.name for p in paths) == ["engine_lengths_FD001.png", "rul_cap_example_FD001.png",
                                             "sensor_rul_correlation_FD001.png", "sensor_trends_FD001.png"]
    assert "Skipped plot_model_comparison" in caplog.text
    assert "Skipped plot_pred_vs_true" in caplog.text


def test_nothing_at_all(small_cfg, caplog):
    with caplog.at_level(logging.WARNING):
        assert visualize.make_all_figures("FD001", small_cfg) == []
    assert "Training data not found" in caplog.text


def test_main_exits_when_nothing(small_cfg, monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: small_cfg)
    with pytest.raises(SystemExit) as e:
        visualize.main()
    assert "No figures" in str(e.value)


def test_main_writes(results, monkeypatch):
    monkeypatch.setattr(config, "load_config", lambda *a, **k: results)
    visualize.main()
    assert (config.FIG_DIR / "model_comparison_FD001.png").exists()


def test_missing_test_file_drops_only_its_panel(results, captured):
    (config.METRICS_DIR / "test_predictions_FD001_ridge.csv").unlink()
    visualize.plot_pred_vs_true("FD001", "ridge", results)
    fig = captured["pred_vs_true_FD001_ridge.png"]
    assert len(fig.axes) == 1
    oof = error_analysis.load_predictions("FD001", "ridge", "cv_oof_cut")
    offs = fig.axes[0].collections[0].get_offsets()
    np.testing.assert_allclose(offs[:, 0], oof["y_true"])
    np.testing.assert_allclose(offs[:, 1], oof["y_pred"])


def test_no_prediction_files_raises(results):
    for f in config.METRICS_DIR.glob("*_FD001_ridge.csv"):
        f.unlink()
    for fn in (visualize.plot_pred_vs_true, visualize.plot_residuals, visualize.plot_error_by_rul_bin, visualize.plot_trajectories):
        with pytest.raises(FileNotFoundError):
            fn("FD001", "ridge", results)


def test_pred_vs_true_two_panels_data(results, captured):
    visualize.plot_pred_vs_true("FD001", "xgboost", results)
    fig = captured["pred_vs_true_FD001_xgboost.png"]
    assert len(fig.axes) == 2
    test = error_analysis.load_predictions("FD001", "xgboost", "test")
    offs = fig.axes[1].collections[0].get_offsets()
    np.testing.assert_allclose(offs[:, 0], test["y_true"])
    np.testing.assert_allclose(offs[:, 1], test["y_pred"])
    assert fig.axes[1].get_xlim() == (-3, CAP + 3)
    diag = fig.axes[1].lines[0]
    assert list(diag.get_xdata()) == [0, CAP] and list(diag.get_ydata()) == [0, CAP]
    assert "Protocol A" in fig.axes[1].get_title()
    assert "out-of-fold" in fig.axes[0].get_title().lower()


def test_residual_hist_shares_sum_to_one_and_mean_label(results, captured):
    visualize.plot_residuals("FD001", "ridge", results)
    fig = captured["residuals_FD001_ridge.png"]
    for ax, source in zip(fig.axes, ("cv_oof_cut", "test")):
        total = sum(p.get_height() for p in ax.patches)
        assert total == pytest.approx(1.0)
        frame = error_analysis.load_predictions("FD001", "ridge", source)
        mean = (frame["y_pred"] - frame["y_true"]).mean()
        assert f"mean error {mean:+.1f}" in ax.get_title()
        # zero line
        assert any(line.get_xdata()[0] == 0 for line in ax.lines)
    assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()


def test_residual_bins_cover_all_errors(results, captured):
    visualize.plot_residuals("FD001", "ridge", results)
    ax = captured["residuals_FD001_ridge.png"].axes[0]
    edges = sorted({p.get_x() for p in ax.patches} | {p.get_x() + p.get_width() for p in ax.patches})
    frame = error_analysis.load_predictions("FD001", "ridge", "cv_oof_cut")
    err = frame["y_pred"] - frame["y_true"]
    assert edges[0] <= err.min() and edges[-1] >= err.max()
    assert edges[0] == -edges[-1]
    assert np.allclose(np.diff(edges), 5.0)


def test_error_by_bin_heights_match_error_analysis(results, captured):
    visualize.plot_error_by_rul_bin("FD001", "ridge", results)
    fig = captured["error_by_rul_bin_FD001_ridge.png"]
    for ax, source in zip(fig.axes, ("cv_oof_cut", "test")):
        frame = error_analysis.load_predictions("FD001", "ridge", source)
        table = error_analysis.bin_errors(frame, error_analysis.default_bins(CAP))
        heights = [p.get_height() for p in ax.patches]
        np.testing.assert_allclose(heights, table["mae"].fillna(0.0))
        assert [t.get_text() for t in ax.get_xticklabels()] == list(table["bin"])
        texts = [t.get_text() for t in ax.texts]
        for n, text in zip(table["n_samples"], texts):
            assert f"n={n}" in text
    assert fig.axes[0].get_ylim() == fig.axes[1].get_ylim()


def test_trajectories_picks_best_typical_worst(results, captured):
    visualize.plot_trajectories("FD001", "ridge", results)
    fig = captured["trajectories_FD001_ridge.png"]
    frame = error_analysis.load_predictions("FD001", "ridge", "cv_oof_window")
    ranked = error_analysis.worst_engines(frame, 100)
    assert len(fig.axes) == 3
    titles = [ax.get_title() for ax in fig.axes]
    assert f"engine {int(ranked.loc[len(ranked)-1, 'unit_id'])}: best" in titles[0]
    assert f"engine {int(ranked.loc[len(ranked)//2, 'unit_id'])}: typical" in titles[1]
    assert f"engine {int(ranked.loc[0, 'unit_id'])}: worst" in titles[2]
    ax = fig.axes[2]
    unit = int(ranked.loc[0, "unit_id"])
    eng = frame[frame.unit_id == unit].sort_values("cycle")
    np.testing.assert_allclose(ax.lines[0].get_ydata(), eng["y_true"])
    np.testing.assert_allclose(ax.lines[1].get_ydata(), eng["y_pred"])
    assert f"MAE {ranked.loc[0, 'mae']:.1f}" in titles[2]


def test_trajectories_single_engine(results, captured):
    path = config.METRICS_DIR / "oof_window_FD001_ridge.csv"
    frame = pd.read_csv(path)
    frame[frame.unit_id == frame.unit_id.iloc[0]].to_csv(path, index=False)
    visualize.plot_trajectories("FD001", "ridge", results)
    assert len(captured["trajectories_FD001_ridge.png"].axes) == 1


def test_trajectories_fall_back_to_val_window(results, captured):
    (config.METRICS_DIR / "oof_window_FD001_ridge.csv").unlink()
    visualize.plot_trajectories("FD001", "ridge", results)
    fig = captured["trajectories_FD001_ridge.png"]
    assert "validation" in fig._suptitle.get_text().lower()


def test_comparison_bars_match_table_and_mark_default(results, captured):
    visualize.plot_model_comparison("FD001", results)
    fig = captured["model_comparison_FD001.png"]
    table = evaluate.read_comparison_table("FD001")
    default = selection.default_model_name("FD001", results)
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    models = list(dict.fromkeys(table.model))
    assert labels == [("*" if m == default else "") + m + ("\n(reference)" if m == "dummy_mean" else "") for m in models]
    assert sum(l.startswith("*") for l in labels) == 1
    for ax, col in zip(fig.axes[:2], ("rmse", "nasa_score_mean")):
        heights = [p.get_height() for p in ax.patches]
        expected = []
        for unit, proto in (("val_cut", None), ("cv_oof_cut", None), ("test_last_window", "A")):
            for m in models:
                rows = table[(table.model == m) & (table.eval_unit == unit)]
                if proto:
                    rows = rows[rows.protocol == proto]
                expected.append(float(rows[col].iloc[0]))
        np.testing.assert_allclose(heights, expected)
    assert "Protocol A" in fig.legends[0].get_texts()[2].get_text()


def test_comparison_without_table(cfg):
    with pytest.raises(FileNotFoundError):
        visualize.plot_model_comparison("FD001", cfg)


def test_comparison_missing_unit_has_no_bar_label(results, captured):
    path = config.METRICS_DIR / "model_comparison_FD001.csv"
    table = evaluate.read_comparison_table("FD001")
    table = table[~((table.model == "ridge") & (table.eval_unit == "test_last_window"))]
    table.to_csv(path, index=False)
    visualize.plot_model_comparison("FD001", results)
    ax = captured["model_comparison_FD001.png"].axes[0]
    assert ax.patches[2 * 3 + 0].get_height() == 0.0  # ridge test bar missing
    assert len([t for t in ax.texts]) == 3 * 3 - 1


def test_eda_frame_and_figures(cfg, captured, train_df):
    frame = visualize.eda_frame(train_df, cfg, "FD001")
    assert len(frame) == len(train_df)
    assert {"unit_id", "cycle", "rul", "rul_uncapped"} <= set(frame.columns)
    assert frame["rul"].max() == CAP and frame["rul_uncapped"].max() > CAP
    np.testing.assert_allclose(frame["rul"], np.minimum(frame["rul_uncapped"], CAP))
    assert not any(c in frame.columns for c in ("setting_1",))
    corr = visualize._correlations(frame)
    assert list(corr.values) == sorted(corr.values, reverse=True)
    top = corr.index[0]
    assert corr.iloc[0] == pytest.approx(abs(np.corrcoef(frame[top], frame["rul"])[0, 1]))
    assert (corr >= 0).all()
    flipped = frame.assign(**{top: -frame[top]})  # a negative correlation must still rank by size
    assert visualize._correlations(flipped).iloc[0] == pytest.approx(corr.iloc[0])
    visualize.plot_engine_lengths(frame, "FD001")
    visualize.plot_rul_cap_example(frame, CAP, "FD001")
    visualize.plot_sensor_rul_correlation(frame, "FD001")
    visualize.plot_sensor_trends(frame, "FD001")
    trends = captured["sensor_trends_FD001.png"]
    shown = [ax.get_title() for ax in trends.axes if ax.get_visible()]
    assert shown == list(corr.index[:4])
    assert len(trends.axes[0].lines) == 6
    for ax in trends.axes:
        assert ax.xaxis_inverted()
    cap_ax = captured["rul_cap_example_FD001.png"].axes[0]
    assert max(cap_ax.lines[1].get_ydata()) == CAP and max(cap_ax.lines[0].get_ydata()) > CAP
    bars = captured["sensor_rul_correlation_FD001.png"].axes[0]
    h = [p.get_width() for p in bars.patches]
    np.testing.assert_allclose(sorted(h, reverse=True), corr.values)
    lengths = captured["engine_lengths_FD001.png"].axes[0]
    assert sum(p.get_height() for p in lengths.patches) == train_df.unit_id.nunique()


def test_bad_file_raises_value_error(results):
    p = config.METRICS_DIR / "test_predictions_FD001_ridge.csv"
    pd.read_csv(p).drop(columns=["rul_pred"]).to_csv(p, index=False)
    with pytest.raises(ValueError):
        visualize.plot_pred_vs_true("FD001", "ridge", results)


def test_source_has_no_load_test():
    text = Path(visualize.__file__).read_text(encoding="utf-8")
    assert "load_test" not in text


def test_error_by_bin_empty_bins_have_no_bar_and_say_n0(results, captured):
    cfg = dict(results, rul_cap=125)  # bins 0-25 ... 100-125, but the synthetic truths stay below 70
    visualize.plot_error_by_rul_bin("FD001", "ridge", cfg)
    for ax in captured["error_by_rul_bin_FD001_ridge.png"].axes:
        heights = [p.get_height() for p in ax.patches]
        assert len(heights) == 5 and heights[3] == 0.0 and heights[4] == 0.0 and heights[0] > 0
        assert [t.get_text() for t in ax.texts][3:] == ["n=0", "n=0"]


def test_comparison_uses_protocol_a_even_when_b_row_comes_first(results, captured):
    table = evaluate.read_comparison_table("FD001")
    first_b = table[(table.eval_unit == "test_last_window") & (table.protocol == "B")]
    rest = table.drop(first_b.index)
    reordered = pd.concat([first_b, rest])
    reordered.to_csv(config.METRICS_DIR / "model_comparison_FD001.csv", index=False)
    models = list(dict.fromkeys(reordered.model))
    visualize.plot_model_comparison("FD001", results)
    ax = captured["model_comparison_FD001.png"].axes[0]
    a = table[(table.eval_unit == "test_last_window") & (table.protocol == "A")].set_index("model")["rmse"]
    heights = [p.get_height() for p in ax.patches][2 * len(models):]  # third series: test, Protocol A
    np.testing.assert_allclose(heights, [a[m] for m in models])
