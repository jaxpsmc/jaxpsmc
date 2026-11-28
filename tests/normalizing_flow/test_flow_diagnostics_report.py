"""Test the text report and the data plotted in the diagnostic PDF."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
from matplotlib.backends.backend_pdf import PdfPages

from jaxpsmc.normalizing_flow import diagnostics_report as report
from jaxpsmc.normalizing_flow.diagnostics import FIT_FIELDS, MUT_FIELDS


def _set_fields(row, fields, **values):
    for name, value in values.items():
        row[fields.index(name)] = value


@pytest.fixture
def sample():
    dim = 5
    offsets = np.arange(dim, dtype=np.float32) * 2

    def rows(*values):
        return jnp.asarray(np.array(values, dtype=np.float32)[:, None] + offsets)

    state = SimpleNamespace(x=rows(0, 1)[None, ...])
    posterior = SimpleNamespace(
        samples=rows(1, 5),
        weights=jnp.array([1, 3], dtype=jnp.float32),
        samples_resampled=rows(2, 4, 9),
        resample_status=jnp.int32(2),
    )
    # A nonfinite slot between active stages exposes incorrect filtering/indexing.
    beta = np.array([0.25, np.nan, 0.75, np.nan])
    population = np.broadcast_to(offsets, (4, 5, 4, dim)).copy()
    population[1] = 9999
    population[2, 4, 0, 3] = 19
    population[2, 4, 1:, 3] = [7, 11, 22]
    fit = np.full((4, len(FIT_FIELDS)), np.nan)
    _set_fields(
        fit[0], FIT_FIELDS, train_rows=12, previous_nll=2, fitted_nll=1, nonfinite=0
    )
    _set_fields(fit[1], FIT_FIELDS, train_rows=9999, previous_nll=0, fitted_nll=9999)
    _set_fields(
        fit[2],
        FIT_FIELDS,
        train_rows=14,
        valid_rows=15,
        previous_nll=3,
        fitted_nll=4,
        best_epoch=3,
        stop_epoch=6,
        nonfinite=1,
    )
    mutation = np.full((4, len(MUT_FIELDS)), 9999.0)
    for slot, values in (
        (
            0,
            dict(
                attempts=12,
                accepted=4,
                exact_rows=6,
                surrogate_rows=12,
                stage1_passes=6,
                jump_sq=9,
                audited=5,
                audit_nonfinite=0,
                nonfinite_map=0,
                ratio_max=0.1,
                da_ratio_max=0.8,
                inverse_roundtrip_max=0.001,
                inverse_logdet_max=0.03,
            ),
        ),
        (
            2,
            dict(
                attempts=20,
                accepted=7,
                exact_rows=10,
                surrogate_rows=20,
                stage1_passes=10,
                jump_sq=15,
                audited=7,
                audit_nonfinite=1,
                nonfinite_map=2,
                ratio_max=np.inf,
                da_ratio_max=0.2,
                inverse_roundtrip_max=0.004,
                inverse_logdet_max=0.01,
            ),
        ),
    ):
        _set_fields(mutation[slot], MUT_FIELDS, **values)
    region = np.zeros((4, 2, dim), dtype=np.int32)
    region[0, :, :2] = [[1, 0], [0, 1]]
    region[2, :, :2] = [[2, 1], [1, 2]]
    region[1] = 9999
    trace = dict(
        beta=beta,
        population=population,
        fit=fit,
        mutation=mutation,
        history_weight=np.array([0.125, 9999, 0.625, np.nan]),
        region_counts=region,
    )
    return SimpleNamespace(
        trace=trace,
        state=state,
        posterior=posterior,
        returned=rows(7, 9),
        names=tuple(f"obs_{i}" for i in range(dim)),
        offsets=offsets,
    )


@pytest.fixture
def history(monkeypatch, sample):
    def fake(observe, state, beta):
        assert state is sample.state
        assert beta == 1.0
        return jnp.broadcast_to(jnp.asarray(sample.offsets - 2), (4, 5))

    monkeypatch.setattr(report, "history_summary", fake)


def _write(directory, sample, *, names=None, reference=None, delayed=True):
    report.write_flow_diagnostics(
        directory,
        sample.trace,
        sample.state,
        sample.posterior,
        sample.returned,
        lambda x: x,
        sample.names if names is None else names,
        flow="nfm",
        kernel="rw",
        seed=41,
        mode="test",
        delayed_acceptance=delayed,
        reference=reference,
    )


@pytest.fixture
def pages(monkeypatch):
    saved = []
    original = PdfPages.savefig

    def capture(pdf, figure, **kwargs):
        saved.append(figure)
        return original(pdf, figure, **kwargs)

    monkeypatch.setattr(PdfPages, "savefig", capture)
    return saved


def _line(axis, label):
    return next(line for line in axis.lines if line.get_label() == label)


def test_completed_report_filters_padding_and_writes_paginated_pdf(
    tmp_path, sample, history, pages
):
    directory = tmp_path / "nested" / "report"
    _write(directory, sample, reference=sample.offsets + 10)

    path = directory / "flow_diagnostics.txt"
    text = path.read_text(encoding="utf-8")
    assert text.endswith("\n")
    assert "9999" not in text
    for expected in (
        "flow=nfm  kernel=rw  mode=test  seed=41  dtype=float32",
        "completed mutation stages=2  DA=True  posterior resample status=2",
        "last mutation beta=0.75  final importance target beta=1",
        "retained weight ESS=1.6  maximum retained weight=3  returned rows=2",
        "accepted/attempted=11/32  full likelihood rows=16  surrogate rows=32",
        "accepted squared jump in scaled u per full likelihood row=1.5",
        "stage-one passes=16  final accepts=11",
        "supported proposals audited=12  nonfinite residuals=1  nonfinite proposal coordinates=2",
        "ratio_max=inf  stage=2  beta=0.75",
        "da_ratio_max=0.8  stage=1  beta=0.25",
        "inverse_roundtrip_max=0.004  stage=2  beta=0.75",
        "inverse_logdet_max=0.03  stage=1  beta=0.25",
        "largest holdout NLL change  stage=2  beta=0.75  historical fitting weight=0.625",
        "train_rows=14",
        "valid_rows=15",
        "previous_nll=3",
        "fitted_nll=4",
        "best_epoch=3",
        "stop_epoch=6",
        "First observed nonfinite diagnostic: stage=2  beta=0.75",
        "entries=[3, 1, 0, 0, 0]  exits=[1, 3, 0, 0, 0]",
        "largest observed component-mass change  stage=2  beta=0.75  mutate  obs_3=6 -> 19",
        "obs_0  [-2.,  4.,  5.,  8.]  reference mean=10",
        "obs_4  [ 6., 12., 13., 16.]  reference mean=18",
    ):
        assert expected in text, expected
    assert "coverage unverified" not in text

    data = (directory / "flow_diagnostics.pdf").read_bytes()
    assert data.startswith(b"%PDF-")
    assert data.rstrip().endswith(b"%%EOF")
    assert [len(figure.axes) for figure in pages] == [4, 1, 4]
    assert [ax.get_ylabel() for page in pages[:2] for ax in page.axes] == list(
        sample.names
    )
    observable = pages[0].axes[3]
    np.testing.assert_array_equal(_line(observable, "mutated").get_xdata(), [1, 2])
    np.testing.assert_array_equal(_line(observable, "mutated").get_ydata(), [6, 19])
    markers = {
        collection.get_label(): collection.get_offsets()
        for collection in observable.collections
    }
    np.testing.assert_array_equal(markers["final reference"], [[3, 16]])
    np.testing.assert_array_equal(markers["returned"], [[3, 14]])
    beta_axis, gain_axis, audit_axis, jump_axis = pages[2].axes
    np.testing.assert_array_equal(_line(beta_axis, "beta").get_ydata(), [0.25, 0.75])
    np.testing.assert_array_equal(
        _line(beta_axis, "historical fitting weight").get_ydata(), [0.125, 0.625]
    )
    np.testing.assert_array_equal(
        _line(gain_axis, "holdout gain (nats/dim)").get_ydata(), [1, -1]
    )
    assert audit_axis.get_yscale() == "symlog"
    np.testing.assert_array_equal(
        _line(jump_axis, "squared jump / full likelihood row").get_ydata(), [1.5, 1.5]
    )


def test_without_reference_or_da_uses_quantiles_and_handles_zero_exact_rows(
    tmp_path,
    sample,
    history,
    pages,
):
    sample.trace["mutation"][[0, 2], MUT_FIELDS.index("exact_rows")] = 0
    sample.trace["region_counts"] = np.empty((4, 2, 0), dtype=np.int32)
    _write(tmp_path, sample, delayed=False)
    text = (tmp_path / "flow_diagnostics.txt").read_text(encoding="utf-8")
    assert "Independent posterior reference unavailable; coverage unverified." in text
    assert "full likelihood rows=0" in text
    assert "accepted squared jump in scaled u per full likelihood row=nan" in text
    for absent in (
        "stage-one passes=",
        "da_ratio_max=",
        "Dominant-component changes",
        "largest observed component-mass change",
        "reference mean=",
    ):
        assert absent not in text
    axis = pages[0].axes[3]
    np.testing.assert_array_equal(_line(axis, "mutated median").get_ydata(), [6, 11])
    assert {collection.get_label() for collection in axis.collections} == {
        "mutated 5-95%",
        "returned",
    }
    jump = _line(pages[-1].axes[-1], "squared jump / full likelihood row")
    assert np.isnan(jump.get_ydata()).all()


def test_zero_completed_stages_still_writes_final_summary_and_pdf(
    tmp_path, sample, history, pages
):
    sample.trace["beta"][:] = np.nan
    _write(tmp_path, sample, delayed=False)
    text = (tmp_path / "flow_diagnostics.txt").read_text(encoding="utf-8")
    assert "completed mutation stages=0" in text
    assert "Final observable means in order" in text
    assert "last mutation beta=" not in text
    assert "accepted/attempted=" not in text
    assert "largest holdout NLL change" not in text
    assert (tmp_path / "flow_diagnostics.pdf").stat().st_size > 0
    assert _line(pages[0].axes[0], "mutated").get_xdata().size == 0


@pytest.mark.parametrize(
    ("names", "reference", "message"),
    [
        (("one",), None, "one name per observable"),
        (None, np.ones((5, 1)), "one reference mean per observable"),
    ],
)
def test_invalid_observable_metadata_writes_no_files(
    tmp_path,
    sample,
    history,
    names,
    reference,
    message,
):
    with pytest.raises(ValueError, match=message):
        _write(tmp_path, sample, names=names, reference=reference)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("completed", [0, 2])
def test_failed_fit_uses_failed_slot_and_writes_text_only(tmp_path, completed):
    size = 4
    mutation = np.full((size, len(MUT_FIELDS)), np.nan)
    mutation[:completed, MUT_FIELDS.index("attempts")] = 0
    beta = np.array([0.125, 0.25, 0.5, np.nan])
    fit = np.full((size, len(FIT_FIELDS)), 9999.0)
    metrics = np.arange(len(FIT_FIELDS), dtype=float) + 0.25
    metrics[-1] = np.nan
    fit[completed] = metrics
    directory = tmp_path / "failed"
    report.write_failed_fit(
        directory, dict(beta=beta, mutation=mutation, fit=fit), "cdf", 19
    )
    assert {path.name for path in directory.iterdir()} == {"flow_diagnostics.txt"}
    lines = (
        (directory / "flow_diagnostics.txt").read_text(encoding="utf-8").splitlines()
    )
    assert lines[:3] == [
        "flow=cdf  seed=19",
        f"Fit failed before mutation: stage={completed + 1}  beta={beta[completed]:.9g}",
        "NaN fields are unavailable or nonfinite.",
    ]
    assert lines[3:] == [
        f"{name}={value:.6g}" for name, value in zip(FIT_FIELDS, metrics, strict=True)
    ]
