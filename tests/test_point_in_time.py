"""The non-negotiable correctness rule: a feature must never see a vintage published
after its issue time. This test deliberately plants a "leaked" future vintage with an
extreme, unmistakable value and asserts the point-in-time join never selects it."""

from datetime import UTC, datetime

import polars as pl

from efs.features.pit import latest_vintage_asof


def test_future_vintage_is_never_selected():
    issue_time = datetime(2026, 1, 1, 6, tzinfo=UTC)
    target_hour = datetime(2026, 1, 2, 12, tzinfo=UTC)

    issue_frame = pl.DataFrame({"issue_time": [issue_time], "target_hour": [target_hour]})

    vintage_df = pl.DataFrame(
        {
            "Interval Start": [target_hour, target_hour],
            "Publish Time": [
                datetime(2026, 1, 1, 3, tzinfo=UTC),  # before issue_time: legitimate
                datetime(2026, 1, 1, 9, tzinfo=UTC),  # after issue_time: a leak if selected
            ],
            "val": [100.0, -999999.0],
        }
    )

    result = latest_vintage_asof(issue_frame, vintage_df, value_cols=["val"])

    assert result["val"][0] == 100.0, (
        "Point-in-time join selected a vintage published after the issue time — "
        f"got {result['val'][0]}, expected the pre-issue-time value 100.0"
    )


def test_no_vintage_available_yet_returns_null_not_a_leak():
    issue_time = datetime(2026, 1, 1, 6, tzinfo=UTC)
    target_hour = datetime(2026, 1, 2, 12, tzinfo=UTC)

    issue_frame = pl.DataFrame({"issue_time": [issue_time], "target_hour": [target_hour]})

    vintage_df = pl.DataFrame(
        {
            "Interval Start": [target_hour],
            "Publish Time": [datetime(2026, 1, 1, 9, tzinfo=UTC)],  # only a future vintage exists
            "val": [42.0],
        }
    )

    result = latest_vintage_asof(issue_frame, vintage_df, value_cols=["val"])

    assert result["val"][0] is None, (
        "Expected null when nothing was published yet, not a fallback value"
    )


def test_matches_only_the_same_target_hour():
    issue_time = datetime(2026, 1, 1, 6, tzinfo=UTC)
    target_hour = datetime(2026, 1, 2, 12, tzinfo=UTC)
    other_hour = datetime(2026, 1, 2, 13, tzinfo=UTC)

    issue_frame = pl.DataFrame({"issue_time": [issue_time], "target_hour": [target_hour]})

    vintage_df = pl.DataFrame(
        {
            "Interval Start": [other_hour],  # published in time, but for a different hour
            "Publish Time": [datetime(2026, 1, 1, 3, tzinfo=UTC)],
            "val": [777.0],
        }
    )

    result = latest_vintage_asof(issue_frame, vintage_df, value_cols=["val"])

    assert result["val"][0] is None, "A vintage for a different target hour must not be borrowed"
