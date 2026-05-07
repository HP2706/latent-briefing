from experiments.latent_briefing.longbench_runner import select_ramp_length_conditions


def test_select_ramp_length_conditions() -> None:
    rows = [
        {"_id": "es1", "difficulty": "easy", "length": "short"},
        {"_id": "es2", "difficulty": "easy", "length": "short"},
        {"_id": "em1", "difficulty": "easy", "length": "medium"},
        {"_id": "em2", "difficulty": "easy", "length": "medium"},
        {"_id": "hs1", "difficulty": "hard", "length": "short"},
        {"_id": "hs2", "difficulty": "hard", "length": "short"},
        {"_id": "hl1", "difficulty": "hard", "length": "long"},
    ]

    selected = select_ramp_length_conditions(rows, n_per_condition=2)

    assert [row["_id"] for row in selected] == ["es1", "es2", "em1", "em2", "hs1", "hs2"]
    assert [row["condition"] for row in selected] == [
        "easy_lt32k",
        "easy_lt32k",
        "easy_32k_100k",
        "easy_32k_100k",
        "hard_lt32k",
        "hard_lt32k",
    ]
