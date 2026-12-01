from scripts_v3.freeze import main_score


def reports(head, hash_):
    return [{"head_selection": a, "hash_selection": b} for a, b in zip(head, hash_)]


def test_the_main_score_has_the_higher_mean_over_the_seeds():
    assert main_score(reports([0.8, 0.8, 0.8], [0.9, 0.9, 0.5])) == "head"
    assert main_score(reports([0.7, 0.7, 0.7], [0.9, 0.9, 0.5])) == "hash"


def test_a_tie_goes_to_the_head():
    assert main_score(reports([0.5], [0.5])) == "head"
