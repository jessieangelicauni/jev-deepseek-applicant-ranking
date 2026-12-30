import pytest

from models import JevAnswer, JobProfile
from ranking import compare_pair


# Acts like Jev: picks B, with confidence = margin (2p - 1), as in the real answers.
class FakeJev:
    def __init__(self, p_b):
        self.p_b = p_b

    def evaluate(self, state, questions, stage=None, salt=""):
        p_b = self.p_b
        winner = "B" if p_b >= 0.5 else "A"
        p_win = max(p_b, 1 - p_b)
        return [
            JevAnswer(
                key="stronger_fit",
                kind="choice",
                value=winner,
                confidence=2 * p_win - 1,
                probabilities={"A": 1 - p_b, "B": p_b},
            )
        ]


JOB = JobProfile(id="j", raw_text="job", evaluation_criteria=[])
TEXTS = {"x": "cv x", "y": "cv y"}


@pytest.mark.parametrize("p_b", [0.53, 0.62, 0.79, 0.95, 0.3])
def test_winner_confidence_is_label_probability_not_margin(p_b):
    winner, loser, conf = compare_pair(JOB, ["x", "y"], FakeJev(p_b), TEXTS)
    assert conf == pytest.approx(max(p_b, 1 - p_b))
    assert conf >= 0.5


def test_narrow_win_gives_winner_more_than_loser():
    _, _, conf = compare_pair(JOB, ["x", "y"], FakeJev(0.53), TEXTS)
    assert conf > 1 - conf
