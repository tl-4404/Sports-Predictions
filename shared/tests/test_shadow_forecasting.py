from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json

import numpy as np
import pytest

from mlb.models.prediction.game_scores import simulate_matchup as simulate_mlb
from nba.models.simulation.possessions import GameState, simulate_matchup
from scheduler import DEFAULT_MODEL, make_engine
from shared.betting.devig import multiplicative_devig, power_devig, shin_devig
from shared.betting.scanner import price_opportunity
from shared.forecasting.judge import BoundedJudge, StubProvider, provider_from_env
from shared.forecasting.matchup import Matchup, QualitativeContext, TeamProfile
from shared.forecasting.neural import WinModel, model_features, train


NOW = datetime(2026, 4, 2, 12, tzinfo=timezone.utc)


def matchup(sport="NBA"):
    return Matchup(sport, "test-game", NOW + timedelta(hours=5), NOW, "Home", "Away",
                   TeamProfile(1.12, .96), TeamProfile(.94, 1.02))


def test_shin_exact_equation_and_lopsided_longshot():
    favorite, longshot = shin_devig([-450, 350])
    assert favorite == pytest.approx(.797979797979798)
    assert longshot == pytest.approx(.202020202020202)
    assert longshot < multiplicative_devig([-450, 350])[1]
    assert sum(power_devig([-450, 350])) == pytest.approx(1, abs=1e-14)
    prices = [.68, .28, .13]
    fair, z = shin_devig(prices, odds_format="probability", return_z=True)
    assert 0 < z < 1
    assert sum(fair) == pytest.approx(1, abs=1e-14)
    for raw, adjusted in zip(prices, fair, strict=True):
        assert (1 - z) * adjusted ** 2 + z * adjusted == pytest.approx(raw ** 2 / sum(prices))
    assert shin_devig([2, 2], return_z=True) == ((.5, .5), 0.)
    with pytest.raises(ValueError, match="overround"):
        shin_devig([110, 110])


def test_nba_transitions_overtime_and_joint_distribution():
    game = matchup()
    samples = simulate_matchup(game, seed=22)
    assert samples.home_score.shape == (10000,)
    pairs, counts = np.unique(np.stack((samples.home_score, samples.away_score), axis=1),
                              return_counts=True, axis=0)
    assert len(pairs) > 100 and sum(counts / 10000) == pytest.approx(1)
    assert np.all(pairs >= 0) and np.all(pairs[:, 0] != pairs[:, 1])
    assert samples.turnovers.sum() > 0 and samples.offensive_rebounds.sum() > 0
    assert .5 < samples.home_win_probability < 1
    overtime = simulate_matchup(game, n_sims=200, seed=2, state=GameState(0, 99, 99))
    assert np.all(overtime.overtimes >= 1)
    late = simulate_matchup(game, n_sims=200, seed=5, state=GameState(20, 105, 101, True))
    assert late.intentional_fouls.sum() > 0
    home, away = simulate_mlb(matchup("MLB"), seed=5)
    assert home.shape == away.shape == (10000,)
    assert not np.any(home == away)


def test_market_blind_judge_caps_and_vetoes(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert isinstance(provider_from_env(), StubProvider)

    game = matchup()
    context = QualitativeContext(injuries=("Starter out",))

    def overadjust(payload):
        inp = json.loads(payload)
        assert inp["matchup"] == json.loads(json.dumps(asdict(game), default=lambda v: v.isoformat()))
        assert inp["context"]["injuries"] == ["Starter out"]
        assert set(inp) == {"matchup", "context", "quantitative_home_probability"}
        return '{"decision":"ADJUST","adjustment":0.8,"reason":"Roster change"}'

    judge = BoundedJudge(overadjust)
    assert judge.audit(game, context, .5).adjustment == .04
    assert judge.audit(game, context, .98).adjustment == .02

    engine = make_engine(offline=True)
    forecast = engine.predict(game, context, n_sims=300)
    assert price_opportunity(forecast, home=True, market_ask=Decimal(".40")).is_positive_ev
    assert not price_opportunity(forecast, home=True, market_ask=Decimal(".99")).is_positive_ev
    engine.judge = BoundedJudge(lambda _payload: '{"decision":"PASS","adjustment":0,"reason":"Uncertain"}')
    veto = engine.predict(game, context, n_sims=300)
    assert veto.judge.decision == "PASS" and veto.judged_home == veto.quantitative_home
    price = price_opportunity(veto, home=True, market_ask=Decimal(".40"))
    assert price.edge > 0 and price.kelly_fraction == 0


@pytest.mark.parametrize("response", [
    '{"decision":"ADJUST","adjustment":true,"reason":"Risk"}',
    '{"decision":"KEEP","adjustment":NaN,"reason":"Risk"}',
    '{"decision":"KEEP","adjustment":0,"reason":"OK","market_ask":0.50}',
    '{"decision":"KEEP","decision":"ADJUST","adjustment":0,"reason":"Duplicate"}',
    '{"decision":"PASS","adjustment":0.1,"reason":"Risk"}',
    'Not JSON',
])
def test_malformed_judgment_fails_closed(response):
    result = BoundedJudge(lambda _: response).audit(matchup(), QualitativeContext(), .5)
    assert result.decision == "PASS" and result.adjustment == 0


def test_portable_fixture_has_deterministic_inference():
    default = WinModel()
    portable = WinModel(portable=DEFAULT_MODEL)
    assert default.predict(matchup()) == pytest.approx(portable.predict(matchup()), abs=1e-7)


def test_torch_fixture_and_trainable_roundtrip(tmp_path):
    pytest.importorskip("torch")
    game = matchup()
    assert WinModel(checkpoint=DEFAULT_MODEL.with_suffix(".pt")).predict(game) == pytest.approx(
        WinModel(portable=DEFAULT_MODEL).predict(game), abs=1e-7,
    )
    path = tmp_path / "tiny.pt"
    train([model_features(game), [-.25, 0, 0]], [1, 0], path, version="test", epochs=10)
    assert WinModel(checkpoint=path).predict(game) == pytest.approx(
        WinModel(portable=path.with_suffix(".json")).predict(game), abs=1e-7,
    )
