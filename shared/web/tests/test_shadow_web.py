from app import app
from shared.web import shadow


def test_routes_serve_shadow_metrics_without_training_imports(monkeypatch):
    monkeypatch.setitem(app.config, "DATABASE_URL", "postgresql://offline")
    monkeypatch.setitem(app.config, "SHADOW_MODE", "demo")
    monkeypatch.setattr(shadow, "get_pg", lambda: object())
    monkeypatch.setattr(shadow.ShadowReader, "healthy", lambda _: True)
    monkeypatch.setattr(shadow.ShadowReader, "opportunities", lambda _: [])
    monkeypatch.setattr(shadow.ShadowReader, "audit", lambda _: {
        "metrics": {"picks": 1, "settled": 1, "with_closing_line": 1,
                    "cumulative_clv": .1, "average_clv": .1, "hit_rate": 1., "pnl_units": .8},
        "picks": [],
    })
    client = app.test_client()
    for path in ("/api/health", "/api/opportunities", "/api/clv-audit"):
        response = client.get(path)
        assert response.status_code == 200 and response.is_json
    assert client.get("/api/clv-audit").json["metrics"]["average_clv"] == .1
    page = client.get("/")
    assert page.status_code == 200 and b"+EV opportunities" in page.data and b"Pick audit log" in page.data


def test_unconfigured_shadow_api_reports_unavailable(monkeypatch):
    monkeypatch.setitem(app.config, "DATABASE_URL", None)
    for path in ("/api/health", "/api/opportunities", "/api/clv-audit"):
        assert app.test_client().get(path).status_code == 503
