from segmentlens.api import AuditRequest, PredictionPayload, create_app


def test_health_and_json_audit(tmp_path) -> None:
    app = create_app(tmp_path / "api.sqlite")
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    assert routes["/health"]() == {"status": "ok"}
    response = routes["/audits"](AuditRequest(predictions=[
        PredictionPayload(id="1", y_true="yes", baseline_prediction="yes", candidate_prediction="yes"),
        PredictionPayload(id="2", y_true="no", baseline_prediction="no", candidate_prediction="no"),
    ], policy={"min_support": 1, "bootstrap_samples": 100}))
    assert response["result"]["verdict"] in {"PASS", "NEEDS_EVIDENCE"}


def test_api_rejects_invalid_confidence(tmp_path) -> None:
    try:
        PredictionPayload(id="1", y_true="yes", baseline_prediction="yes", candidate_prediction="yes",
                          candidate_confidence=3)
    except ValueError:
        return
    raise AssertionError("Pydantic must reject an invalid confidence")


def test_api_accepts_standalone_payload(tmp_path) -> None:
    app = create_app(tmp_path / "api.sqlite")
    routes = {route.path: route.endpoint for route in app.routes if hasattr(route, "endpoint")}
    response = routes["/audits"](AuditRequest(predictions=[
        PredictionPayload(id="1", y_true="yes", candidate_prediction="yes"),
        PredictionPayload(id="2", y_true="no", candidate_prediction="no"),
    ], policy={"min_support": 1, "bootstrap_samples": 100}))
    assert response["result"]["mode"] == "standalone"
