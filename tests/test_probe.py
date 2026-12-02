"""The canary probe against a fake split endpoint that really runs both models."""

import json
import random
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from ckf_e2e import data, model, probe


@pytest.fixture(scope="module")
def versions():
    train, _ = data.split(data.load())
    X, y = data.xy(train)
    old = model.fit(X, y, model.Hyperparameters())
    new = model.fit(X, y, model.Hyperparameters(learning_rate=0.05, max_leaf_nodes=15))
    return old, new


@pytest.fixture
def split_server(versions):
    """Plays Knative: each request goes to the new model with probability 10%.

    Like sklearnserver with PREDICT_PROBA=true, it turns the instances into np.array and
    answers with predict_proba.
    """
    old, new = versions
    rng = random.Random(7)
    served = Counter()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/models/credit-default:predict"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            which = "new" if rng.random() < 0.10 else "old"
            served[which] += 1
            est = new if which == "new" else old
            out = {"predictions": est.predict_proba(np.array(body["instances"])).tolist()}
            raw = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}", served
    server.shutdown()


def test_probe_attributes_every_answer(versions, split_server):
    old, new = versions
    url, served = split_server
    X, _ = probe.held_out()
    row = probe.pick_row(old, new, X)
    assert abs(row.p_old - row.p_new) > 0.05  # an unmistakable row
    tally = probe.run(url, "credit-default", row, n=300)
    assert tally.counts["unknown"] == 0
    assert tally.counts["new"] == served["new"] and tally.counts["old"] == served["old"]
    lo, hi = tally.interval()
    assert lo <= 0.10 <= hi
    text = probe.report(tally, row, "1", "2")
    assert "share reaching version 2" in text


def test_payload_sends_whole_numbers_as_integers():
    row = probe.ProbeRow([20000.0, 2.0, -1.0], 0.1, 0.2)
    assert json.dumps(probe.payload(row)) == '{"instances": [[20000, 2, -1]]}'


def test_attribute_rejects_an_answer_from_neither_version():
    row = probe.ProbeRow([], 0.20, 0.30)
    assert probe.attribute(0.2000000001, row) == "old"
    assert probe.attribute(0.30, row) == "new"
    assert probe.attribute(0.25, row) == "unknown"


def test_wilson_interval():
    lo, hi = probe.wilson(20, 200)
    assert lo == pytest.approx(0.0659, abs=1e-3) and hi == pytest.approx(0.1495, abs=1e-3)
    assert probe.wilson(0, 0) == (0.0, 1.0)


def test_wilson_bounds_are_exact_at_the_ends():
    # Found by the rehearsal: after promotion, 100/100 answers from version 2 must be
    # consistent with an expected share of exactly 1.0.
    assert probe.wilson(100, 100)[1] == 1.0
    assert probe.wilson(0, 100)[0] == 0.0


def test_compare_counts_flipped_decisions(versions):
    old, new = versions
    X, y = probe.held_out()
    result = probe.compare(old, new, X, y, threshold=0.5)
    assert set(result) == {"old", "new", "decisions"}
    assert result["decisions"]["flips"] == (
        result["decisions"]["newly_flagged"] + result["decisions"]["no_longer_flagged"]
    )
