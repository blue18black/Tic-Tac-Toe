"""ブラウザ対戦画面のサーバーのテスト（学習済みモデルの代わりに一様な評価器を使う）。"""
import pytest

from tictactoe.az.network import UniformEvaluator
from tictactoe.web import LEVELS, Engine, create_app


@pytest.fixture(scope="module")
def client():
    app = create_app(Engine("", evaluator=UniformEvaluator()))
    return app.test_client()


def post(client, path, data):
    return client.post(path, json=data, headers={"Host": "127.0.0.1"})


def test_index_and_config(client):
    assert client.get("/", headers={"Host": "127.0.0.1"}).status_code == 200
    r = client.get("/api/config", headers={"Host": "localhost:5001"})
    assert [l["id"] for l in r.get_json()["levels"]] == list(LEVELS)


def test_rejects_other_hosts(client):
    assert client.get("/api/config", headers={"Host": "evil.example"}).status_code == 403


def test_state_and_win_line(client):
    r = post(client, "/api/state", {"moves": [0, 3, 1, 4, 2]}).get_json()
    assert r["over"] and r["winner"] == "cross" and r["line"] == [0, 1, 2]
    assert r["board"] == "XXXOO----" and r["legal"] == []
    r = post(client, "/api/state", {"moves": [4]}).get_json()
    assert r["turn"] == "nought" and 4 not in r["legal"] and not r["over"]


@pytest.mark.parametrize("bad", [[9], [0, 0], "x", [0.5], list(range(10))])
def test_bad_moves(client, bad):
    assert post(client, "/api/state", {"moves": bad}).status_code == 400


def test_ai_all_levels(client):
    for lv in LEVELS:
        r = post(client, "/api/ai", {"moves": [4], "level": lv}).get_json()
        assert r["move"] in range(9) and r["move"] != 4 and r["moves"] == [4, r["move"]]
    assert post(client, "/api/ai", {"moves": [], "level": "9"}).status_code == 400
    assert post(client, "/api/ai", {"moves": [0, 3, 1, 4, 2], "level": "1"}).status_code == 400


def test_eval_and_hint(client):
    r = post(client, "/api/eval", {"moves": [0, 1]}).get_json()
    assert r["exact"] == 1  # ○ が b1 に打つと × の勝ち
    hints = post(client, "/api/hint", {"moves": [0]}).get_json()["hints"]
    assert {h["move"] for h in hints} == set(range(1, 9))
    assert [h["move"] for h in hints if h["best"]] == [4]  # 角に打たれたら中央だけが引き分け
    assert all(h["result"] == -1 for h in hints if h["move"] != 4)
    assert post(client, "/api/hint", {"moves": [0, 3, 1, 4, 2]}).get_json()["hints"] == []
