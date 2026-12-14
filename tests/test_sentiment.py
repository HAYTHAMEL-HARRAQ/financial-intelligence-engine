from finintel.sentiment import get_scorer, label_for
from finintel.sentiment.lexicon import LexiconScorer


def test_finance_terms_get_the_right_sign():
    s = LexiconScorer()
    pos, neg, neu = s.score([
        "Acme beats estimates and raises guidance",
        "Acme shares plunge after regulators open probe",
        "Acme to present at industry conference",
    ])
    assert pos.label == "positive" and pos.score > 0.3
    assert neg.label == "negative" and neg.score < -0.3
    assert neu.label == "neutral"


def test_plain_vader_words_neutralised():
    (r,) = LexiconScorer().score(["Acme share count unchanged"])
    assert r.label == "neutral"


def test_auto_falls_back_without_transformers(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("transformers"):
            raise ImportError("no transformers here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert get_scorer("auto").name == "vader-finance"


def test_label_thresholds():
    assert label_for(0.5) == "positive"
    assert label_for(-0.5) == "negative"
    assert label_for(0.05) == "neutral"
