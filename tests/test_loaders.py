from bureaucracy_rag.loaders import clean_text, html_to_text, load_directory


def test_html_to_text_drops_scripts_and_nav():
    text = html_to_text("<script>bad()</script><nav>Menu</nav><p>Hello</p><p>World</p>")
    assert "bad" not in text and "Menu" not in text
    assert "Hello" in text and "World" in text


def test_clean_text_joins_hyphenated_german_words():
    assert clean_text("Aufenthalts-\nerlaubnis") == "Aufenthaltserlaubnis"
    assert clean_text("Wohnungs\u00adgeber") == "Wohnungsgeber"


def test_load_directory_applies_manifest(corpus):
    raw, manifest = corpus
    docs = {d.source: d for d in load_directory(raw, manifest)}
    assert docs["anmeldung.html"].title == "Service Berlin Anmeldung"
    assert docs["anmeldung.html"].url.startswith("https://service.berlin.de")
    assert docs["blue-card.txt"].title == "Blue Card"  # falls back to the file name


def test_bot_protection_pages_are_detected_and_skipped(tmp_path):
    from bureaucracy_rag.loaders import is_blocked_page, load_file

    captcha = (
        "<html><head><title>Radware Bot Manager Captcha</title></head>"
        "<body>Please solve this CAPTCHA</body></html>"
    )
    assert is_blocked_page(captcha)
    assert is_blocked_page(captcha.encode())
    assert not is_blocked_page(b"%PDF-1.7 captcha")
    assert not is_blocked_page("<title>EU Blue Card</title><p>" + "Real content. " * 300)

    (tmp_path / "x.html").write_text(captcha)
    import pytest

    with pytest.warns(UserWarning, match="bot-protection"):
        assert load_file(tmp_path / "x.html") == []
