"""Tests for backend/app/config/categories.yaml and loader."""

from backend.app.config.categories import get_category, load_categories


def test_all_six_categories_loaded() -> None:
    categories = load_categories()
    expected = {
        "cs_ai",
        "biomedical",
        "business_law",
        "humanities",
        "general_web",
        "local_only",
    }
    assert set(categories.keys()) == expected


def test_category_providers_and_thresholds_valid() -> None:
    categories = load_categories()
    for cid, cfg in categories.items():
        assert cfg.label.strip()
        assert "local_chroma" in cfg.providers, f"{cid} should include local_chroma"
        assert 0.0 <= cfg.thresholds.exact <= 1.0
        assert 0.0 <= cfg.thresholds.near_verbatim_cross <= 1.0
        assert 0.0 <= cfg.thresholds.semantic_bi <= 1.0


def test_cs_ai_and_local_only_routing() -> None:
    cs_ai = get_category("cs_ai")
    assert cs_ai.openalex_concept_id == "C41008148"
    assert "site:arxiv.org" in cs_ai.brave_site_filters

    local_only = get_category("local_only")
    assert local_only.providers == ["local_chroma"]
    assert local_only.brave_site_filters == []
