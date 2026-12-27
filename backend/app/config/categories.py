"""Category routing configuration loader (Cookbook §1.3)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, Field

CategoryId = Literal[
    "cs_ai",
    "biomedical",
    "business_law",
    "humanities",
    "general_web",
    "local_only",
]
ProviderId = Literal["openalex", "crossref", "brave", "local_chroma"]

DEFAULT_CATEGORIES_PATH = Path(__file__).with_name("categories.yaml")


class CategoryThresholds(BaseModel):
    exact: float = Field(..., ge=0.0, le=1.0)
    near_verbatim_cross: float = Field(..., ge=0.0, le=1.0)
    semantic_bi: float = Field(..., ge=0.0, le=1.0)


class CategoryConfig(BaseModel):
    label: str
    providers: list[ProviderId] = Field(..., min_length=1)
    openalex_concept_id: Optional[str] = None
    brave_site_filters: list[str] = Field(default_factory=list)
    thresholds: CategoryThresholds


class CategoriesFile(BaseModel):
    categories: dict[CategoryId, CategoryConfig]


@lru_cache(maxsize=4)
def load_categories(path: Path | str = DEFAULT_CATEGORIES_PATH) -> dict[CategoryId, CategoryConfig]:
    """Load and validate categories.yaml."""
    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    parsed = CategoriesFile.model_validate(raw)
    return parsed.categories


def get_category(category_id: CategoryId, path: Path | str = DEFAULT_CATEGORIES_PATH) -> CategoryConfig:
    """Return the validated CategoryConfig for the given category ID."""
    categories = load_categories(path)
    if category_id not in categories:
        raise ValueError(f"Unknown category: {category_id}")
    return categories[category_id]
