import fnmatch
import json
import re
import struct
import tempfile
from pathlib import Path

import pytest
import yaml

from tests._repo_files import repo_file

# Repository-only: the sdist ships tests/ but not scripts/, examples/ or docs/,
# so a packager running its suite skips this module instead of failing collection.
repo_file("scripts", "docs", "build_docs.py")

import scripts.docs.build_docs as build_docs  # noqa: E402
from scripts.docs.build_api_reference import render as render_api_reference  # noqa: E402
from scripts.docs.build_docs import load_sections, render_mkdocs, render_site, render_wiki, validate_links  # noqa: E402

TAGLINE = "Lightweight PyTorch training, evaluation, and visualization for standard, graph, and transformer networks."
SUPPORT_LINE = "Transparent orchestration for durable experiments, with your models and step logic left in your hands."
STATUS_BADGES = ("CI", "Docs", "PyPI", "Python", "License")
CORE_STACK_BADGES = ("PyTorch", "PyTorch Geometric", "NumPy", "pandas", "scikit-learn", "Plotly")
OPTIONAL_STACK_BADGES = (
    "TensorBoard",
    "Weights & Biases",
    "ONNX",
    "torchao",
    "Hugging Face",
    "safetensors",
    "FAISS",
)


def _lead_summary(text: str) -> str:
    start = text.index("<!-- executive-summary:start -->") + len("<!-- executive-summary:start -->")
    end = text.index("<!-- executive-summary:end -->")
    return " ".join(text[start:end].split())


def test_manifest_sources_exist_and_numbered_labels_are_unique():
    pages = [page for _, group in load_sections() for page in group]
    assert pages
    assert all(page.source.is_file() for page in pages)
    assert len({page.number for page in pages}) == len(pages)
    assert len({page.slug for page in pages}) == len(pages)
    assert len({page.source.resolve() for page in pages}) == len(pages)


def test_manifest_numbers_are_baked_into_canonical_h1s():
    for page in (page for _, group in load_sections() for page in group):
        if page.source.name == "LICENSE" or not page.numbered_h1:
            continue
        first_line = page.source.read_text(encoding="utf-8").splitlines()[0]
        assert first_line.startswith(f"# {page.number}. "), f"{page.source} must begin with document {page.number}"


def test_manifest_allows_brand_pages_to_opt_out_of_numbered_h1(tmp_path: Path, monkeypatch):
    source = tmp_path / "home.md"
    source.write_text('<h1 align="center">NNx</h1>\n', encoding="utf-8")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "surfaces": ["repo", "site", "wiki"],
                "numbering": "navigation",
                "sections": [
                    {
                        "number": "1",
                        "title": "Home",
                        "source": source.name,
                        "slug": "Home",
                        "numbered_h1": False,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(build_docs, "ROOT", tmp_path)
    monkeypatch.setattr(build_docs, "MANIFEST", manifest)

    page = build_docs.load_sections()[0][1][0]

    assert page.numbered_h1 is False


def test_manifest_rejects_non_boolean_numbered_h1(tmp_path: Path, monkeypatch):
    manifest = yaml.safe_load(build_docs.MANIFEST.read_text(encoding="utf-8"))
    manifest["sections"][0]["numbered_h1"] = "false"
    invalid = tmp_path / "manifest.yaml"
    invalid.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    monkeypatch.setattr(build_docs, "MANIFEST", invalid)

    with pytest.raises(ValueError, match="numbered_h1 must be a boolean"):
        build_docs.load_sections()


def test_primary_openers_share_centered_brand_contract_and_executive_summary():
    readme = (build_docs.ROOT / "README.md").read_text(encoding="utf-8")
    home = (build_docs.ROOT / "docs" / "index.md").read_text(encoding="utf-8")

    for text in (readme, home):
        assert '<h1 align="center">NNx</h1>' in text
        assert "# 1. NNx" not in text[: text.index("\n## ")]
        assert "# 17. NNx" not in text[: text.index("\n## ")]
        assert f"<strong>{TAGLINE}</strong>" in text
        assert SUPPORT_LINE in text
        for badge in (*STATUS_BADGES, *CORE_STACK_BADGES, *OPTIONAL_STACK_BADGES):
            assert f'alt="{badge}"' in text
    assert _lead_summary(readme) == _lead_summary(home)  # one shared summary, no length quota


def _capability_bullets(text: str) -> list[str]:
    section = text[text.index("### 1.1. Capabilities") : text.index("\n## 2. ")]
    return [line for line in section.splitlines() if line.startswith("- **")]


def test_readme_and_home_list_the_same_capabilities():
    """#905: the README's feature list gained the GGUF runtime caveat while the
    docs home page kept the old bullet; both openers list the same items."""
    readme = (build_docs.ROOT / "README.md").read_text(encoding="utf-8")
    home = (build_docs.ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    bullets = _capability_bullets(readme)
    assert bullets and _capability_bullets(home) == bullets


def _h2_titles(text: str) -> list[str]:
    return [line[3:].split(". ", 1)[-1].strip() for line in text.splitlines() if line.startswith("## ")]


def test_readme_reaches_install_and_a_first_model_before_the_detailed_reference():
    """#472 NN-02: the reader gets installation and a first trained model
    before the architecture walkthrough; the detailed capability inventory
    lives on its own reference page, linked from the overview."""
    readme = (build_docs.ROOT / "README.md").read_text(encoding="utf-8")
    titles = _h2_titles(readme)
    assert titles.index("Install") < titles.index("Quickstart") < titles.index("Architecture")
    overview = readme[readme.index("## 1. Overview") : readme.index("## 2. Install")]
    assert "(docs/capabilities.md)" in overview
    pages = {page.source.relative_to(build_docs.ROOT).as_posix() for _, group in load_sections() for page in group}
    assert "docs/capabilities.md" in pages


def test_install_guidance_separates_the_release_from_the_current_source():
    """#472 NN-01: the newest PyPI release can lag the documented source, so
    the README gives both routes; every extra the manifest defines is listed."""
    import tomllib

    readme = (build_docs.ROOT / "README.md").read_text(encoding="utf-8")
    install = readme[readme.index("## 2. Install") : readme.index("## 3. Quickstart")]
    assert "pip install thekaveh-nnx\n" in install
    assert 'pip install "thekaveh-nnx[domains] @ git+https://github.com/thekaveh/NNx.git@main"' in install
    extras = tomllib.loads((build_docs.ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "optional-dependencies"
    ]
    for extra in set(extras) - {"dev", "notebook"}:
        assert f'"thekaveh-nnx[{extra}]"' in install, extra
    for page in ("docs/quickstart.md", "docs/index.md", "examples/README.md"):
        assert "README.md#2-install" in (build_docs.ROOT / page).read_text(encoding="utf-8"), page
    # The documented version is the source's; release-please bumps the marked line.
    version = tomllib.loads((build_docs.ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    (marked,) = [line for line in install.splitlines() if "x-release-please-version" in line]
    assert f"NNx {version} and its unreleased changes" in marked
    config = json.loads((build_docs.ROOT / "release-please-config.json").read_text(encoding="utf-8"))
    bumped = {entry["path"] for entry in config["packages"]["."]["extra-files"]}
    assert {"README.md", "PYPI_README.md"} <= bumped


def test_entry_pages_say_nnx_is_not_flax_nnx():
    """Search results and coding assistants read "NNX" as Google's Flax NNX,
    and the PyPI name `nnx` is another package, so every entry page says
    which NNx this is and how to install it."""
    for path in ("README.md", "PYPI_README.md", "docs/index.md", "docs/quickstart.md"):
        text = (build_docs.ROOT / path).read_text(encoding="utf-8")
        assert "unrelated to Flax NNX (`flax.nnx`)" in text, path
        assert "`pip install nnx`" in text, path

    def note(text: str, heading: str) -> str:
        start = text.index("<!-- executive-summary:end -->") + len("<!-- executive-summary:end -->")
        return text[start : text.index(heading)].strip()

    readme = (build_docs.ROOT / "README.md").read_text(encoding="utf-8")
    home = (build_docs.ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    assert note(readme, "\n## 1. Overview") == note(home, "\n## 1. Why NNx")


def test_onnx_export_prerequisites_agree_across_surfaces():
    """#472 NN-05: the legacy exporter needs the onnx package (NNx raises an
    ImportError naming thekaveh-nnx[onnx] without it, #570); dynamo also
    needs onnxscript."""
    for path in ("README.md", "docs/capabilities.md"):
        text = (build_docs.ROOT / path).read_text(encoding="utf-8")
        assert "onnx` extra" in text or "thekaveh-nnx[onnx]" in text, path
        assert "onnxscript" in text, path
    for path in ("README.md", "docs/index.md", "docs/capabilities.md", "docs/quickstart.md"):
        assert "no extra dep" not in (build_docs.ROOT / path).read_text(encoding="utf-8"), path


def test_public_text_carries_no_private_knowledge_base_links():
    """#472 NN-06/NN-07: [[name]] labels from the maintainers' notes render as
    broken wiki links; the changelog and the builders' docstrings explain
    themselves instead."""
    label = re.compile(r"\[\[[a-z][a-z -]*\]\]")
    assert not label.findall((build_docs.ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    for name in ("nn_optim_params_builder", "nn_scheduler_params_builder", "nn_transformer_params_builder"):
        source = (build_docs.ROOT / "src" / "nnx" / "nn" / "params" / f"{name}.py").read_text(encoding="utf-8")
        assert not label.findall(source), name
    assert not label.findall((build_docs.ROOT / "docs" / "api.md").read_text(encoding="utf-8"))
    # #570: the examples are public text too, scripts and README alike.
    examples = sorted((build_docs.ROOT / "examples").glob("*.py")) + [build_docs.ROOT / "examples" / "README.md"]
    assert len(examples) > 40
    for path in examples:
        assert not label.findall(path.read_text(encoding="utf-8")), path.name


def test_primary_openers_place_product_poster_before_first_section():
    for path, target in (
        (build_docs.ROOT / "README.md", "docs/assets/nnx-poster.png"),
        (build_docs.ROOT / "docs" / "index.md", "assets/nnx-poster.png"),
    ):
        text = path.read_text(encoding="utf-8")
        opener = text[: text.index("\n## ")]
        banner = f'<img src="{target}" alt="NNx neural training banner" width="100%">'
        assert banner in opener
        assert opener.index(banner) < opener.index('<h1 align="center">NNx</h1>')


def test_product_banner_is_a_raster_only_brand_asset():
    banner = build_docs.ROOT / "docs" / "assets" / "nnx-poster.png"
    payload = banner.read_bytes()
    assert payload.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", payload[16:24])
    assert width >= 1200
    assert width / height >= 2
    assert b"nnx-svg-sha256" not in payload
    assert not banner.with_suffix(".svg").exists()
    assert not (build_docs.ROOT / "docs" / "diagrams" / "nnx-poster.html").exists()


def test_product_banner_stays_under_the_large_file_limit():
    """FEAT-069: pre-commit's check-added-large-files (--maxkb=500) checks only
    new files, so an updated banner could grow past it unnoticed."""
    banner = build_docs.ROOT / "docs" / "assets" / "nnx-poster.png"
    assert banner.stat().st_size < 500 * 1024


def test_showcase_videos_are_small_streamable_and_shown():
    """Each Showcase video starts before it is fully downloaded (its index comes
    first), stays under 7 MB and has a thumbnail. The page links the thumbnail
    to the video, and the site shows a player in its place."""
    page = (build_docs.ROOT / "docs" / "showcase.md").read_text(encoding="utf-8")
    videos = sorted((build_docs.ROOT / "docs" / "assets" / "teasers").glob("*.mp4"))
    assert videos
    for video in videos:
        payload = video.read_bytes()
        assert len(payload) < 7 * 1024 * 1024, video.name
        assert 0 < payload.find(b"moov") < payload.find(b"mdat"), video.name
        assert video.with_suffix(".jpg").stat().st_size < 300 * 1024
        assert f"(assets/teasers/{video.stem}.jpg)](assets/teasers/{video.name})" in page
    showcase = next(p for p in build_docs._pages() if p.slug == "Showcase")
    site = build_docs._render_page(showcase, "site", build_docs._source_map("site"))
    wiki = build_docs._render_page(showcase, "wiki", build_docs._source_map("wiki"))
    assert site.count("<video controls") == len(videos) and "<video" not in wiki
    for video in videos:
        assert f'poster="../assets/teasers/{video.stem}.jpg" src="../assets/teasers/{video.name}"' in site
        assert f"](images/teasers/{video.name})" in wiki


def test_a_picture_inside_a_link_is_rewritten_and_checked(tmp_path):
    """A linked picture has two targets. Both follow the page to each surface,
    and the link check fails when the picture is missing."""
    from scripts.docs.build_pypi_readme import render as render_pypi

    overview = next(p for p in build_docs._pages() if p.slug == "Repository-Overview")
    for surface, picture, page in (("site", "assets", "Showcase.md"), ("wiki", "images", "Showcase")):
        text = build_docs._render_page(overview, surface, build_docs._source_map(surface))
        assert f"]({picture}/teasers/doodles.jpg)]({page})" in text, surface
    raw = "https://raw.githubusercontent.com/thekaveh/NNx/main/docs/assets/teasers/doodles.jpg"
    assert f"]({raw})](https://github.com/thekaveh/NNx/blob/main/docs/showcase.md)" in render_pypi()

    (tmp_path / "page.md").write_text("[![a picture](missing.jpg)](page.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing.jpg"):
        build_docs.validate_links(tmp_path, "site")


def test_social_preview_has_the_size_github_asks_for():
    """GitHub shows a 1280x640 social preview best and refuses one over 1 MB."""
    card = build_docs.ROOT / "docs" / "assets" / "nnx-social-preview.png"
    payload = card.read_bytes()
    assert struct.unpack(">II", payload[16:24]) == (1280, 640)
    assert len(payload) < 500 * 1024


def test_product_banner_keeps_texture_in_its_dark_corner():
    """FIX-158: a plain 256-colour quantize flattened the banner's dark fabric
    to 4 colours in its bottom-left 64x64 corner (the resized original has
    289); the gamma-boosted palette keeps 23."""
    image_module = pytest.importorskip("PIL.Image")
    with image_module.open(build_docs.ROOT / "docs" / "assets" / "nnx-poster.png") as banner:
        corner = banner.convert("RGB").crop((0, banner.height - 64, 64, banner.height))
    assert len(corner.getcolors(64 * 64)) >= 16


def test_audited_copy_does_not_reintroduce_unsupported_claims():
    sources = [build_docs.ROOT / "README.md", *(build_docs.ROOT / "docs").glob("*.md")]
    text = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    for unsupported in (
        "each batch / epoch",
        "often beats LoRA",
        "Often outperforms LoRA",
        "1.9× speedup",
        "≈1.9× speedup",
        "the only toolkit treating GNNs as first-class",
        "No mainstream alternative",
        "no mainstream alternative",
        "track_grad_norm",
    ):
        assert unsupported not in text


def test_canonical_api_reference_is_portable_and_covers_recent_public_signatures():
    api = (build_docs.ROOT / "docs" / "api.md").read_text(encoding="utf-8")

    assert api == render_api_reference()
    assert "::: nnx" not in api
    assert "type alias nnx.nn.nn_model.TrainStepFn" in api
    assert "class nnx.nn.enum.activations.Activations(Enum)" in api
    assert "Enum values: `ELU`, `SELU`, `TANH`, `RELU`" in api
    for signature in (
        "NNTabularDataset",
        "target_dtype",
        "NNModel.train",
        "salt",
        "GenerativeNNModel.generate",
        "on_token",
        "NNCheckpoint.from_file",
        "map_location",
        "nnx.vis_utils.confusion_matrix",
        "nnx.vis_utils.classification_report",
        "nnx.utils.print_tree",
        "nnx.nn.nn_model.NNModel.predict",
        "nnx.trainer.trainer.Trainer.train",
        "nnx.nn.params.nn_run.NNRun.load",
    ):
        assert signature in api


def test_recent_public_features_are_covered_by_user_guides():
    concepts = (build_docs.ROOT / "docs" / "concepts.md").read_text(encoding="utf-8")
    recipes = (build_docs.ROOT / "docs" / "quickstart-recipes.md").read_text(encoding="utf-8")
    dpo = (build_docs.ROOT / "docs" / "dpo.md").read_text(encoding="utf-8")
    lm = (build_docs.ROOT / "docs" / "lm.md").read_text(encoding="utf-8")

    assert "target_dtype=torch.float32" in recipes
    assert 'salt="replicate-2"' in concepts
    assert all(metric in dpo for metric in ("reward_chosen", "reward_rejected", "reward_accuracy"))
    assert "on_token=" in lm
    assert "map_location=" in concepts


def test_repository_docs_validation_rejects_untracked_targets(tmp_path: Path):
    source = tmp_path / "README.md"
    target = tmp_path / "ignored.md"
    source.write_text("[Ignored](ignored.md)\n", encoding="utf-8")
    target.write_text("# Ignored\n", encoding="utf-8")

    with pytest.raises(ValueError, match="untracked repo link"):
        build_docs.validate_repository_sources(tmp_path, [source], {source.resolve()})


def test_repository_docs_validation_reads_a_picture_inside_a_link(tmp_path: Path):
    source = tmp_path / "README.md"
    picture = tmp_path / "teaser.png"
    source.write_text("[![Teaser](teaser.png)](#clip)\n\n# Clip\n", encoding="utf-8")

    with pytest.raises(ValueError, match="broken repo link"):
        build_docs.validate_repository_sources(tmp_path, [source], {source.resolve()})
    picture.write_bytes(b"png")
    with pytest.raises(ValueError, match="untracked repo link"):
        build_docs.validate_repository_sources(tmp_path, [source], {source.resolve()})
    build_docs.validate_repository_sources(tmp_path, [source], {source.resolve(), picture.resolve()})


def test_repository_docs_validation_rejects_untracked_sources(tmp_path: Path):
    source = tmp_path / "README.md"
    source.write_text("# Untracked source\n", encoding="utf-8")

    with pytest.raises(ValueError, match="untracked repo source"):
        build_docs.validate_repository_sources(tmp_path, [source], set())


def test_repository_docs_have_no_placeholder_markers_or_tracked_ignored_files():
    build_docs.validate_repository_docs()


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("A paragraph line.\n- an item that joins it\n", "blank line"),
        ("- **Parent.**\n  - a child the site flattens\n", "four spaces"),
        ("- an item\n\n  a paragraph that ends the list\n", "indent a paragraph"),
        ("1. a step\n\n   a paragraph that ends the list\n", "indent a paragraph"),
        (
            "- **Parent.**\n\n  A paragraph that ends the list.\n\n    - an item the site renders as code\n",
            "indent a paragraph",
        ),
        ("- an item\n\n  ```bash\n  make docs\n  ```\n", "indent fenced code"),
    ],
)
def test_list_markup_the_site_renders_differently_is_refused(tmp_path: Path, text: str, problem: str):
    with pytest.raises(ValueError, match=problem):
        build_docs.validate_list_markup(tmp_path / "page.md", text)


def test_list_markup_the_site_renders_like_github_is_accepted(tmp_path: Path):
    build_docs.validate_list_markup(
        tmp_path / "page.md",
        "A paragraph.\n\n- an item\n  continued\n- **Parent.**\n    - a child\n\n```\nnot\n- a list\n```\n",
    )
    build_docs.validate_list_markup(
        tmp_path / "page.md",
        "- **Parent.**\n\n    A paragraph inside the item.\n\n    - a child\n\n    ```bash\n    make docs\n"
        "      indented\n    ```\n\n    More text.\n\nA paragraph after the list.\n\n  ```\n  code\n  ```\n",
    )


def test_external_contract_tool_versions_match_automation_sources():
    contracts = (build_docs.ROOT / "docs" / "external-contracts.md").read_text(encoding="utf-8")
    requirements = (build_docs.ROOT / "requirements-tools.txt").read_text(encoding="utf-8")
    requirement_versions = {
        name: version
        for line in requirements.splitlines()
        if "==" in line and not line.startswith("#")
        for name, version in [line.split("==", 1)]
    }
    lock = (build_docs.ROOT / "uv.lock").read_text(encoding="utf-8")

    def locked_version(name: str) -> str:
        match = re.search(rf'\[\[package\]\]\nname = "{re.escape(name)}"\nversion = "([^"]+)"', lock)
        assert match is not None, name
        return match.group(1)

    for tool in ("uv", "pip-audit", "twine"):
        assert f"`{tool}=={requirement_versions[tool]}`" in contracts
    # The release runs twine and pip-audit from the lock: the ledger and the
    # contributor tool file name the locked versions.
    for tool in ("pip-audit", "twine"):
        assert requirement_versions[tool] == locked_version(tool), tool
    assert f"Pyright `{locked_version('pyright')}`" in contracts
    assert f"Ruff `{locked_version('ruff')}`" in contracts
    assert f"`setuptools=={locked_version('setuptools')}`" in contracts
    assert "Reusable release workflow" not in contracts
    # test_dependabot_config_lists_every_uv_bump_hand_edit checks the uv version
    # input of every setup-uv step.


def test_pinned_uv_includes_the_ca_store_fix():
    """GHSA-hq85-5cpj-mr62: uv before 0.13.4 bundles a CA store that trusts an
    emSign root whose intermediate keys are compromised. Automation installs
    the uv that requirements-tools.txt pins (the ledger and every setup-uv
    input are held to it), so that pin must carry the fix."""
    requirements = (build_docs.ROOT / "requirements-tools.txt").read_text(encoding="utf-8")
    (uv,) = (line.split("==", 1)[1].strip() for line in requirements.splitlines() if line.startswith("uv=="))
    assert tuple(int(part) for part in uv.split(".")) >= (0, 13, 4), uv


def _dependabot_groups(ecosystem: str) -> dict:
    config = yaml.safe_load((build_docs.ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    (update,) = (update for update in config["updates"] if update["package-ecosystem"] == ecosystem)
    return update.get("groups", {})


def _dependabot_group(ecosystem: str, dependency: str) -> str | None:
    """The group a Dependabot version update puts ``dependency`` in, per the
    documented rule: "If a dependency matches more than one rule, it's included
    in the first group that it matches." None when no group matches. See
    _assert_lists_exact_names for when dependabot-core's own ranking agrees."""
    for name, group in _dependabot_groups(ecosystem).items():
        if any(fnmatch.fnmatchcase(dependency, pattern) for pattern in group.get("patterns", [])) and not any(
            fnmatch.fnmatchcase(dependency, pattern) for pattern in group.get("exclude-patterns", [])
        ):
            return name
    return None


def _assert_lists_exact_names(ecosystem: str, group: str) -> None:
    """dependabot-core's updater sends a dependency that matches several groups
    to the most specific one (a pattern equal to its name ranks first, "*"
    last), keeps file order for ties, matches case-insensitively and treats
    only "*" as a wildcard. A dependency that first-matches a group of exact
    lower-case names equals one of its patterns, so it ranks first there and
    dependabot-core puts it in the same group as _dependabot_group. Its uv
    parser names a dependency in PEP 503 form but leaves patterns as written,
    so a uv pattern must already be in that form."""
    exact = r"[a-z0-9]+(-[a-z0-9]+)*" if ecosystem == "uv" else r"[a-z0-9][a-z0-9._/-]*"
    for pattern in _dependabot_groups(ecosystem)[group]["patterns"]:
        assert re.fullmatch(exact, pattern), pattern


def _pep503(name: str) -> str:
    """The name dependabot-core's uv parser gives a pinned package."""
    return re.sub(r"[-_.]+", "-", name).lower()


def test_every_ledger_and_tool_file_pin_first_matches_the_pinned_tools_group():
    """FIX-099: a pinned tool's bump needs hand edits to land, so it must not
    share a pull request with (and hold back) the catch-all group's updates."""
    contracts = (build_docs.ROOT / "docs" / "external-contracts.md").read_text(encoding="utf-8")
    requirements = (build_docs.ROOT / "requirements-tools.txt").read_text(encoding="utf-8")
    pins = {
        _pep503(line.split("==", 1)[0].strip())
        for line in requirements.splitlines()
        if "==" in line and not line.startswith("#")
    }
    for row in ("Maintenance tooling", "Package publishing"):
        (line,) = (line for line in contracts.splitlines() if line.startswith(f"| {row} |"))
        for item in (item.strip() for item in line.split("|")[2].split(";")):
            if item == "PyPI OIDC":  # a trust relationship, not a package
                continue
            # `name==version` or Name `version`; an entry in any other form fails here.
            match = re.fullmatch(r"`([\w.-]+)==[^`]+`|([A-Z][\w-]*) `\d[^`]*`", item)
            assert match is not None, item
            pins.add(_pep503(match.group(1) or match.group(2)))
    assert {"uv", "pip-audit", "twine", "setuptools", "pyright", "ruff"} <= pins
    assert _dependabot_group("uv", "an-unpinned-dependency") == "python-dependencies"
    _assert_lists_exact_names("uv", "pinned-tools")
    for pin in sorted(pins):
        assert _dependabot_group("uv", pin) == "pinned-tools", pin


def test_setup_uv_first_matches_a_github_actions_group_of_its_own():
    """FIX-099: test_pypi_publication pins the setup-uv commit, so a setup-uv
    bump stays red until that pin is edited; no other action bump may wait on it."""
    actions = set()
    for workflow in (build_docs.ROOT / ".github" / "workflows").glob("*.yml"):
        actions |= set(re.findall(r"uses: ([\w.-]+/[\w.-]+)[\w./-]*@", workflow.read_text(encoding="utf-8")))
    assert "astral-sh/setup-uv" in actions
    group = _dependabot_group("github-actions", "astral-sh/setup-uv")
    assert group not in (None, "github-actions")
    _assert_lists_exact_names("github-actions", group)
    for action in sorted(actions - {"astral-sh/setup-uv"}):
        assert _dependabot_group("github-actions", action) != group, action


def test_dependabot_config_lists_every_uv_bump_hand_edit():
    """FIX-099: the hand edits a uv bump needs, listed where its pull request's
    group is defined, and each one checked here so a bump stays red until all land."""
    requirements = (build_docs.ROOT / "requirements-tools.txt").read_text(encoding="utf-8")
    (uv,) = (line.split("==", 1)[1].strip() for line in requirements.splitlines() if line.startswith("uv=="))
    contracts = (build_docs.ROOT / "docs" / "external-contracts.md").read_text(encoding="utf-8")
    ledger_rows = [line for line in contracts.splitlines() if f"`uv=={uv}`" in line]
    assert [line.split("|")[1].strip() for line in ledger_rows] == ["Maintenance tooling", "Package publishing"]
    setup_uv_steps = {}
    for workflow in sorted((build_docs.ROOT / ".github" / "workflows").glob("*.yml")):
        jobs = yaml.safe_load(workflow.read_text(encoding="utf-8"))["jobs"]
        steps = [
            step
            for job in jobs.values()
            for step in job.get("steps", [])
            if step.get("uses", "").startswith("astral-sh/setup-uv@")
        ]
        assert [step["with"]["version"] for step in steps] == [uv] * len(steps), workflow
        if steps:
            setup_uv_steps[workflow.name] = len(steps)
    dependabot = (build_docs.ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    comments = " ".join(line.strip().lstrip("#").strip() for line in dependabot.splitlines())
    total = sum(setup_uv_steps.values())
    per_file = ", ".join(f"{name} {count}" for name, count in setup_uv_steps.items())
    assert f"A uv bump needs {len(ledger_rows) + total} hand edits" in comments
    assert f"({total}: {per_file})" in comments
    # Security updates skip the groups above and target main, not develop.
    assert "Security updates ignore every option below, groups included" in comments
    assert "each opens ungrouped against the default branch, main" in comments


def test_generated_mkdocs_has_no_repository_chrome(tmp_path: Path):
    output = tmp_path / "mkdocs.yml"
    render_mkdocs(output)
    config = yaml.safe_load(output.read_text(encoding="utf-8"))
    assert config["docs_dir"] == "generated/site"
    assert "repo_url" not in config
    assert "repo_name" not in config
    labels = str(config["nav"])
    assert "1. Home" in labels
    assert "25. License" in labels
    assert {key: config[key] for key in ("site_name", "site_description", "site_url", "docs_dir", "site_dir")} == {
        "site_name": "NNx",
        "site_description": "Lightweight PyTorch training, evaluation, and visualization toolkit",
        "site_url": "https://thekaveh.github.io/NNx/",
        "docs_dir": "generated/site",
        "site_dir": "site",
    }
    assert config["theme"] == {
        "name": "material",
        "font": {"text": "Inter", "code": "JetBrains Mono"},
        "features": ["navigation.sections", "navigation.expand", "content.code.copy", "search.suggest"],
        "palette": [
            {"scheme": "slate", "toggle": {"icon": "material/weather-sunny", "name": "Switch to light mode"}},
            {"scheme": "default", "toggle": {"icon": "material/weather-night", "name": "Switch to dark mode"}},
        ],
    }
    assert config["extra_css"] == ["stylesheets/extra.css"]
    assert config["plugins"] == ["search"]
    assert config["markdown_extensions"] == [
        "admonition",
        "attr_list",
        "pymdownx.details",
        "pymdownx.superfences",
        "pymdownx.highlight",
        "pymdownx.inlinehilite",
        {"toc": {"permalink": True}},
    ]
    assert config["nav"] == [
        {"1. Home": "index.md"},
        {"2. Quickstart": "Quickstart.md"},
        {"3. Quickstart recipes": "Quickstart-recipes.md"},
        {
            "Core guides": [
                {"4. Concepts": "Concepts.md"},
                {"5. Model surgery": "Model-surgery.md"},
                {"6. HuggingFace Hub": "HuggingFace-Hub.md"},
                {"7. Embeddings": "Embeddings.md"},
                {"8. Language modeling": "Language-modeling.md"},
                {"9. I-JEPA": "I-JEPA.md"},
                {"10. Experimental GGUF export": "Experimental-GGUF-export.md"},
                {"11. DPO": "DPO.md"},
                {"12. Typed decisions": "Typed-decisions.md"},
            ]
        },
        {
            "Reference": [
                {"13. API reference": "API-reference.md"},
                {"14. External dependency contracts": "External-dependency-contracts.md"},
                {"15. Export conformance": "Export-conformance.md"},
                {"16. Framework comparison": "Framework-comparison.md"},
                {"17. Architecture": "Architecture.md"},
                {"18. Capability reference": "Capability-reference.md"},
            ]
        },
        {
            "Project": [
                {"19. Repository overview": "Repository-Overview.md"},
                {"20. Examples": "Examples.md"},
                {"21. Contributing": "Contributing.md"},
                {"22. Security policy": "Security-Policy.md"},
                {"23. Test import boundaries": "Test-Import-Boundaries.md"},
                {"24. Changelog": "Changelog.md"},
                {"25. License": "License.md"},
                {"26. Decision-model pilot": "Decision-model-pilot.md"},
                {"27. Feature composition": "Feature-composition.md"},
            ]
        },
        {"Showcase": [{"28. Showcase": "Showcase.md"}]},
    ]


def test_manifest_rejects_nonsequential_numbering(tmp_path: Path, monkeypatch):
    manifest = yaml.safe_load(build_docs.MANIFEST.read_text(encoding="utf-8"))
    manifest["sections"][1]["number"] = "99"  # unique, but out of sequence
    invalid = tmp_path / "manifest.yaml"
    invalid.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    monkeypatch.setattr(build_docs, "MANIFEST", invalid)

    with pytest.raises(ValueError, match="ordered sequence"):
        build_docs.load_sections()


@pytest.mark.parametrize("contents", ["", "- sections"])
def test_manifest_rejects_non_mapping_root(tmp_path: Path, monkeypatch, contents: str):
    invalid = tmp_path / "manifest.yaml"
    invalid.write_text(contents, encoding="utf-8")
    monkeypatch.setattr(build_docs, "MANIFEST", invalid)

    with pytest.raises(ValueError, match="invalid documentation manifest"):
        build_docs.load_sections()


@pytest.mark.parametrize(
    "sections",
    [
        [None],
        [{"title": "Group", "children": "not-a-list"}],
        [{"number": "1", "title": "Missing source"}],
    ],
)
def test_manifest_rejects_malformed_nested_schema(tmp_path: Path, monkeypatch, sections):
    invalid = tmp_path / "manifest.yaml"
    invalid.write_text(
        yaml.safe_dump({"surfaces": ["repo", "site", "wiki"], "numbering": "navigation", "sections": sections}),
        encoding="utf-8",
    )
    monkeypatch.setattr(build_docs, "MANIFEST", invalid)

    with pytest.raises(ValueError, match="invalid documentation manifest"):
        build_docs.load_sections()


def test_manifest_rejects_empty_group(tmp_path: Path, monkeypatch):
    invalid = tmp_path / "manifest.yaml"
    invalid.write_text(
        yaml.safe_dump(
            {
                "surfaces": ["repo", "site", "wiki"],
                "numbering": "navigation",
                "sections": [{"title": "Empty", "children": []}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(build_docs, "MANIFEST", invalid)

    with pytest.raises(ValueError, match="non-empty children"):
        build_docs.load_sections()


def test_manifest_rejects_unsafe_slug(tmp_path: Path, monkeypatch):
    manifest = yaml.safe_load(build_docs.MANIFEST.read_text(encoding="utf-8"))
    manifest["sections"][0]["slug"] = "../escape"
    invalid = tmp_path / "manifest.yaml"
    invalid.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    monkeypatch.setattr(build_docs, "MANIFEST", invalid)

    with pytest.raises(ValueError, match="filename-safe slug"):
        build_docs.load_sections()


@pytest.mark.parametrize(("location", "key"), [("root", "sectons"), ("section", "titel"), ("page", "slgu")])
def test_manifest_rejects_unknown_keys(tmp_path: Path, monkeypatch, location: str, key: str):
    manifest = yaml.safe_load(build_docs.MANIFEST.read_text(encoding="utf-8"))
    if location == "root":
        manifest[key] = []
    elif location == "section":
        manifest["sections"][2][key] = "typo"
    else:
        manifest["sections"][3]["children"][0][key] = "typo"
    invalid = tmp_path / "manifest.yaml"
    invalid.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    monkeypatch.setattr(build_docs, "MANIFEST", invalid)

    with pytest.raises(ValueError, match="unknown keys"):
        build_docs.load_sections()


@pytest.mark.parametrize("slug", ["index", "INDEX"])
def test_manifest_rejects_site_output_collisions(tmp_path: Path, monkeypatch, slug: str):
    manifest = yaml.safe_load(build_docs.MANIFEST.read_text(encoding="utf-8"))
    manifest["sections"][1]["slug"] = slug
    invalid = tmp_path / "manifest.yaml"
    invalid.write_text(yaml.safe_dump(manifest), encoding="utf-8")
    monkeypatch.setattr(build_docs, "MANIFEST", invalid)

    with pytest.raises(ValueError, match="site output paths"):
        build_docs.load_sections()


def test_output_rejects_repository_root():
    with pytest.raises(ValueError, match="repository or one of its ancestors"):
        render_wiki(build_docs.ROOT)


def test_output_rejects_symlink(tmp_path: Path):
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)

    with pytest.raises(ValueError, match="symlink"):
        render_wiki(link)


def test_output_rejects_symlinked_parent(tmp_path: Path, monkeypatch):
    external = tmp_path / "external"
    target = external / "site"
    target.mkdir(parents=True)
    sentinel = target / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    generated = tmp_path / "generated"
    generated.symlink_to(external, target_is_directory=True)
    monkeypatch.setattr(build_docs, "GENERATED", generated)

    with pytest.raises(ValueError, match="symlink"):
        render_site(generated / "site")

    assert sentinel.read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize(("alias", "parent"), [("/tmp", "/tmp"), ("/var", "/var/tmp")])
def test_output_accepts_the_standard_macos_aliases(alias, parent, monkeypatch):
    if not Path(alias).is_symlink() or Path(alias).resolve() != Path(f"/private{alias}"):
        pytest.skip(f"macOS {alias} alias is not present")
    monkeypatch.setattr(build_docs, "ROOT", Path("/Users/nnx/repository"))
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        output = Path(directory) / "output"
        build_docs._prepare_output(output)
        assert str(output).startswith(f"{parent}/") and output.is_dir()


def test_output_rejects_nonempty_unmanaged_directory_without_deleting_it(tmp_path: Path):
    output = tmp_path / "existing"
    output.mkdir()
    sentinel = output / "unrelated.txt"
    sentinel.write_text("keep", encoding="utf-8")

    with pytest.raises(ValueError, match="nonempty unmanaged"):
        render_wiki(output)

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_check_mode_does_not_replace_generated_outputs(tmp_path: Path, monkeypatch):
    generated = tmp_path / "generated"
    site = generated / "site"
    site.mkdir(parents=True)
    sentinel = site / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(build_docs, "GENERATED", generated)

    build_docs.build(check=True)

    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_site_and_wiki_are_self_contained(tmp_path: Path):
    site = tmp_path / "site"
    wiki = tmp_path / "wiki"
    render_site(site)
    render_wiki(wiki)
    validate_links(site, "site")
    validate_links(wiki, "wiki")
    for root in (site, wiki):
        markdown = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.md"))
        assert "](https://github.com/thekaveh/NNx/blob/" not in markdown
    assert (site / "assets" / "training-lifecycle.svg").is_file()
    assert (site / "assets" / "training-lifecycle.png").is_file()
    assert (wiki / "images" / "docs-projection.svg").is_file()
    assert (wiki / "images" / "docs-projection.png").is_file()
    assert "assets/nnx-poster.png" in (site / "index.md").read_text(encoding="utf-8")
    assert "images/nnx-poster.png" in (wiki / "Home.md").read_text(encoding="utf-8")
    assert "assets/architecture.svg" in (site / "Architecture.md").read_text(encoding="utf-8")
    assert "images/architecture.png" in (wiki / "Architecture.md").read_text(encoding="utf-8")
    assert (site / "License.md").read_text(encoding="utf-8").startswith("# 25. License\n")
    assert (wiki / "License.md").read_text(encoding="utf-8").startswith("# 25. License\n")
    assert "(Concepts)" in (wiki / "Home.md").read_text(encoding="utf-8")
    assert "(Concepts.md)" not in (wiki / "Home.md").read_text(encoding="utf-8")
    assert "security/advisories/new" in (wiki / "Security-Policy.md").read_text(encoding="utf-8")


def test_fragment_only_links_are_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Present\n\n[bad](#missing)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken site anchor"):
        validate_links(tmp_path, "site")


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_links_inside_fenced_examples_are_not_validated(tmp_path: Path, fence: str):
    (tmp_path / "Page.md").write_text(f"{fence}markdown\n[example](missing.md)\n{fence}\n", encoding="utf-8")
    validate_links(tmp_path, "site")


@pytest.mark.parametrize("delimiter", ["`", "``"])
def test_links_inside_inline_code_are_not_validated(tmp_path: Path, delimiter: str):
    (tmp_path / "Page.md").write_text(
        f"Use {delimiter}[example](missing.md){delimiter} literally.\n",
        encoding="utf-8",
    )
    validate_links(tmp_path, "site")


def test_nested_inline_link_syntax_is_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("[outer [inner]](Missing(a(b)c).md)\n", encoding="utf-8")

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_escaped_opening_bracket_is_not_validated_as_a_link(tmp_path: Path):
    (tmp_path / "Page.md").write_text("\\[example](Missing.md)\n", encoding="utf-8")

    validate_links(tmp_path, "site")


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_info_like_fence_content_does_not_end_validation_fence(tmp_path: Path, fence: str):
    (tmp_path / "Page.md").write_text(
        f"{fence}text\n{fence}python\n[example](missing.md)\n{fence}\n",
        encoding="utf-8",
    )
    validate_links(tmp_path, "site")


def test_wiki_duplicate_heading_anchors_use_github_suffixes(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Changed\n\n# Changed\n\n[second](#changed-1)\n", encoding="utf-8")
    validate_links(tmp_path, "wiki")


def test_wiki_heading_anchor_allocation_avoids_global_collisions(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        "# Foo\n\n# Foo\n\n# Foo-1\n\n[third](#foo-1-1)\n",
        encoding="utf-8",
    )

    validate_links(tmp_path, "wiki")


@pytest.mark.parametrize("surface", ["site", "wiki"])
def test_setext_heading_anchors_are_validated(tmp_path: Path, surface: str):
    (tmp_path / "Page.md").write_text(
        "Setext heading\n==============\n\n[heading](#setext-heading)\n", encoding="utf-8"
    )

    validate_links(tmp_path, surface)


def test_explicit_attr_list_heading_ids_are_validated_for_site(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Descriptive heading {#stable-id}\n\n[heading](#stable-id)\n", encoding="utf-8")

    validate_links(tmp_path, "site")


def test_combined_attr_list_heading_ids_are_validated_for_site(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        '# Descriptive heading {#stable-id .featured data-kind="guide"}\n\n[heading](#stable-id)\n',
        encoding="utf-8",
    )

    validate_links(tmp_path, "site")


@pytest.mark.parametrize(
    ("heading", "anchor"),
    [
        ("# A  B", "a-b"),
        ("# A &amp; B", "a-b"),
    ],
)
def test_automatic_heading_ids_match_python_markdown(tmp_path: Path, heading: str, anchor: str):
    (tmp_path / "Page.md").write_text(f"{heading}\n\n[heading](#{anchor})\n", encoding="utf-8")

    validate_links(tmp_path, "site")


def test_wiki_automatic_heading_ids_decode_entities(tmp_path: Path):
    # GitHub keeps one hyphen per space: "A & B" -> "a--b" (the live wiki
    # renders "Changed — PyPI distribution name" as #changed--pypi-...).
    (tmp_path / "Page.md").write_text("# A &amp; B\n\n[heading](#a--b)\n", encoding="utf-8")

    validate_links(tmp_path, "wiki")
    (tmp_path / "Page.md").write_text("# A &amp; B\n\n[heading](#a-b)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken wiki anchor"):
        validate_links(tmp_path, "wiki")


def test_repeated_headings_number_like_github(tmp_path: Path):
    (tmp_path / "Page.md").write_text("## Changed\n\n## Changed\n\n[second](#changed-1)\n", encoding="utf-8")
    validate_links(tmp_path, "wiki")


@pytest.mark.parametrize(
    ("heading", "anchor"),
    [("# [Release notes](https://example.com)", "release-notes"), ("# Über", "über")],
)
def test_wiki_heading_ids_use_rendered_github_text(tmp_path: Path, heading: str, anchor: str):
    (tmp_path / "Page.md").write_text(f"{heading}\n\n[heading](#{anchor})\n", encoding="utf-8")

    validate_links(tmp_path, "wiki")


def test_links_inside_blockquoted_fences_are_not_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        "> ~~~markdown\n> [example](Missing.md)\n> [missing]: Missing.md\n> ~~~\n",
        encoding="utf-8",
    )

    validate_links(tmp_path, "wiki")


def test_links_inside_pre_blocks_are_not_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("<pre>\n[example](Missing.md)\n</pre>\n", encoding="utf-8")

    validate_links(tmp_path, "site")


def test_raw_html_links_and_images_are_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        '<a href="Missing.md">Missing</a> <img src="missing.png">\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_unquoted_raw_html_links_are_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("<a href=Missing.md>Missing</a>\n", encoding="utf-8")

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_markdown_like_html_attributes_are_not_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        '<table data-example="[Literal](Missing.md)"><tr><td>ok</td></tr></table>\n',
        encoding="utf-8",
    )

    validate_links(tmp_path, "site")


def test_links_inside_list_contained_fences_are_not_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("- ~~~markdown\n  [Literal](Missing.md)\n  ~~~\n", encoding="utf-8")

    validate_links(tmp_path, "wiki")


def test_list_contained_heading_anchors_are_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("- ## Listed heading\n\n[heading](#listed-heading)\n", encoding="utf-8")

    validate_links(tmp_path, "wiki")


def test_site_does_not_create_anchors_from_superfence_contents(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        "```markdown\n# Phantom heading\n```\n\n[phantom](#phantom-heading)\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="broken site anchor"):
        validate_links(tmp_path, "site")


@pytest.mark.parametrize(
    "text",
    [
        '```html\n<a href="Missing.md">literal</a>\n```\n',
        '<!-- <a href="Missing.md">literal</a> -->\n',
        '<pre><a href="Missing.md">literal</a></pre>\n',
    ],
)
def test_html_targets_in_literal_blocks_are_not_validated(tmp_path: Path, text: str):
    (tmp_path / "Page.md").write_text(text, encoding="utf-8")

    validate_links(tmp_path, "wiki")


def test_literal_html_anchor_in_fence_does_not_satisfy_wiki_fragment(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        '```html\n<a id="phantom"></a>\n```\n\n[phantom](#phantom)\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="broken wiki anchor"):
        validate_links(tmp_path, "wiki")


def test_manifest_rejects_duplicate_mapping_keys(tmp_path: Path, monkeypatch):
    duplicate = tmp_path / "manifest.yaml"
    duplicate.write_text(
        "surfaces: [repo, site, wiki]\nnumbering: navigation\nsections:\n"
        "  - number: '1'\n    title: Home\n    source: README.md\n    slug: Home\n    slug: Duplicate\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(build_docs, "MANIFEST", duplicate)

    with pytest.raises(ValueError, match="duplicate key"):
        build_docs.load_sections()


def test_link_validation_rejects_projection_escape(tmp_path: Path):
    projection = tmp_path / "projection"
    projection.mkdir()
    (tmp_path / "Outside.md").write_text("# Outside\n", encoding="utf-8")
    (projection / "Page.md").write_text("[outside](../Outside.md)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="outside the projection"):
        validate_links(projection, "wiki")


def test_site_anchor_discovery_matches_configured_extensions(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        "??? note\n    ## Detail heading\n\n[detail](#detail-heading)\n",
        encoding="utf-8",
    )
    validate_links(tmp_path, "site")


def test_site_anchor_discovery_accepts_id_on_any_html_element(tmp_path: Path):
    (tmp_path / "Page.md").write_text('<div id="stable"></div>\n\n[stable](#stable)\n', encoding="utf-8")
    validate_links(tmp_path, "site")


def test_source_map_rejects_asset_symlinks(tmp_path: Path, monkeypatch):
    repository = tmp_path / "repo"
    assets = repository / "docs" / "assets"
    assets.mkdir(parents=True)
    outside = tmp_path / "outside.svg"
    outside.write_text("<svg/>", encoding="utf-8")
    (assets / "escape.svg").symlink_to(outside)
    (repository / "README.md").write_text("# 1. Home\n", encoding="utf-8")
    (repository / "docs" / "manifest.yaml").write_text(
        "surfaces: [repo, site, wiki]\nnumbering: navigation\nsections:\n"
        "  - number: '1'\n    title: Home\n    source: README.md\n    slug: Home\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(build_docs, "ROOT", repository)
    monkeypatch.setattr(build_docs, "MANIFEST", repository / "docs" / "manifest.yaml")
    with pytest.raises(ValueError, match="asset symlink"):
        build_docs._source_map("site")


def test_source_map_rejects_asset_directory_symlinks(tmp_path: Path, monkeypatch):
    repository = tmp_path / "repo"
    assets = repository / "docs" / "assets"
    assets.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "escape.svg").write_text("<svg/>", encoding="utf-8")
    (assets / "escape").symlink_to(outside, target_is_directory=True)
    (repository / "README.md").write_text("# 1. Home\n", encoding="utf-8")
    manifest = repository / "docs" / "manifest.yaml"
    manifest.write_text(
        "surfaces: [repo, site, wiki]\nnumbering: navigation\nsections:\n"
        "  - number: '1'\n    title: Home\n    source: README.md\n    slug: Home\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(build_docs, "ROOT", repository)
    monkeypatch.setattr(build_docs, "MANIFEST", manifest)
    with pytest.raises(ValueError, match="asset symlink"):
        build_docs._source_map("site")


def test_wiki_nested_list_heading_anchor_is_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        "- item\n    - ## Nested heading\n\n[heading](#nested-heading)\n",
        encoding="utf-8",
    )
    validate_links(tmp_path, "wiki")


def test_wiki_list_thematic_break_does_not_create_setext_anchor(tmp_path: Path):
    (tmp_path / "Page.md").write_text("- item\n  ---\n\n[item](#item)\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken wiki anchor"):
        validate_links(tmp_path, "wiki")


@pytest.mark.parametrize("tag", ["script", "style", "div"])
def test_markdown_inside_raw_html_blocks_is_not_validated(tmp_path: Path, tag: str):
    (tmp_path / "Page.md").write_text(f"<{tag}>\n[Literal](Missing.md)\n</{tag}>\n", encoding="utf-8")

    validate_links(tmp_path, "site")


def test_blockquoted_indented_code_is_not_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text(">\n>     [Literal](Missing.md)\n", encoding="utf-8")

    validate_links(tmp_path, "wiki")


def test_blockquoted_reference_definitions_are_validated(tmp_path: Path):
    (tmp_path / "Target.md").write_text("# Target\n", encoding="utf-8")
    (tmp_path / "Page.md").write_text(
        "> [Target][ref]\n>\n> [ref]: Target.md#target\n",
        encoding="utf-8",
    )

    validate_links(tmp_path, "wiki")


def test_projected_html_heading_ids_are_validated_for_wiki(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        '<a id="stable-id"></a>\n# Descriptive heading\n\n[heading](#stable-id)\n',
        encoding="utf-8",
    )

    validate_links(tmp_path, "wiki")


def test_reference_link_definitions_and_usages_are_validated(tmp_path: Path):
    (tmp_path / "Target.md").write_text("# Present\n", encoding="utf-8")
    (tmp_path / "Page.md").write_text(
        "[target][full] and [target again][].\n\n[full]: Target.md#present\n[target again]: Target.md\n",
        encoding="utf-8",
    )

    validate_links(tmp_path, "site")


def test_escaped_reference_labels_are_validated(tmp_path: Path):
    (tmp_path / "Target.md").write_text("# Present\n", encoding="utf-8")
    (tmp_path / "Page.md").write_text(
        "[target][a\\]b]\n\n[a\\]b]: Target.md#present\n",
        encoding="utf-8",
    )

    validate_links(tmp_path, "site")


def test_undefined_reference_link_usage_is_rejected(tmp_path: Path):
    (tmp_path / "Page.md").write_text("[missing][reference]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="undefined site reference"):
        validate_links(tmp_path, "site")


def test_broken_reference_link_definition_is_rejected(tmp_path: Path):
    (tmp_path / "Page.md").write_text("[missing][reference]\n\n[reference]: Missing.md\n", encoding="utf-8")

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


# #568: definitions in nested list items and links in an outer item's paragraph
# after a nested list are read and validated like their column-0 controls.
NESTED_FULL_REFERENCE = "- Guides\n    - See [the guide][qs].\n\n        [qs]: {target}\n"


@pytest.mark.parametrize(
    ("surface", "target", "projected"),
    [
        ("wiki", "quickstart.md", "Quickstart"),
        ("site", "quickstart.md", "Quickstart.md"),
        ("wiki", "assets/training-lifecycle.png", "images/training-lifecycle.png"),
    ],
)
def test_the_page_map_projects_nested_definitions_and_outer_item_links(surface: str, target: str, projected: str):
    from scripts.docs.build_wiki import rewrite_markdown

    text = (
        NESTED_FULL_REFERENCE.format(target=target)
        + f"- Guides\n    - A nested item.\n\n    Then read [the guide]({target}).\n"
    )
    rendered = rewrite_markdown(
        build_docs.ROOT / "docs" / "concepts.md", text, build_docs._source_map(surface), surface=surface
    )
    assert f"\n        [qs]: {projected}\n" in rendered
    assert rendered.endswith(f"\n    Then read [the guide]({projected}).\n")


@pytest.mark.parametrize("surface", ["site", "wiki"])
def test_a_full_reference_to_a_nested_definition_passes_validate_links(tmp_path: Path, surface: str):
    (tmp_path / "Target.md").write_text("# Present\n", encoding="utf-8")
    (tmp_path / "Page.md").write_text(NESTED_FULL_REFERENCE.format(target="Target.md#present"), encoding="utf-8")

    validate_links(tmp_path, surface)


@pytest.mark.parametrize(
    "text",
    [
        NESTED_FULL_REFERENCE.format(target="Missing.md"),
        "- Guides\n    - A nested item.\n\n    Then read [the guide](Missing.md).\n",
    ],
)
def test_a_missing_nested_or_outer_item_target_fails_validate_links(tmp_path: Path, text: str):
    (tmp_path / "Page.md").write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_a_full_reference_to_a_nested_definition_passes_repository_validation(tmp_path: Path):
    source = tmp_path / "README.md"
    target = tmp_path / "quickstart.md"
    source.write_text(NESTED_FULL_REFERENCE.format(target="quickstart.md"), encoding="utf-8")
    target.write_text("# Quickstart\n", encoding="utf-8")

    build_docs.validate_repository_sources(tmp_path, [source], {source.resolve(), target.resolve()})


@pytest.mark.parametrize(
    "text",
    [
        NESTED_FULL_REFERENCE.format(target="quikstart.md"),
        "- Guides\n    - See [qs].\n\n        [qs]: quikstart.md\n",
        "- Guides\n    - See [qs].\n\n    [qs]: quikstart.md\n",
        "- Guides\n    - A nested item.\n\n    Then read [the guide](quikstart.md).\n",
    ],
)
def test_a_missing_nested_or_outer_item_target_fails_repository_validation(tmp_path: Path, text: str):
    source = tmp_path / "README.md"
    source.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="broken repo link"):
        build_docs.validate_repository_sources(tmp_path, [source], {source.resolve()})


@pytest.mark.parametrize(
    "target",
    [
        "https://thekaveh.github.io/NNx/Concepts/",
        "https://github.com/thekaveh/NNx/wiki/Concepts",
        "https://github.com/thekaveh/NNx/blob/main/docs/concepts.md",
    ],
)
def test_generated_surfaces_reject_cross_surface_origins(tmp_path: Path, target: str):
    (tmp_path / "Page.md").write_text(f"[cross-surface]({target})\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cross-surface site link"):
        validate_links(tmp_path, "site")


@pytest.mark.parametrize("surface", ["site", "wiki"])
def test_generated_surfaces_reject_root_relative_links(tmp_path: Path, surface: str):
    (tmp_path / "Page.md").write_text("[ambiguous](/Concepts)\n", encoding="utf-8")

    with pytest.raises(ValueError, match="root-relative"):
        validate_links(tmp_path, surface)


def test_css_comments_do_not_create_dependencies(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "theme.css").write_text("/* url(missing.png) */\nbody { color: black; }\n", encoding="utf-8")

    validate_links(tmp_path, "site")


def test_css_strings_do_not_create_dependencies(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "theme.css").write_text('body::before { content: "url(missing.png)"; }\n', encoding="utf-8")

    validate_links(tmp_path, "site")


def test_css_image_set_dependencies_are_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "theme.css").write_text('body { background: image-set("missing.png" 1x); }\n', encoding="utf-8")

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_css_image_set_escaped_parenthesis_does_not_hide_dependencies(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "diagram").write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "theme.css").write_text(
        r'body { background: image-set(url(diagram\).png) 1x, "missing.png" 2x); }' + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


@pytest.mark.parametrize(
    "css", [r"body { background: u\72l(missing.png); }", r"body { background: url(missing\2e png); }"]
)
def test_css_escaped_dependencies_are_validated(tmp_path: Path, css: str):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "theme.css").write_text(css + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


@pytest.mark.parametrize("escape", [r"\0", r"\110000", r"\D800"])
def test_css_invalid_escape_codepoints_use_replacement_character(tmp_path: Path, escape: str):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "�").write_text("asset\n", encoding="utf-8")
    (tmp_path / "theme.css").write_text(f"body {{ background: url({escape}); }}\n", encoding="utf-8")
    validate_links(tmp_path, "site")


def test_css_quoted_imports_are_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "theme.css").write_text('@import "missing.css";\n', encoding="utf-8")

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_css_escaped_import_keyword_is_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "theme.css").write_text(r'@\69mport "missing.css";' + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_css_escaped_newline_is_a_continuation(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "present.png").write_bytes(b"image")
    (tmp_path / "theme.css").write_text('body { background: url("present\\\n.png"); }\n', encoding="utf-8")
    validate_links(tmp_path, "site")


def test_css_nested_image_function_is_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "theme.css").write_text('body { background: image-set(image("missing.png") 1x); }\n', encoding="utf-8")
    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_css_directional_image_function_is_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "theme.css").write_text('body { background: image(ltr "missing.png"); }\n', encoding="utf-8")
    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


@pytest.mark.parametrize(
    "html",
    [
        '<style>body { background: url("missing.png"); }</style>',
        '<div style="background: url(/assets/missing.png)"></div>',
    ],
)
def test_html_css_resources_are_validated(tmp_path: Path, html: str):
    (tmp_path / "Page.md").write_text(html + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="(?:broken site link|root-relative site link)"):
        validate_links(tmp_path, "site")


def test_copied_svg_resources_are_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "diagram.svg").write_text('<svg><image href="missing.png"/></svg>\n', encoding="utf-8")

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_svg_stylesheet_processing_instruction_is_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "diagram.svg").write_text(
        '<?xml-stylesheet type="text/css" href="missing.css"?>\n<svg/>\n', encoding="utf-8"
    )

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


@pytest.mark.parametrize(
    "wrapper", ['<!-- <?xml-stylesheet href="missing.css"?> -->', '<![CDATA[<?xml-stylesheet href="missing.css"?>]]>']
)
def test_inactive_svg_stylesheet_text_is_ignored(tmp_path: Path, wrapper: str):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "diagram.svg").write_text(f"<svg>{wrapper}</svg>\n", encoding="utf-8")
    validate_links(tmp_path, "site")


def test_svg_stylesheet_href_text_inside_title_is_ignored(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "diagram.svg").write_text("<?xml-stylesheet title=\"href='missing.css'\"?>\n<svg/>\n", encoding="utf-8")
    validate_links(tmp_path, "site")


def test_svg_stylesheet_duplicate_href_is_rejected(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "diagram.svg").write_text(
        '<?xml-stylesheet href="missing.css" href="present.css"?>\n<svg/>\n', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate processing-instruction attribute"):
        validate_links(tmp_path, "site")


@pytest.mark.parametrize(
    "element",
    [
        "feImage",
        "script",
        "mpath",
        "textPath",
        "filter",
        "pattern",
        "linearGradient",
        "radialGradient",
        "cursor",
        "animate",
        "animateMotion",
        "animateTransform",
        "set",
    ],
)
def test_additional_svg_resources_are_validated(tmp_path: Path, element: str):
    (tmp_path / "Page.md").write_text("# Page\n", encoding="utf-8")
    (tmp_path / "diagram.svg").write_text(
        f'<svg><{element} href="missing.bin"/></svg>\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_wiki_anchor_for_literal_html_code_heading(tmp_path: Path):
    (tmp_path / "Page.md").write_text("# `<tag>`\n\n[tag](#tag)\n", encoding="utf-8")

    validate_links(tmp_path, "wiki")


def test_pyright_configuration_includes_every_script():
    config = build_docs.ROOT / "pyrightconfig.json"
    included = [build_docs.ROOT / entry for entry in json.loads(config.read_text(encoding="utf-8"))["include"]]
    scripts = sorted((build_docs.ROOT / "scripts").rglob("*.py"))

    assert scripts
    assert [path for path in scripts if not any(path.is_relative_to(entry) for entry in included)] == []


def test_diagram_extraction_balances_nested_svg(tmp_path: Path):
    from scripts.docs.extract_architecture_svg import render

    master = tmp_path / "diagram.html"
    master.write_text('<html><svg id="outer"><svg id="inner"></svg><text>after</text></svg></html>', encoding="utf-8")

    assert render(master) == '<svg id="outer"><svg id="inner"></svg><text>after</text></svg>\n'


def test_png_fallback_records_its_svg_source():
    from scripts.docs.extract_architecture_svg import png_matches_source, render_png

    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 12 6"><rect width="12" height="6"/></svg>\n'
    first = render_png(svg)
    second = render_png(svg)

    assert first == second
    assert png_matches_source(first, svg)
    assert not png_matches_source(first, svg.replace("rect", "circle"))


def test_the_png_fallbacks_are_drawn_with_one_installed_font():
    """Cairo takes a stack's first name only; the font it fell back to for ``ui-monospace`` on macOS has no arrow,
    so the fallbacks showed an empty box for each one."""
    from scripts.docs.extract_architecture_svg import DIAGRAMS, _png_source

    for output in DIAGRAMS.values():
        drawn = _png_source(output.read_text(encoding="utf-8"))
        assert set(re.findall(r'font-family="([^"]*)"', drawn)) <= {"Menlo", "DejaVu Sans Mono"}


def test_local_link_lookup_decodes_path_and_ignores_query(tmp_path: Path):
    (tmp_path / "Target copy(1).md").write_text("# Present\n", encoding="utf-8")
    (tmp_path / "Page.md").write_text(
        "[target](Target%20copy\\(1\\).md?view=full#present)\n",
        encoding="utf-8",
    )

    validate_links(tmp_path, "site")


def test_links_inside_multiline_html_comments_are_not_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        "<!--\n[inline](Missing.md)\n[reference][missing]\n-->\n",
        encoding="utf-8",
    )

    validate_links(tmp_path, "site")


def test_multiline_inline_links_are_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("[missing](\nMissing.md\n)\n", encoding="utf-8")

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_multiline_reference_definitions_are_validated(tmp_path: Path):
    (tmp_path / "Target.md").write_text("# Present\n", encoding="utf-8")
    (tmp_path / "Page.md").write_text(
        '[target][ref]\n\n[ref]:\n    Target.md#present "Docs"\n',
        encoding="utf-8",
    )

    validate_links(tmp_path, "site")


def test_broken_multiline_reference_definitions_are_rejected(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        "[missing][ref]\n\n[ref]:\n    Missing.md\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_links_inside_complete_inline_html_comments_are_not_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        "<!-- [inline](Missing.md) and [reference][missing] -->\n",
        encoding="utf-8",
    )

    validate_links(tmp_path, "site")


def test_link_after_complete_inline_html_comment_is_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        "<!-- [ignored](Also-Missing.md) --> [missing](Missing.md)\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=r": Missing\.md$"):
        validate_links(tmp_path, "site")


def test_html_comment_marker_inside_code_span_does_not_hide_later_links(tmp_path: Path):
    (tmp_path / "Page.md").write_text(
        "Use `<!--` literally.\n\n[missing](Missing.md)\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="broken site link"):
        validate_links(tmp_path, "site")


def test_links_inside_four_space_indented_code_are_not_validated(tmp_path: Path):
    (tmp_path / "Page.md").write_text("    [example](Missing.md)\n", encoding="utf-8")

    validate_links(tmp_path, "site")


@pytest.mark.parametrize("surface", ["site", "wiki"])
@pytest.mark.parametrize(
    "heading",
    [
        "> ## Blockquoted heading",
        "> Blockquoted heading\n> -------------------",
    ],
)
def test_blockquoted_heading_anchors_are_validated(tmp_path: Path, surface: str, heading: str):
    (tmp_path / "Page.md").write_text(
        f"{heading}\n\n[heading](#blockquoted-heading)\n",
        encoding="utf-8",
    )

    validate_links(tmp_path, surface)


# FEAT-039: the feature-composition page reaches both surfaces from one report.

_REPOSITORY = Path(__file__).resolve().parents[1]


def _composition_tracked_copy(tmp_path, dirname="repo"):
    import shutil
    import subprocess

    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=_REPOSITORY, capture_output=True, text=True, check=True
    ).stdout
    tracked = [name for name in listing.split("\0") if name]
    copy_root = tmp_path / dirname
    for name in tracked:
        source = _REPOSITORY / name
        if source.is_file():
            (copy_root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, copy_root / name)
    subprocess.run(["git", "init", "-q"], cwd=copy_root, check=True)
    subprocess.run(["git", "add", "-A"], cwd=copy_root, check=True)
    return copy_root


def _composition_build_both(copy_root):
    import os
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": f"{copy_root / 'src'}{os.pathsep}{copy_root}"}
    subprocess.run(
        [sys.executable, "-m", "scripts.docs.build_docs"], cwd=copy_root, env=env, check=True, capture_output=True
    )
    site = (copy_root / "generated" / "site" / "Feature-composition.md").read_text(encoding="utf-8")
    wiki = (copy_root / "generated" / "wiki" / "Feature-composition.md").read_text(encoding="utf-8")
    return site, wiki


def test_feature_composition_site_and_wiki_render_one_report_with_an_identical_evidence_digest(tmp_path):
    """The published path: render the page from a report in a clean copy of
    the tracked files, build both surfaces, and find the same evidence line
    on each. A second fresh copy (the wiki job's checkout) judges the report
    current. A stale or missing report renders every cell unverified; the
    unit tests in tests/test_feature_composition.py cover that page."""
    from scripts import check_feature_composition as fc

    registry = fc.load_registry()
    copy_root = _composition_tracked_copy(tmp_path)
    nodes = {
        t: {"setup": "passed", "call": "passed", "teardown": "passed", "xfail": False}
        for s in registry["scenarios"]
        for t in s["tests"]
    }
    (expected,) = [profile for profile in registry["evidence_profiles"] if profile["id"] == "cpu"]
    profile = {
        **expected,
        "devices": [expected["device"]],
        "torch": "2.13.0",
        "dependencies": list(fc.KNOWN_DEPENDENCIES),
    }
    report = fc.evidence(registry, nodes, profile=profile, root=copy_root)
    page = copy_root / "docs" / "feature-composition.md"
    page.write_text(fc.render(registry, report, root=copy_root), encoding="utf-8")
    site, wiki = _composition_build_both(copy_root)
    line = f"`{report['digest'][:16]}`"
    assert line in site and line in wiki
    assert site.count("**verified**") == wiki.count("**verified**") > 0
    assert fc.staleness(registry, report, root=_composition_tracked_copy(tmp_path, "fresh")) is None


def test_raw_html_images_resolve_from_each_site_page(tmp_path: Path):
    """#472: MkDocs adjusts Markdown image paths for directory URLs but not
    raw-HTML ``src``; the README's banner on the Repository overview page
    (served at /Repository-Overview/) reaches the assets one level up."""
    site = tmp_path / "site"
    render_site(site)
    home = (site / "index.md").read_text(encoding="utf-8")
    overview = (site / "Repository-Overview.md").read_text(encoding="utf-8")
    assert '<img src="assets/nnx-poster.png"' in home
    assert '<img src="../assets/nnx-poster.png"' in overview
    assert (site / "assets" / "nnx-poster.png").is_file()


def test_api_reference_summaries_render_sphinx_roles_as_code():
    from scripts.docs.build_api_reference import _plain_roles

    assert _plain_roles("Result of an :func:`lr_finder` sweep.") == "Result of an `lr_finder` sweep."
    assert _plain_roles("A :class:`~nnx.models.ModelSpec` spec.") == "A `ModelSpec` spec."
    assert _plain_roles("Of :meth:`NNModel.iter_predict <nnx.NNModel.iter_predict>`.") == "Of `NNModel.iter_predict`."
    assert _plain_roles("See :meth:`nnx.NNModel.train`.") == "See `nnx.NNModel.train`."


def test_api_reference_renders_members_from_undocumented_nnx_bases():
    from scripts.docs.build_api_reference import render

    text = render()
    for path in (
        "nnx.abstention.CoverageReport.save",
        "nnx.abstention.CurvePoint.risk",
        "nnx.decisions.Question.digest",
    ):
        assert f"##### `{path}`" in text
    assert "##### `nnx.nn.generative_nn_model.GenerativeNNModel.train`" not in text  # NNModel documents it
    assert "##### `nnx.nn.generative_nn_model.GenerativeNNModel.save_pretrained`" not in text  # nor the Hub mixin's


def test_api_reference_ignores_the_hub_stub_without_huggingface_hub():
    from scripts.docs.build_api_reference import _class_members

    class _HubMixinBase:  # the stub installed without the hub extra
        _optional_stub = True

        def push_to_hub(self, *args, **kwargs): ...

    _HubMixinBase.__module__ = "nnx.nn.nn_model"
    Model = type("Model", (_HubMixinBase,), {"__module__": "nnx.nn.nn_model", "train": lambda self: None})
    assert [name for name, _ in _class_members(Model)] == ["train"]


def test_api_reference_keeps_an_undocumented_mixin_beside_a_documented_base():
    from scripts.docs.build_api_reference import _class_members

    class Documented:
        def fit(self): ...

    class Mixin:
        def save(self): ...

    for cls in (Documented, Mixin):
        cls.__module__ = "nnx.example"
    Model = type("Model", (Documented, Mixin), {"__module__": "nnx.example"})
    assert [name for name, _ in _class_members(Model, frozenset({Documented}))] == ["save"]


def test_the_real_hub_stub_is_marked_for_the_api_reference():
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['huggingface_hub'] = None\n"
        "import nnx.nn.nn_model as m\n"
        "assert m._HubMixinBase.__dict__.get('_optional_stub') is True\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, timeout=120)


def test_repository_docs_validation_reads_prose_after_a_code_span_as_prose(tmp_path: Path):
    source = tmp_path / "README.md"
    source.write_text("Use `x` [a]: foo for this.\n", encoding="utf-8")
    build_docs.validate_repository_sources(tmp_path, [source], {source.resolve()})  # no "invalid link title"


@pytest.mark.parametrize("surface", ["site", "wiki"])
def test_built_link_validation_reads_prose_after_a_code_span_as_prose(tmp_path: Path, surface: str):
    (tmp_path / "Page.md").write_text("Use `x` [a]: foo for this.\n", encoding="utf-8")
    validate_links(tmp_path, surface)  # no "invalid documentation link title"


def test_api_docs_never_inherit_text_from_outside_nnx():
    import torch

    from scripts.docs.build_api_reference import _doc_origin, _documentation

    class Plain(torch.nn.Module):  # no docstring of its own
        def forward(self, x):
            return x

    assert _doc_origin(Plain) == "torch.nn.modules.module"
    assert _documentation(Plain)[0] == "No public description is currently available."
    from nnx.nn.net.feed_fwd_nn import FeedFwdNN

    assert _doc_origin(FeedFwdNN.forward) == "torch.nn.modules.module"  # torch's "Define the computation..."
    assert _documentation(FeedFwdNN.forward)[0] == "No public description is currently available."
    from nnx.paradigms.jepa_objective import JEPAObjective

    assert _doc_origin(JEPAObjective.check_run) is None or _doc_origin(JEPAObjective.check_run).startswith("nnx")
