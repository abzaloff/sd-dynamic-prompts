import pytest
from dynamicprompts.generators import RandomPromptGenerator
from dynamicprompts.generators.promptgenerator import GeneratorException
from dynamicprompts.parser.config import ParserConfig
from dynamicprompts.wildcards import WildcardManager

from sd_dynamic_prompts.generator_builder import GeneratorBuilder


def make_generator(tmp_path, **kwargs):
    return GeneratorBuilder(WildcardManager(tmp_path), **kwargs).set_seed(42).create_generator()


def test_per_prompt_value(tmp_path):
    generator = make_generator(tmp_path)
    prompts = generator.generate("${x=!!{red|green|blue}}${x}/${x}", 30)
    assert len(prompts) == 30
    assert all(a == b for a, b in (p.split("/") for p in prompts))
    assert len(set(prompts)) > 1


def test_mixed_lifetimes(tmp_path):
    prompts = make_generator(tmp_path).generate(
        "${batch=!{a|b|c}}${image=!!{a|b|c}}${lazy={a|b|c}}"
        "${batch}/${image}/${image}/${lazy}/${lazy}",
        40,
    )
    rows = [p.split("/") for p in prompts]
    assert len({r[0] for r in rows}) == 1
    assert len({r[1] for r in rows}) > 1
    assert all(r[1] == r[2] for r in rows)
    assert any(r[3] != r[4] for r in rows)


def test_wildcard_subsampling_keeps_cache(tmp_path):
    (tmp_path / "colors.txt").write_text("red\ngreen\nblue\n")
    (tmp_path / "echo.txt").write_text("${x}\n")
    prompts = make_generator(tmp_path).generate(
        "${x=!!__colors__}${x}/__echo__/${x}", 30,
    )
    assert all(len(set(p.split("/"))) == 1 for p in prompts)
    assert len(set(prompts)) > 1


def test_assignment_in_wildcard(tmp_path):
    (tmp_path / "pair.txt").write_text("${x=!!{a|b|c}}${x}/${x}\n")
    prompts = make_generator(tmp_path).generate("__pair__", 30)
    assert all(a == b for a, b in (p.split("/") for p in prompts))
    assert len(set(prompts)) > 1


def test_seeds_and_generation_calls(tmp_path):
    generator = make_generator(tmp_path)
    template = "${x=!!{a|b|c}}${x}/${x}"
    seeds = list(range(30))
    first = generator.generate(template, 30, seeds=seeds)
    assert first == generator.generate(template, 30, seeds=seeds)
    assert first == [generator.generate(template, 1, seeds=[s])[0] for s in seeds]
    assert len(set(first)) > 1


def test_existing_syntax_unchanged(tmp_path):
    template = "${x=!{a|b|c}}${x}/{a|b|c}"
    actual = make_generator(tmp_path).generate(template, 20)
    expected = RandomPromptGenerator(seed=42).generate(template, 20)
    assert actual == expected


def test_custom_delimiters(tmp_path):
    config = ParserConfig(wildcard_wrap="%%")
    (tmp_path / "colors.txt").write_text("red\ngreen\nblue\n")
    prompts = make_generator(tmp_path, parser_config=config).generate(
        "${x=!!%%colors%%}${x}/${x}", 30,
    )
    assert all(a == b for a, b in (p.split("/") for p in prompts))
    assert len(set(prompts)) > 1


def test_dependencies_and_preserve_existing(tmp_path):
    (tmp_path / "echo.txt").write_text("${x?=!!unused}${x}\n")
    prompts = make_generator(tmp_path).generate(
        "${x=!!{a|b|c}}${y=!!${x}}${y}/__echo__", 30,
    )
    assert all(a == b and a != "unused" for a, b in (p.split("/") for p in prompts))
    assert len(set(prompts)) > 1


def test_recursive_variable_fails(tmp_path):
    with pytest.raises(RecursionError):
        make_generator(tmp_path).generate("${x=!!${x}}${x}", 1)


def test_freeze_prompt(tmp_path):
    generator = GeneratorBuilder(WildcardManager(tmp_path)).set_freeze_prompt(True).create_generator()
    assert len(set(generator.generate("${x=!!{a|b|c}}${x}/${x}", 20))) == 1


def test_combinatorial_mode_reports_unsupported_syntax(tmp_path):
    generator = GeneratorBuilder(WildcardManager(tmp_path)).set_is_combinatorial().create_generator()
    with pytest.raises(GeneratorException, match="require random generation"):
        generator.generate("${x=!!{a|b|c}}${x}/${x}", 10)


@pytest.mark.parametrize("sampler", ["", "~", "@"])
def test_combinatorial_mode_rejects_nested_samplers(tmp_path, sampler):
    (tmp_path / "pair.txt").write_text("${x=!!{a|b|c}}${x}/${x}\n")
    generator = GeneratorBuilder(WildcardManager(tmp_path)).set_is_combinatorial().create_generator()
    with pytest.raises(GeneratorException, match="require random generation"):
        generator.generate(f"__{sampler}pair__ {{1|2|3}}", 3)


@pytest.mark.parametrize(
    "references",
    ["${x}/${x}", "{${x}/|${x}/2}", "__echo__/", "{${x}/|__echo__/}"],
)
def test_cyclical_value_advances_every_prompt(tmp_path, references):
    (tmp_path / "echo.txt").write_text("${x}\n")
    prompts = make_generator(tmp_path).generate(
        "${x=!!{@a|b|c}}" + references, 12, seeds=list(range(12)),
    )
    assert [p.split("/")[0] for p in prompts] == ["a", "b", "c"] * 4


def test_value_uses_definitions_visible_at_first_use(tmp_path):
    (tmp_path / "echo.txt").write_text("${x}\n")
    prompts = make_generator(tmp_path).generate(
        "${x=!!${y:none}}{1/__echo(y=one)__|2/__echo(y=two)__}", 30,
    )
    assert set(prompts) == {"1/one", "2/two"}


@pytest.mark.parametrize("value", ["!! {a|b}", "!!  a", "!!{a|b}"])
def test_whitespace_after_marker_is_ignored(tmp_path, value):
    prompts = make_generator(tmp_path).generate(f"${{x={value}}}<${{x}}>", 20)
    assert set(prompts) <= {"<a>", "<b>"}
