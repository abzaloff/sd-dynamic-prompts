"""Per-prompt variable evaluation for the dynamicprompts 0.31 sampler API."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace

from dynamicprompts.commands import Command, LiteralCommand, SequenceCommand
from dynamicprompts.generators import RandomPromptGenerator
from dynamicprompts.generators.promptgenerator import GeneratorException
from dynamicprompts.sampling_context import SamplingContext


@dataclass(frozen=True, eq=False)
class _PromptValue(Command):
    value: Command
    sampling_method = None


def _per_prompt_value(assignment):
    # The upstream parser consumes the first ! as the immediate flag; the
    # second is the first literal in the parsed value. Work on commands so
    # nested variants, comments and custom delimiters keep their usual syntax.
    if not assignment.immediate:
        return None
    value = assignment.value
    tokens = list(value.tokens) if isinstance(value, SequenceCommand) else [value]
    if not tokens or not isinstance(tokens[0], LiteralCommand):
        return None
    if not tokens[0].literal.startswith("!"):
        return None
    # Like the parser does after a single !, ignore whitespace after the marker.
    tokens[0] = replace(tokens[0], literal=tokens[0].literal[1:].lstrip())
    if isinstance(value, SequenceCommand):
        return replace(value, tokens=tokens)
    return tokens[0]


@dataclass(frozen=True)
class PromptVariableContext(SamplingContext):
    # Values sampled for the current prompt; cleared at each prompt boundary.
    _prompt_values: dict = field(default_factory=dict)
    # Generators outlive prompts, so that cyclical values keep advancing.
    _prompt_generators: dict = field(default_factory=dict)
    # Subcontexts may switch sampling method, so the root decides on support.
    _prompt_values_supported: bool = False

    def process_variable_assignment(self, command):
        if not command.overwrite and command.name in self.variables:
            return self.variables[command.name]
        value = _per_prompt_value(command)
        if value is not None:
            if not self._prompt_values_supported:
                raise GeneratorException(
                    "Per-prompt variables (!!) require random generation",
                )
            return _PromptValue(value)
        return super().process_variable_assignment(command)

    def generator_from_command(self, command):
        if isinstance(command, _PromptValue):
            return self._sample_prompt_value(command)
        return super().generator_from_command(command)

    def _sample_prompt_value(self, command):
        while True:
            if command not in self._prompt_values:
                self._prompt_values[command] = next(self._get_prompt_generator(command))
            yield self._prompt_values[command]

    def _get_prompt_generator(self, command):
        # References can be rebuilt for every prompt (e.g. inside variants), so
        # they share a generator. The value may itself refer to variables, so
        # only share between references that see the same definitions.
        generators = self._prompt_generators.setdefault(command, [])
        scope = (self.default_sampling_method, self.variables)
        for known_scope, generator in generators:
            if known_scope == scope:
                return generator
        generator = self.generator_from_command(command.value)
        generators.append((scope, generator))
        return generator


def enable_prompt_variables(generator):
    """Install an isolated context without modifying the dependency globally."""
    context = generator._context
    generator._context = PromptVariableContext(
        **{f.name: getattr(context, f.name) for f in fields(SamplingContext)},
    )
    return generator


@dataclass(frozen=True)
class _RootPromptContext(PromptVariableContext):
    def sample_prompts(self, prompt, num_prompts=None):
        # Only the outer iterator defines a prompt boundary. Wildcard contents
        # and paths also call sample_prompts and must retain the same cache.
        nested_context = PromptVariableContext(
            **{f.name: getattr(self, f.name) for f in fields(PromptVariableContext)},
        )
        # Each generate call gets its own caches, shared by its subcontexts.
        nested_context = replace(
            nested_context,
            _prompt_values={},
            _prompt_generators={},
            _prompt_values_supported=True,
        )
        results = iter(nested_context.sample_prompts(prompt, num_prompts))
        while True:
            nested_context._prompt_values.clear()
            try:
                result = next(results)
            except StopIteration:
                return
            yield result


class PerPromptRandomGenerator(RandomPromptGenerator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._context = _RootPromptContext(
            **{f.name: getattr(self._context, f.name) for f in fields(SamplingContext)},
        )
