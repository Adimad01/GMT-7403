"""CoT, ToT and GoT with the pinned few-shot demonstrations in front.

Each is its zero-shot parent with one change: the same three worked examples
the `few_shot` strategy shows (same manifest, same text) are placed after the
task header, in every call that carries the header. Reasoning prompts, branch
angles, thought facets, seeds and answer parsing are inherited unchanged, so
`cot` vs `few_shot_cot` isolates the effect of the demonstrations.
"""
from __future__ import annotations

from .base import register
from .cot import ChainOfThought
from .got import GraphOfThought
from .tot import TreeOfThought


@register
class FewShotCoT(ChainOfThought):
    name = "few_shot_cot"
    description = "Pinned demonstrations, then a single linear reasoning chain."
    demo_source = "train"


@register
class FewShotToT(TreeOfThought):
    name = "few_shot_tot"
    description = "Pinned demonstrations, then three branches and an adjudication."
    demo_source = "train"


@register
class FewShotGoT(GraphOfThought):
    name = "few_shot_got"
    description = "Pinned demonstrations, then cross-linked thoughts and a synthesis."
    demo_source = "train"
