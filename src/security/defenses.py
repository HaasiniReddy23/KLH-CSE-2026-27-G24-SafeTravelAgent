"""Switches for the detection and trust layers, used by the red-team evaluation to
measure what each layer is worth. In normal use everything is ON.

The structural protections (allow-list, argument schema, permissions, ownership checks
and the user's own confirmation) have no switch: they are never turned off."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Defenses:
    screen_input: bool = True  # rule checks on the user's message
    quarantine_chunks: bool = True  # rule checks on retrieved document chunks
    output_check: bool = True  # leak and link checks on the answer
    trusted_input: bool = True  # gateway: hotel and booking IDs must come from a trusted source
