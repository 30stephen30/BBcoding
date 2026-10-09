"""Compatibility imports for the active supervisor and legacy actor prompts."""

from mokioclaw.prompts.stage2 import ACTOR_PROMPT
from mokioclaw.prompts.stage3 import FINAL_PROMPT, PLANNER_PROMPT, VERIFIER_PROMPT

__all__ = ["ACTOR_PROMPT", "FINAL_PROMPT", "PLANNER_PROMPT", "VERIFIER_PROMPT"]
