"""Curiosity-driven exploration package."""

__version__ = "1.0.0"
__author__ = "AI Assistant"
__description__ = "A modern implementation of curiosity-driven exploration in reinforcement learning"

from .agents import CuriosityQLearningAgent, CuriosityPPOAgent, BaseAgent
from .curiosity_models import CuriosityModel, ICMCuriosityModel

__all__ = [
    "CuriosityQLearningAgent",
    "CuriosityPPOAgent", 
    "BaseAgent",
    "CuriosityModel",
    "ICMCuriosityModel"
]
