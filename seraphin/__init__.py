"""Seraphin: Qwen-style looped dense base LM (pretrain + public spec)."""

from seraphin.model.configuration_seraphin import SeraphinConfig
from seraphin.model.modeling_seraphin import SeraphinForCausalLM

__all__ = ["SeraphinConfig", "SeraphinForCausalLM"]
__version__ = "0.1.0"
