# -*- coding: utf-8 -*-

from transformers import AutoConfig, AutoModel, AutoModelForCausalLM

from .configuration_oscillatory_delta_net import OscillatoryDeltaNetConfig
from .modeling_oscillatory_delta_net import OscillatoryDeltaNetForCausalLM, OscillatoryDeltaNetModel
from .oscillatory_delta_net import OscillatoryDeltaNet

AutoConfig.register(OscillatoryDeltaNetConfig.model_type, OscillatoryDeltaNetConfig, exist_ok=True)
AutoModel.register(OscillatoryDeltaNetConfig, OscillatoryDeltaNetModel, exist_ok=True)
AutoModelForCausalLM.register(OscillatoryDeltaNetConfig, OscillatoryDeltaNetForCausalLM, exist_ok=True)

__all__ = [
    'OscillatoryDeltaNet',
    'OscillatoryDeltaNetConfig',
    'OscillatoryDeltaNetForCausalLM',
    'OscillatoryDeltaNetModel',
]
