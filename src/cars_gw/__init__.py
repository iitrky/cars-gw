"""
CARS-GW: Context-Aware adaptive RAT Selection Gateway.

Reference implementation and trace-driven evaluation code accompanying the
paper "Context-Aware Adaptive RAT Selection for Wireless Multi-Connectivity
Gateways: A Bandit-Based Fusion of Delay-Gradient Policies", which builds on
the delay-gradient RAT selection design of Sawabe et al., "Wireless
Multi-connectivity Management with Packet-level Delay Gradient Analysis"
(IEEE CCNC 2025).
"""

from .traffic import RATProfile, generate_trace
from .policies import SharedPolicyGateway
from .gateway import CarsGW, FlowConfig
from .metrics import summarize

__all__ = [
    "RATProfile",
    "generate_trace",
    "SharedPolicyGateway",
    "CarsGW",
    "FlowConfig",
    "summarize",
]

__version__ = "0.1.0"
