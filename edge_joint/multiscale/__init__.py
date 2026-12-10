"""Experimental multiscale simulation support; does not replace exact event physics."""
from .fluid import FluidNetwork, FluidState, OperationGraph, check_conservation
from .protocol import MacroRollout, ProbeMeasurement, ValidationError

__all__ = ['FluidNetwork', 'FluidState', 'OperationGraph', 'check_conservation',
           'MacroRollout', 'ProbeMeasurement', 'ValidationError',
           'NativeSparseFluid','SparseObservation','DispatchEvidence','native_dispatch_evidence']

from .native_sparse import NativeSparseFluid, SparseObservation
from .dispatch_measurement import DispatchEvidence, native_dispatch_evidence
