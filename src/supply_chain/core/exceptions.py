"""Errors this package raises on purpose.

Catching ``SupplyChainError`` catches expected problems (bad file, bad data) while real bugs
such as ``KeyError`` still crash loudly.
"""


class SupplyChainError(Exception):
    """Base class for every expected error."""


class DataError(SupplyChainError):
    """Something is wrong with input data."""


class DataFileError(DataError):
    """A file is missing, unreadable or an unsupported type."""


class DataContractError(DataError):
    """The file was readable, but its contents break the rules in ``data/contracts.py``."""


class NoPlanError(SupplyChainError):
    """No set of orders can satisfy all the limits."""


class UnknownProductError(SupplyChainError):
    """Someone asked for a product we do not plan for."""
