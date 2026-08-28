"""Exceptions for ML workload scheduler domain."""


class SchedulerException(Exception):
    """Base exception for all scheduler errors."""
    pass


class JobNotFoundError(SchedulerException):
    """Raised when a requested job does not exist."""
    pass


class ResourceNotFoundError(SchedulerException):
    """Raised when a requested compute resource does not exist."""
    pass


class InvalidStateTransitionError(SchedulerException):
    """Raised when a job or resource undergoes an illegal state transition."""
    pass


class ResourceCapacityError(SchedulerException):
    """Raised when a compute resource lacks capacity for a job."""
    pass


class ResourceUnavailableError(SchedulerException):
    """Raised when a compute resource is not in a state to accept jobs."""
    pass


class ValidationError(SchedulerException):
    """Raised when domain constraints or input validations fail."""
    pass
