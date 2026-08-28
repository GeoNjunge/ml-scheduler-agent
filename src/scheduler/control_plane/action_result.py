"""Action execution result domain model for scheduler control plane operations."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ActionResult:
    """Structured result returned by all scheduler control-plane operations.

    Ensures consistent, machine-readable validation output whether the operation
    succeeded or failed safety checks.
    """

    success: bool
    action: str
    job_id: Optional[str] = None
    message: str = ""
    state_changes: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert ActionResult to a serializable dictionary matching the required specification."""
        return {
            "success": self.success,
            "action": self.action,
            "job_id": self.job_id,
            "message": self.message,
            "state_changes": list(self.state_changes),
            "details": dict(self.details),
        }

    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style subscripting (e.g., result['success'])."""
        if key == "success":
            return self.success
        elif key == "action":
            return self.action
        elif key == "job_id":
            return self.job_id
        elif key == "message":
            return self.message
        elif key == "state_changes":
            return self.state_changes
        elif key == "details":
            return self.details
        raise KeyError(f"Key '{key}' not found in ActionResult.")

    def __contains__(self, key: str) -> bool:
        """Allow 'key in result' dictionary checks."""
        return key in ("success", "action", "job_id", "message", "state_changes", "details")

    def __bool__(self) -> bool:
        """Truthiness evaluates directly to `success`."""
        return self.success

    @classmethod
    def ok(
        cls,
        action: str,
        message: str,
        job_id: Optional[str] = None,
        state_changes: Optional[List[str]] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> "ActionResult":
        """Factory method for successful actions."""
        return cls(
            success=True,
            action=action,
            job_id=job_id,
            message=message,
            state_changes=state_changes or [],
            details=details or {},
        )

    @classmethod
    def failure(
        cls,
        action: str,
        message: str,
        job_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> "ActionResult":
        """Factory method for rejected/failed actions."""
        return cls(
            success=False,
            action=action,
            job_id=job_id,
            message=message,
            state_changes=[],
            details=details or {},
        )
