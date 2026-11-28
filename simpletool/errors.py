"""
Custom error classes for SimpleTool framework.
"""


class SimpleToolError(Exception):
    """
    Base exception for SimpleTool framework.

    Provides a standardized way to handle tool-related errors.
    """

    def __init__(self, message: str, code: int = 500, details: dict | None = None):
        """
        Initialize a SimpleToolError.

        Args:
            message (str): A human-readable error description
            code (int, optional): Error code. Defaults to 500 (Internal Server Error)
            details (dict, optional): Additional error details
        """
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}


class ValidationError(SimpleToolError):
    """
    Raised when input validation fails.
    """

    def __init__(self, field: str, reason: str):
        """
        Initialize a ValidationError.

        Args:
            field (str): The field that failed validation
            reason (str): Reason for validation failure
        """
        super().__init__(
            f"Validation failed for field '{field}': {reason}",
            code=400,  # Bad Request
            details={
                "field": field,
                "reason": reason
            }
        )


class ToolNotFoundError(SimpleToolError):
    """
    Raised when a requested tool name is not found in a ToolRegistry.
    """

    def __init__(self, tool_name: str):
        self.tool_name = tool_name
        super().__init__(
            f"Tool '{tool_name}' is not registered",
            code=404,
            details={"tool_name": tool_name},
        )


class DuplicateToolError(SimpleToolError):
    """
    Raised when attempting to register a tool name that already exists without replace=True.
    """

    def __init__(self, tool_name: str):
        self.tool_name = tool_name
        super().__init__(
            f"Tool '{tool_name}' is already registered",
            code=409,
            details={"tool_name": tool_name},
        )


class ToolLifecycleError(SimpleToolError):
    """
    Raised when an invalid tool lifecycle state transition or operation is attempted.
    """

    def __init__(self, message: str, state: str | None = None, details: dict | None = None):
        merged_details = dict(details) if details else {}
        if state is not None:
            merged_details.setdefault("state", state)
        super().__init__(message, code=409, details=merged_details)
