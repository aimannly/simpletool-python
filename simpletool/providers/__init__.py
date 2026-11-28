"""
Provider-independent AI integration layer for SimpleTool.

Importing this package does not require any optional provider SDK to be installed.
Individual provider adapters can be imported explicitly from their submodules:
    - simpletool.providers.openai.OpenAIProvider
    - simpletool.providers.anthropic.AnthropicProvider
    - simpletool.providers.gemini.GeminiProvider
    - simpletool.providers.ollama.OllamaProvider
"""
from simpletool.providers.base import BaseChatProvider, ChatProvider
from simpletool.providers.dispatcher import ToolCallDispatcher, ToolExecutionResult
from simpletool.providers.errors import (
    ProviderAPIError,
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderConnectionError,
    ProviderDependencyError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ToolCallDispatchError,
    UnsupportedProviderFeatureError,
)
from simpletool.providers.models import (
    ChatMessage,
    ChatRequest,
    ChatResponse,
    ChatRole,
    FinishReason,
    TokenUsage,
    ToolCall,
    ToolChoice,
    ToolDefinition,
    parse_tool_arguments,
)
from simpletool.providers.schemas import create_tool_definitions


__all__ = [
    "ChatProvider",
    "BaseChatProvider",
    "ChatRole",
    "ToolChoice",
    "FinishReason",
    "ChatMessage",
    "ChatRequest",
    "ChatResponse",
    "TokenUsage",
    "ToolCall",
    "ToolDefinition",
    "parse_tool_arguments",
    "create_tool_definitions",
    "ToolCallDispatcher",
    "ToolExecutionResult",
    "ProviderError",
    "ProviderDependencyError",
    "ProviderConfigurationError",
    "ProviderAuthenticationError",
    "ProviderRateLimitError",
    "ProviderConnectionError",
    "ProviderAPIError",
    "ProviderResponseError",
    "UnsupportedProviderFeatureError",
    "ToolCallDispatchError",
]
