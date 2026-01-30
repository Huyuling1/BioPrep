"""
Biomni Configuration Management

Simple configuration class for centralizing common settings.
Maintains full backward compatibility with existing code.
"""

import os
from dataclasses import dataclass, field
from typing import Optional, Literal, Dict
from dotenv import load_dotenv

# Auto-load .env file if present
if os.path.exists(".env"):
    load_dotenv(".env", override=False)


AgentType = Literal["planner", "executor", "evaluator", "reflector"]


@dataclass
class LLMConfig:
    """Configuration for a single LLM endpoint.
    
    Each agent (planner, executor, evaluator, reflector) can have its own LLM config.
    """
    model: str = "gpt-4o-mini"
    temperature: float = 0.7
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    source: Optional[str] = None  # "OpenAI", "AzureOpenAI", "Anthropic", "Ollama", "Gemini", "Bedrock", "Groq", "Custom"
    http_verify: bool = True  # SSL certificate verification
    stop_sequences: Optional[list] = None
    
    def to_kwargs(self) -> dict:
        """Convert to kwargs for get_llm()."""
        kwargs = {
            "model": self.model,
            "temperature": self.temperature,
        }
        if self.source:
            kwargs["source"] = self.source
        if self.base_url:
            kwargs["base_url"] = self.base_url
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if not self.http_verify:
            kwargs["http_client"] = False
        if self.stop_sequences:
            kwargs["stop_sequences"] = self.stop_sequences
        return kwargs


@dataclass
class BiomniConfig:
    """Central configuration for Biomni agent.

    All settings are optional and have sensible defaults.
    API keys are read from environment variables for security.

    Usage:
        # Create config with defaults
        config = BiomniConfig()

        # Override specific settings
        config = BiomniConfig(llm="gpt-4", timeout_seconds=1200)

        # Modify after creation
        config.path = "./custom_data"
        
        # Get agent-specific LLM config
        planner_llm_cfg = config.get_agent_llm_config("planner")
        
    Environment Variables (Global defaults):
        BIOMNI_LLM: Default LLM model name
        BIOMNI_LLM_SOURCE / BIOMNI_SOURCE: Default LLM source provider
        BIOMNI_API_KEY: Default API key
        BIOMNI_BASE_URL: Default base URL
        BIOMNI_TEMPERATURE: Default temperature
        BIOMNI_HTTP_VERIFY: Default SSL verification (true/false)
        
    Per-Agent Environment Variables:
        BIOMNI_PLANNER_LLM, BIOMNI_PLANNER_API_KEY, BIOMNI_PLANNER_BASE_URL, BIOMNI_PLANNER_SOURCE, etc.
        BIOMNI_EXECUTOR_LLM, BIOMNI_EXECUTOR_API_KEY, BIOMNI_EXECUTOR_BASE_URL, BIOMNI_EXECUTOR_SOURCE, etc.
        BIOMNI_EVALUATOR_LLM, BIOMNI_EVALUATOR_API_KEY, BIOMNI_EVALUATOR_BASE_URL, BIOMNI_EVALUATOR_SOURCE, etc.
        BIOMNI_REFLECTOR_LLM, BIOMNI_REFLECTOR_API_KEY, BIOMNI_REFLECTOR_BASE_URL, BIOMNI_REFLECTOR_SOURCE, etc.
    """

    # Data and execution settings
    path: str = "./data"
    timeout_seconds: int = 600

    # Default LLM settings (used when agent-specific not configured)
    llm: str = "gpt-4o-mini"
    llm_model: Optional[str] = None  # Alias for llm, for backward compatibility
    temperature: float = 0.7

    # Tool settings
    use_tool_retriever: bool = True

    # Data licensing settings
    commercial_mode: bool = False

    # Default LLM connection settings
    base_url: Optional[str] = None
    api_key: Optional[str] = None
    source: Optional[str] = None
    http_verify: bool = True

    def __post_init__(self):
        """Load any environment variable overrides if they exist."""
        # ===== Default LLM Model =====
        if os.getenv("BIOMNI_LLM"):
            self.llm = os.getenv("BIOMNI_LLM")
        elif os.getenv("BIOMNI_LLM_MODEL"):
            self.llm = os.getenv("BIOMNI_LLM_MODEL")
        
        # Sync llm_model with llm
        if self.llm_model is None:
            self.llm_model = self.llm
        
        # ===== Default LLM Source =====
        if os.getenv("BIOMNI_LLM_SOURCE"):
            self.source = os.getenv("BIOMNI_LLM_SOURCE")
        elif os.getenv("BIOMNI_SOURCE"):
            self.source = os.getenv("BIOMNI_SOURCE")
        elif os.getenv("LLM_SOURCE"):
            self.source = os.getenv("LLM_SOURCE")
        
        # ===== Default API Key (priority order) =====
        if os.getenv("BIOMNI_API_KEY"):
            self.api_key = os.getenv("BIOMNI_API_KEY")
        elif os.getenv("BIOMNI_CUSTOM_API_KEY"):
            self.api_key = os.getenv("BIOMNI_CUSTOM_API_KEY")
        elif os.getenv("OPENAI_API_KEY"):
            self.api_key = os.getenv("OPENAI_API_KEY")
        
        # ===== Default Base URL =====
        if os.getenv("BIOMNI_BASE_URL"):
            self.base_url = os.getenv("BIOMNI_BASE_URL")
        elif os.getenv("BIOMNI_CUSTOM_BASE_URL"):
            self.base_url = os.getenv("BIOMNI_CUSTOM_BASE_URL")
        elif os.getenv("OPENAI_BASE_URL"):
            self.base_url = os.getenv("OPENAI_BASE_URL")
        elif os.getenv("OPENAI_API_BASE"):
            self.base_url = os.getenv("OPENAI_API_BASE")
        
        # ===== Default Temperature =====
        if os.getenv("BIOMNI_TEMPERATURE"):
            self.temperature = float(os.getenv("BIOMNI_TEMPERATURE"))
        
        # ===== HTTP Verify (SSL) =====
        if os.getenv("BIOMNI_HTTP_VERIFY"):
            self.http_verify = os.getenv("BIOMNI_HTTP_VERIFY").lower() in ("true", "1", "yes")
        
        # ===== Other settings =====
        if os.getenv("BIOMNI_PATH") or os.getenv("BIOMNI_DATA_PATH"):
            self.path = os.getenv("BIOMNI_PATH") or os.getenv("BIOMNI_DATA_PATH")
        if os.getenv("BIOMNI_TIMEOUT_SECONDS"):
            self.timeout_seconds = int(os.getenv("BIOMNI_TIMEOUT_SECONDS"))
        if os.getenv("BIOMNI_USE_TOOL_RETRIEVER"):
            self.use_tool_retriever = os.getenv("BIOMNI_USE_TOOL_RETRIEVER").lower() == "true"
        if os.getenv("BIOMNI_COMMERCIAL_MODE"):
            self.commercial_mode = os.getenv("BIOMNI_COMMERCIAL_MODE").lower() == "true"
        
        # ===== Initialize per-agent config cache =====
        self._agent_configs: Dict[str, LLMConfig] = {}
    
    def _get_agent_env_config(self, agent: str) -> LLMConfig:
        """Load LLM config for a specific agent from environment variables."""
        prefix = f"BIOMNI_{agent.upper()}"
        
        # Check each field, fallback to default
        model = os.getenv(f"{prefix}_LLM") or os.getenv(f"{prefix}_MODEL") or self.llm
        
        temp_str = os.getenv(f"{prefix}_TEMPERATURE")
        temperature = float(temp_str) if temp_str else self.temperature
        
        base_url = os.getenv(f"{prefix}_BASE_URL") or self.base_url
        api_key = os.getenv(f"{prefix}_API_KEY") or self.api_key
        source = os.getenv(f"{prefix}_SOURCE") or self.source
        
        verify_str = os.getenv(f"{prefix}_HTTP_VERIFY")
        http_verify = verify_str.lower() in ("true", "1", "yes") if verify_str else self.http_verify
        
        return LLMConfig(
            model=model,
            temperature=temperature,
            base_url=base_url,
            api_key=api_key,
            source=source,
            http_verify=http_verify,
        )
    
    def get_agent_llm_config(self, agent: AgentType) -> LLMConfig:
        """Get LLM configuration for a specific agent.
        
        Args:
            agent: One of "planner", "executor", "evaluator", "reflector"
            
        Returns:
            LLMConfig for the agent (from env vars or defaults)
        """
        if agent not in self._agent_configs:
            self._agent_configs[agent] = self._get_agent_env_config(agent)
        return self._agent_configs[agent]
    
    def set_agent_llm_config(self, agent: AgentType, config: LLMConfig):
        """Set LLM configuration for a specific agent programmatically."""
        self._agent_configs[agent] = config

    def to_dict(self) -> dict:
        """Convert config to dictionary for easy access."""
        result = {
            "path": self.path,
            "timeout_seconds": self.timeout_seconds,
            "llm": self.llm,
            "llm_model": self.llm_model,
            "temperature": self.temperature,
            "use_tool_retriever": self.use_tool_retriever,
            "commercial_mode": self.commercial_mode,
            "base_url": self.base_url,
            "api_key": "***" if self.api_key else None,
            "source": self.source,
            "http_verify": self.http_verify,
        }
        return result
    
    def get_llm_kwargs(self, agent: Optional[AgentType] = None) -> dict:
        """Get LLM initialization kwargs from config.
        
        Args:
            agent: Optional agent type. If specified, returns agent-specific config.
        """
        if agent:
            return self.get_agent_llm_config(agent).to_kwargs()
        
        kwargs = {
            "model": self.llm,
            "temperature": self.temperature,
        }
        if self.source:
            kwargs["source"] = self.source
        if self.base_url:
            kwargs["base_url"] = self.base_url
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if not self.http_verify:
            kwargs["http_client"] = False
        return kwargs


# Global default config instance
default_config = BiomniConfig()
