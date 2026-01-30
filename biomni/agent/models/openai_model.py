import abc
import json
import logging
from typing import Dict, List, Optional, Any, Union

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.schema import SystemMessage, HumanMessage

from json_repair import repair_json

logger = logging.getLogger(__name__)


class OpenAIModel(abc.ABC):
    """LangChain-based OpenAI model adapter with structured output support."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: str = "gpt-4o",
        max_tokens: int = 4096,
        temperature: float = 0.7,
        timeout: int = 60,
    ):
        """
        Initialize the LCEL ChatOpenAI model adapter.

        Args:
            api_key: OpenAI API key
            model_name: Name of the model (e.g., gpt-4o)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            timeout: Request timeout (seconds)
        """

        self.model_name = model_name
        self.temperature = temperature
        self.timeout = timeout

        # ------- LangChain LLM -------
        self.llm = ChatOpenAI(
            api_key=api_key,
            model=model_name,
            temperature=temperature,
            timeout=timeout,
        )

        # ------- LangChain Embeddings -------
        self.embed_model = OpenAIEmbeddings(api_key=api_key)

        logger.info(f"OpenAIModel initialized (LangChain-only): {model_name}")

    # ------------------------------------------------------------------
    # 1. Basic text generation
    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs,
    ) -> str:

        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))

        try:
            response = self.llm.invoke(
                messages,
                temperature=temperature or self.temperature,
                max_tokens=max_tokens or self.max_tokens,
                **kwargs,
            )
            return response.content
        except Exception as e:
            logger.error(f"ChatOpenAI generation error: {e}")
            raise

    # ------------------------------------------------------------------
    # 2. JSON generation using LangChain structured_output
    # ------------------------------------------------------------------
    def generate_json(
        self,
        prompt: str,
        schema: Dict[str, Any],
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        default: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:

        try:
            structured_llm = self.llm.with_structured_output(schema)

            messages = []
            if system_prompt:
                messages.append(SystemMessage(content=system_prompt))
            messages.append(HumanMessage(content=prompt))

            result = structured_llm.invoke(
                messages,
                temperature=temperature or self.temperature,
                **kwargs,
            )
            return result

        except Exception as e:
            logger.error(f"Structured JSON generation failed: {e}")
            if default is not None:
                logger.warning("Returning default structured output.")
                return default
            raise

    # ------------------------------------------------------------------
    # 3. Embedding generation
    # ------------------------------------------------------------------
    def embed(self, text: Union[str, List[str]]) -> Union[List[float], List[List[float]]]:
        try:
            return self.embed_model.embed_query(text) if isinstance(text, str) else self.embed_model.embed_documents(text)
        except Exception as e:
            logger.error(f"Embedding error: {e}")
            raise

    # ------------------------------------------------------------------
    # 4. Factory method
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "OpenAIModel":
        return cls(
            api_key=config.get("api_key"),
            model_name=config.get("model_name", "gpt-4o"),
            max_tokens=config.get("max_tokens", 4096),
            temperature=config.get("temperature", 0.7),
            timeout=config.get("timeout", 60),
        )