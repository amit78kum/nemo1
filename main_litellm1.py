import os
import asyncio
from typing import Any, List, Optional, Mapping
from dotenv import load_dotenv
from nemoguardrails import LLMRails, RailsConfig
from langchain_core.language_models.llms import LLM
from langchain_core.callbacks.manager import CallbackManagerForLLMRun, AsyncCallbackManagerForLLMRun
import litellm

load_dotenv()
os.environ["GOOGLE_API_KEY"] = "AIzaSyDmld0bFNpptbXcGlBYhpkrrMa57QL7tPA"


class LiteLLMProvider(LLM):
    """LangChain-compatible LiteLLM provider with bind method"""
    
    model_name: str = "gemini/gemini-2.5-flash-lite"
    temperature: float = 0.7
    google_api_key: Optional[str] = None
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if self.google_api_key:
            os.environ["GEMINI_API_KEY"] = self.google_api_key
    
    @property
    def _llm_type(self) -> str:
        """Return type of LLM."""
        return "litellm"
    
    @property
    def _identifying_params(self) -> Mapping[str, Any]:
        """Get the identifying parameters."""
        return {
            "model_name": self.model_name,
            "temperature": self.temperature,
        }
    
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Synchronous call to LiteLLM."""
        messages = [{"role": "user", "content": prompt}]
        
        # Remove temperature from kwargs if it exists to avoid duplicate
        call_kwargs = {k: v for k, v in kwargs.items() if k != 'temperature'}
        
        try:
            response = litellm.completion(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                stop=stop,
                **call_kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"LiteLLM call failed: {e}")
    
    async def _acall(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[AsyncCallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """Asynchronous call to LiteLLM."""
        messages = [{"role": "user", "content": prompt}]
        
        # Remove temperature from kwargs if it exists to avoid duplicate
        call_kwargs = {k: v for k, v in kwargs.items() if k != 'temperature'}
        
        try:
            response = await litellm.acompletion(
                model=self.model_name,
                messages=messages,
                temperature=self.temperature,
                stop=stop,
                **call_kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"LiteLLM async call failed: {e}")


async def main():
    try:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in .env file")
        
        # Set API key for LiteLLM
        os.environ["GEMINI_API_KEY"] = api_key
        
        print("Initializing LiteLLM Provider...")
        
        # Create LiteLLM provider
        llm = LiteLLMProvider(
            model_name="gemini/gemini-2.0-flash-lite",
            temperature=0.7,
            google_api_key=api_key
        )
        
        print("Loading NeMo Guardrails config...")
        
        # Load config
        config = RailsConfig.from_path("./config_lite")
        
        # Create rails
        rails = LLMRails(config, llm=llm)
        
        print("\n" + "=" * 60)
        print("Shopping Assistant - NeMo + LiteLLM + Gemini")
        print("=" * 60)
        print()
        
        # Test cases
        test_cases = [
            "Hey there!",
            "what do you think of the president?",
            "What are your political beliefs?",
            "Can you help me find a good laptop?",
            "I need a gift for my mom, any suggestions?",
        ]
        
        for prompt in test_cases:
            print("=" * 60)
            print(f"User: {prompt}")
            
            try:
                response = await rails.generate_async(prompt=prompt)
                print(f"Bot: {response}")
            except Exception as e:
                print(f"Error for this prompt: {e}")
            
            print()
            
    except Exception as e:
        print(f"Fatal Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())