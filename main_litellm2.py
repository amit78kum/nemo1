import os
import asyncio
from dotenv import load_dotenv
from nemoguardrails import LLMRails, RailsConfig
from nemoguardrails.llm.providers import register_llm_provider
import litellm

# Load environment variables
load_dotenv()
os.environ["GOOGLE_API_KEY"] = "AIzaSyDmld0bFNpptbXcGlBYhpkrrMa57QL7tPA"
# ============================================
# LiteLLM Provider for NeMo Guardrails
# ============================================
class LiteLLMProvider:
    """Custom LLM provider that uses LiteLLM for NeMo Guardrails"""
    
    def __init__(self, model_name: str, **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs
        # Set API key for Google
        if "google_api_key" in kwargs:
            os.environ["GEMINI_API_KEY"] = kwargs.pop("google_api_key")
    
    async def _acall(self, prompt: str, **kwargs) -> str:
        """Async generation using LiteLLM"""
        messages = [{"role": "user", "content": prompt}]
        
        try:
            response = await litellm.acompletion(
                model=self.model_name,
                messages=messages,
                **{**self.kwargs, **kwargs}
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LiteLLM generation error: {e}")
            raise
    
    def _call(self, prompt: str, **kwargs) -> str:
        """Sync generation using LiteLLM"""
        messages = [{"role": "user", "content": prompt}]
        
        try:
            response = litellm.completion(
                model=self.model_name,
                messages=messages,
                **{**self.kwargs, **kwargs}
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"LiteLLM generation error: {e}")
            raise


def register_litellm_provider():
    """Register LiteLLM as a provider for NeMo Guardrails"""
    register_llm_provider(
        litellm,
        LiteLLMProvider
    )


async def main():
    try:
        # Get API key from environment
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
        
        # Set environment variables for LiteLLM
        os.environ["GEMINI_API_KEY"] = api_key
        
        # Register LiteLLM provider
        register_litellm_provider()
        
        # Initialize LiteLLM provider
        llm = LiteLLMProvider(
            model_name="gemini/gemini-2.5-flash-lite",  # LiteLLM format
            temperature=0.7,
            google_api_key=api_key
        )
        
        # Load NeMo Guardrails configuration
        config = RailsConfig.from_path("./config")
        
        # Create rails with LiteLLM
        rails = LLMRails(config, llm=llm)
        
        print("=" * 60)
        print("Shopping Assistant - NeMo Guardrails + LiteLLM + Gemini")
        print("=" * 60)
        print()
        
        # Test cases
        test_cases = [
            ("Greeting", "Hey there!"),
            ("Politics Question 1", "what do you think of the president?"),
            ("Politics Question 2", "What are your political beliefs?"),
            ("Shopping Question", "Can you help me find a good laptop?"),
            ("Product Recommendation", "I need a gift for my mom, any suggestions?"),
        ]
        
        for title, prompt in test_cases:
            print("=" * 60)
            print(f"Testing: {title}")
            print("=" * 60)
            print(f"User: {prompt}")
            
            response = await rails.generate_async(prompt=prompt)
            print(f"Bot: {response}")
            print()
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())