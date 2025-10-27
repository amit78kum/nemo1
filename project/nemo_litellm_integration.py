"""
Custom NeMo Guardrails Integration with LiteLLM for Gemini 2.5 Flash Lite
This creates a custom guardrail that uses NeMo Guardrails with LiteLLM and Gemini
"""

import os
import asyncio
from typing import Dict, Any, Optional, List
from litellm.integrations.custom_guardrail import CustomGuardrail
from nemoguardrails import RailsConfig, LLMRails
from nemoguardrails.llm.providers import register_llm_provider
import litellm

os.environ["GOOGLE_API_KEY"] = "AIzaSyDmld0bFNpptbXcGlBYhpkrrMa57QL7tPA"
# ============================================
# Step 1: Create LiteLLM Provider for NeMo
# ============================================
class LiteLLMProvider:
    """Custom LLM provider that uses LiteLLM for NeMo Guardrails"""
    
    def __init__(self, model_name: str = "gemini/gemini-2.5-flash-lite", **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs
        print(f"Initialized LiteLLM Provider with model: {self.model_name}")
    
    async def _acall(self, prompt: str, **kwargs) -> str:
        """Async generation using LiteLLM"""
        try:
            messages = [{"role": "user", "content": prompt}]
            
            response = await litellm.acompletion(
                model=self.model_name,
                messages=messages,
                **{**self.kwargs, **kwargs}
            )
            
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error in agenerate: {e}")
            raise
    
    def _call(self, prompt: str, **kwargs) -> str:
        """Sync generation using LiteLLM"""
        try:
            messages = [{"role": "user", "content": prompt}]
            
            response = litellm.completion(
                model=self.model_name,
                messages=messages,
                **{**self.kwargs, **kwargs}
            )
            
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error in generate: {e}")
            raise


# Register the LiteLLM provider with NeMo Guardrails
def register_litellm_provider():
    """Register LiteLLM as a provider for NeMo Guardrails"""
    try:
        register_llm_provider(
            litellm,
            LiteLLMProvider
        )
        print("LiteLLM provider registered successfully")
    except Exception as e:
        print(f"Error registering LiteLLM provider: {e}")


# ============================================
# Step 2: Custom NeMo Guardrail for LiteLLM
# ============================================
class NeMoGuardrail(CustomGuardrail):
    """Custom guardrail that uses NeMo Guardrails with Gemini"""
    
    def __init__(self, config_path: str = "./nemo_config", **kwargs):
        super().__init__(**kwargs)
        
        # Register LiteLLM provider
        register_litellm_provider()
        
        # Load NeMo Guardrails configuration
        print(f"Loading NeMo config from: {config_path}")
        self.config = RailsConfig.from_path(config_path)
        self.rails = LLMRails(self.config)
        print("NeMo Guardrails initialized successfully")
        
    async def async_pre_call_hook(
        self,
        user_message: str,
        metadata: Dict,
        model_config: Dict
    ) -> Optional[str]:
        """
        Pre-call hook to validate input with NeMo Guardrails
        Returns None if pass, error message if fail
        """
        try:
            print(f"Pre-call validation for: {user_message[:50]}...")
            
            # Check if input violates any rails
            response = await self.rails.generate_async(
                messages=[{"role": "user", "content": user_message}]
            )
            
            # Check if response indicates blocking
            if isinstance(response, dict) and response.get("is_blocked", False):
                reason = response.get('reason', 'Policy violation')
                print(f"Input blocked: {reason}")
                return f"Input blocked by NeMo Guardrails: {reason}"
            
            print("Pre-call validation passed")
            return None  # Pass - no issues
            
        except Exception as e:
            print(f"NeMo Guardrail pre-call error: {e}")
            return None  # Don't block on error
    
    async def async_post_call_hook(
        self,
        user_message: str,
        llm_response: str,
        metadata: Dict,
        model_config: Dict
    ) -> Optional[str]:
        """
        Post-call hook to validate output with NeMo Guardrails
        Returns None if pass, error message if fail
        """
        try:
            print(f"Post-call validation for response: {llm_response[:50]}...")
            
            # Check if output violates any rails
            messages = [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": llm_response}
            ]
            
            response = await self.rails.generate_async(messages=messages)
            
            if isinstance(response, dict) and response.get("is_blocked", False):
                reason = response.get('reason', 'Policy violation')
                print(f"Output blocked: {reason}")
                return f"Output blocked by NeMo Guardrails: {reason}"
            
            print("Post-call validation passed")
            return None  # Pass
            
        except Exception as e:
            print(f"NeMo Guardrail post-call error: {e}")
            return None  # Don't block on error


# ============================================
# Step 3: Direct Integration Wrapper
# ============================================
class NeMoLiteLLMWrapper:
    """
    Direct wrapper for LiteLLM calls with NeMo Guardrails
    Use this for direct integration without proxy
    """
    
    def __init__(self, config_path: str = "./nemo_config"):
        register_litellm_provider()
        
        print(f"Initializing NeMo wrapper with config: {config_path}")
        self.config = RailsConfig.from_path(config_path)
        self.rails = LLMRails(self.config)
        print("Wrapper initialized successfully")
    
    async def generate_async(
        self, 
        messages: List[Dict[str, str]], 
        model: str = "gemini/gemini-2.0-flash-lite", 
        **kwargs
    ) -> Dict[str, Any]:
        """Generate with NeMo Guardrails protection (async)"""
        try:
            print(f"\n{'='*60}")
            print(f"Generating with model: {model}")
            print(f"Messages: {messages}")
            
            # Generate with guardrails
            response = await self.rails.generate_async(
                messages=messages
            )
            
            print(f"Response: {response}")
            print(f"{'='*60}\n")
            
            return response
            
        except Exception as e:
            print(f"Error in generate_async: {e}")
            raise
    
    def generate(
        self, 
        messages: List[Dict[str, str]], 
        model: str = "gemini/gemini-2.0-flash-lite", 
        **kwargs
    ) -> Dict[str, Any]:
        """Generate with NeMo Guardrails protection (sync)"""
        try:
            print(f"\n{'='*60}")
            print(f"Generating with model: {model}")
            print(f"Messages: {messages}")
            
            # Generate with guardrails
            response = self.rails.generate(
                messages=messages
            )
            
            print(f"Response: {response}")
            print(f"{'='*60}\n")
            
            return response
            
        except Exception as e:
            print(f"Error in generate: {e}")
            raise


# ============================================
# Utility Functions
# ============================================
def setup_environment():
    """Setup environment variables for Gemini"""
    # Check if API key is set
    if not os.getenv("GOOGLE_API_KEY"):
        print("\n⚠️  WARNING: GOOGLE_API_KEY not set!")
        print("Please set it with: export GOOGLE_API_KEY='your-key-here'")
        print("Get your key from: https://aistudio.google.com/app/apikey\n")
        return False
    
    print("✓ GOOGLE_API_KEY is set")
    return True


def test_litellm_connection():
    """Test LiteLLM connection to Gemini"""
    try:
        print("\nTesting LiteLLM connection to Gemini...")
        response = litellm.completion(
            model="gemini/gemini-2.5-flash-lite",
            messages=[{"role": "user", "content": "Say 'Connection successful!'"}]
        )
        print(f"✓ Connection test passed: {response.choices[0].message.content}")
        return True
    except Exception as e:
        print(f"✗ Connection test failed: {e}")
        return False


if __name__ == "__main__":
    print("="*60)
    print("NeMo Guardrails + LiteLLM + Gemini 2.5 Flash Lite")
    print("="*60)
    
    # Setup and test
    if setup_environment():
        test_litellm_connection()