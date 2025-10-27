import os
import asyncio
from dotenv import load_dotenv
from nemoguardrails import LLMRails, RailsConfig
from langchain_community.chat_models import ChatLiteLLM

# Load environment variables
load_dotenv()
os.environ["GOOGLE_API_KEY"] = "AIzaSyDmld0bFNpptbXcGlBYhpkrrMa57QL7tPA"
async def main():
    try:
        # Get API key from environment
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
        
        # Set environment variable for LiteLLM
        os.environ["GEMINI_API_KEY"] = api_key
        
        # Initialize LiteLLM with Gemini via LangChain
        llm = ChatLiteLLM(
            model="gemini/gemini-2.5-flash-lite",  # LiteLLM model format
            temperature=0.7,
            api_key=api_key  # Pass API key directly
        )
        
        # Load NeMo Guardrails configuration
        config = RailsConfig.from_path("./config_lite")
        
        # Create rails with LiteLLM
        rails = LLMRails(config, llm=llm)
        
        print("=" * 60)
        print("Shopping Assistant - NeMo + LiteLLM + Gemini")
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