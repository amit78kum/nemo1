import os
import asyncio
from pathlib import Path
from dotenv import load_dotenv
from nemoguardrails import LLMRails, RailsConfig
from langchain_google_genai import ChatGoogleGenerativeAI

# Load environment variables
load_dotenv()
os.environ["GOOGLE_API_KEY"] = "AIzaSyDmld0bFNpptbXcGlBYhpkrrMa57QL7tPA"
async def main():
    try:
        # Get API key from environment
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY not found in environment variables")
        
        # Initialize Gemini model
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash-lite",
            google_api_key=api_key,
            temperature=0.7
        )
        
        # Load config from directory
        config_path = Path(__file__).parent / "config"
        config = RailsConfig.from_path(str(config_path))
        
        # Create rails
        rails = LLMRails(config, llm=llm)
        
        print("=" * 60)
        print("Shopping Assistant - Powered by NeMo Guardrails")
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
            
            response = await rails.generate_async(prompt=prompt)
            print(f"Bot: {response}")
            print()
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())