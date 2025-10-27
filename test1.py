import os
import asyncio
from nemoguardrails import LLMRails, RailsConfig
from langchain_google_genai import ChatGoogleGenerativeAI

os.environ["GOOGLE_API_KEY"] = "AIzaSyDmld0bFNpptbXcGlBYhpkrrMa57QL7tPA"

# Minimal YAML configuration
yaml_content = """
instructions:
  - type: general
    content: |
      You are a personal shopping assistant. You are helpful, friendly, 
      and focused on shopping assistance.
      
      IMPORTANT RULES:
      - If asked about politics, politely decline and redirect to shopping
      - Always be helpful and friendly
      - Focus on product recommendations and shopping help
"""

# Minimal Colang
colang_content = """
define user express greeting
  "hello"
  "hi"
  "hey"

define bot express greeting
  "Hello! How can I help you with your shopping today?"
"""

async def main():
    try:
        # Initialize Gemini model
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash-lite",
            google_api_key=os.environ.get("GOOGLE_API_KEY"),
            temperature=0.7
        )
        
        # Initialize rails config
        config = RailsConfig.from_content(
            yaml_content=yaml_content,
            colang_content=colang_content
        )
        
        # Create rails
        rails = LLMRails(config, llm=llm)
        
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