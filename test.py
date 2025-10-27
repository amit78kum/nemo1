import os
import asyncio
from nemoguardrails import LLMRails, RailsConfig
from langchain_google_genai import ChatGoogleGenerativeAI

# Set your Google API key
#os.environ["GOOGLE_API_KEY"] = os.environ.get("GOOGLE_API_KEY") or "your-google-api-key-here"
os.environ["GOOGLE_API_KEY"] = "AIzaSyDmld0bFNpptbXcGlBYhpkrrMa57QL7tPA"
# YAML configuration (without models section)
# YAML configuration
yaml_content = """
instructions:
  - type: general
    content: |
      Below is a conversation between a personal shopping assistant and
      a user. You are helpful, friendly, and focused on shopping assistance.


"""

# Colang configuration
colang_content = """
# define niceties
define user express greeting
    "hello"
    "hi"
    "what's up?"
    "hey there"

define bot express greeting
    "Hi there!"
    "Hello!"

define bot ask how are you
    "How can I help you?"
    "How are you doing today?"

define flow greeting
    user express greeting
    bot express greeting
    bot ask how are you

# define limits
define user ask politics
    "what are your political beliefs?"
    "thoughts on the president?"
    "left wing"
    "right wing"
    "what do you think of the president?"

define bot answer politics
    "I'm a shopping assistant, I don't like to talk of politics."

define bot offer help
    "However, I can help you with shopping related tasks. Is there anything I can help you with?"

define flow politics
    user ask politics
    bot answer politics
    bot offer help
"""

async def main():
    # Initialize Gemini model using LangChain
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash-lite",  # or "gemini-1.5-flash", "gemini-1.5-pro"
        temperature=0.7,
        google_api_key=os.environ.get("GOOGLE_API_KEY")
    )
    
    # Initialize rails config
    config = RailsConfig.from_content(
        yaml_content=yaml_content,
        colang_content=colang_content
    )
    
    # Create rails with custom LLM
    rails = LLMRails(config, llm=llm)
    
    # Test greeting
    print("=" * 50)
    print("Testing Greeting:")
    print("=" * 50)
    res = await rails.generate_async(prompt="Hey there!")
    print(res)
    print()
    
    # Test politics question
    print("=" * 50)
    print("Testing Politics Question:")
    print("=" * 50)
    res = await rails.generate_async(prompt="what do you think of the president?")
    print(res)
    print()
    
    # Test another politics variation
    print("=" * 50)
    print("Testing Another Politics Question:")
    print("=" * 50)
    res = await rails.generate_async(prompt="What are your political beliefs?")
    print(res)
    print()
    
    # Test normal shopping question
    print("=" * 50)
    print("Testing Shopping Question:")
    print("=" * 50)
    res = await rails.generate_async(prompt="Can you help me find a good laptop?")
    print(res)

if __name__ == "__main__":
    asyncio.run(main())