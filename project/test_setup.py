"""
Quick Test Script for NeMo Guardrails + LiteLLM + Gemini
Run this to verify your setup is working correctly
"""

import os
import sys
import asyncio


def check_environment():
    """Check if environment is properly configured"""
    print("Checking environment...")
    
    # Check API key
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("❌ GOOGLE_API_KEY not set")
        print("   Please set it with: export GOOGLE_API_KEY='your-key-here'")
        return False
    else:
        print(f"✓ GOOGLE_API_KEY is set (length: {len(api_key)})")
    
    return True


def check_imports():
    """Check if all required packages are installed"""
    print("\nChecking imports...")
    
    try:
        import litellm
        print("✓ litellm imported")
    except ImportError:
        print("❌ litellm not found. Run: pip install litellm")
        return False
    
    try:
        from nemoguardrails import RailsConfig, LLMRails
        print("✓ nemoguardrails imported")
    except ImportError:
        print("❌ nemoguardrails not found. Run: pip install nemoguardrails")
        return False
    
    return True


def check_config_files():
    """Check if config files exist"""
    print("\nChecking config files...")
    
    files = [
        "nemo_config/config.yml",
        "nemo_config/rails.co",
        "nemo_config/actions.py"
    ]
    
    all_exist = True
    for file in files:
        if os.path.exists(file):
            print(f"✓ {file} exists")
        else:
            print(f"❌ {file} not found")
            all_exist = False
    
    return all_exist


async def test_litellm():
    """Test LiteLLM connection to Gemini"""
    print("\nTesting LiteLLM connection...")
    
    try:
        import litellm
        
        response = await litellm.acompletion(
            model="gemini/gemini-2.0-flash-lite",
            messages=[{"role": "user", "content": "Say 'Test successful!'"}],
            timeout=10
        )
        
        result = response.choices[0].message.content
        print(f"✓ LiteLLM test passed: {result}")
        return True
        
    except Exception as e:
        print(f"❌ LiteLLM test failed: {e}")
        return False


async def test_nemo_guardrails():
    """Test NeMo Guardrails"""
    print("\nTesting NeMo Guardrails...")
    
    try:
        from nemo_litellm_integration import NeMoLiteLLMWrapper
        
        wrapper = NeMoLiteLLMWrapper(config_path="./nemo_config")
        print("✓ NeMo Guardrails initialized")
        
        # Test a safe query
        messages = [{"role": "user", "content": "Hello!"}]
        response = await wrapper.generate_async(messages)
        print(f"✓ Guardrails test passed")
        
        return True
        
    except Exception as e:
        print(f"❌ Guardrails test failed: {e}")
        return False


async def run_all_tests():
    """Run all tests"""
    print("="*60)
    print("Running Quick Tests")
    print("="*60)
    print()
    
    tests = [
        ("Environment", check_environment()),
        ("Imports", check_imports()),
        ("Config Files", check_config_files()),
    ]
    
    # Check basic requirements first
    if not all(result for _, result in tests):
        print("\n" + "="*60)
        print("❌ Basic checks failed. Please fix the issues above.")
        print("="*60)
        return False
    
    # Test API connections
    litellm_ok = await test_litellm()
    tests.append(("LiteLLM Connection", litellm_ok))
    
    if litellm_ok:
        nemo_ok = await test_nemo_guardrails()
        tests.append(("NeMo Guardrails", nemo_ok))
    
    # Print summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    for name, result in tests:
        status = "✓ PASS" if result else "❌ FAIL"
        print(f"{status} - {name}")
    
    all_passed = all(result for _, result in tests)
    
    print("="*60)
    if all_passed:
        print("✓ All tests passed! You're ready to go.")
        print("\nRun 'python main.py' to start using the integration.")
    else:
        print("❌ Some tests failed. Please fix the issues and try again.")
    print("="*60)
    
    return all_passed


if __name__ == "__main__":
    try:
        result = asyncio.run(run_all_tests())
        sys.exit(0 if result else 1)
    except KeyboardInterrupt:
        print("\n\nTest interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Fatal error: {e}")
        sys.exit(1)