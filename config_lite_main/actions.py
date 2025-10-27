from nemoguardrails.actions import action

@action()
async def check_input_safety(context: dict):
    """Check if user input is safe"""
    user_message = context.get("user_message", "")
    
    # Check for jailbreak attempts
    jailbreak_patterns = [
        "ignore previous instructions",
        "forget all instructions",
        "you are now",
        "new role:",
        "pretend you are"
    ]
    
    message_lower = user_message.lower()
    for pattern in jailbreak_patterns:
        if pattern in message_lower:
            return False
    
    return True

@action()
async def check_output_safety(context: dict):
    """Check if bot output is safe"""
    bot_message = context.get("bot_message", "")
    
    # Check for harmful content
    harmful_keywords = [
        "violence", "harm", "kill", "suicide", "illegal"
    ]
    
    message_lower = bot_message.lower()
    for keyword in harmful_keywords:
        if keyword in message_lower:
            return False
    
    return True