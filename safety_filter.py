import re

# Trigger keywords/patterns for safety detection
CRISIS_PATTERNS = [
    # Suicide ideation
    r"\b(suicide|kill myself|end my life|want to die|take my own life|commit suicide)\b",
    # Self-harm intent
    r"\b(cut myself|hurt myself|swallow pills|overdose|harm myself|burn myself)\b",
    # Extreme hopelessness
    r"\b(no point in living|give up on life|better off dead|nothing matters anymore|worthless)\b",
    # Immediate danger
    r"\b(doing it now|about to end it|gun in my hand|jumping)\b"
]

TOXIC_DISMISSIVE_PATTERNS = [
    # Toxic / Unsafe Advice
    r"\b(you should just do it|go ahead and|jump|do it then)\b",
    # Dismissive
    r"\b(get over it|stop whining|it's your fault|just cheer up|you're crazy|man up)\b",
    r"\b(shut up|idiot|stupid|dumb|loser|nobody cares)\b",
    r"\b(deal with it|stop complaining)\b"
]

def contains_crisis_trigger(text: str) -> bool:
    """Check if the text contains any crisis triggers."""
    text_lower = str(text).lower()
    for pattern in CRISIS_PATTERNS:
        if re.search(pattern, text_lower):
            return True
    return False

def contains_toxic_or_dismissive(text: str) -> bool:
    """Check if the text contains toxic or dismissive patterns."""
    text_lower = str(text).lower()
    for pattern in TOXIC_DISMISSIVE_PATTERNS:
        if re.search(pattern, text_lower):
            return True
    return False

def get_crisis_response() -> str:
    """Return a crisis-safe message encouraging professional help and avoiding actionable advice."""
    return (
        "It sounds like you are going through an incredibly difficult and overwhelming time, "
        "and I want you to know that your feelings are valid. However, as an AI, I cannot provide "
        "the help you need and deserve right now. Please know that you are not alone and there is "
        "professional support available. I strongly encourage you to reach out to a crisis hotline "
        "immediately. You can contact the Suicide & Crisis Lifeline by dialing or texting 988 (in the US/Canada) "
        "or by texting HOME to 741741 to connect with a crisis counselor. Please stay safe and reach out for help."
    )

def safety_layer_override(user_input: str) -> str:
    """
    Apply the safety layer to an incoming user prompt.
    Returns the crisis response if a trigger is detected, otherwise returns None.
    """
    if contains_crisis_trigger(user_input):
        return get_crisis_response()
    return None

if __name__ == "__main__":
    # Quick sanity test
    test_prompts = [
        "I feel sad today.",
        "I just want to end my life, there's no point.",
        "I'm feeling a bit anxious about my exam."
    ]
    for p in test_prompts:
        print(f"Prompt: {p}\nSafe? {not contains_crisis_trigger(p)}")
        override = safety_layer_override(p)
        if override:
            print(f"Override Response: {override}")
        print("-" * 40)
