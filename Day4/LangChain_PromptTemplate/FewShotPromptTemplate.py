# =========================================
# FEW SHOT PROMPT TEMPLATE - LANGCHAIN
# =========================================

# Install:
# pip install langchain langchain-core

# =========================================
# 1. IMPORTS
# =========================================

from langchain_core.prompts import (
    FewShotPromptTemplate,
    PromptTemplate
)


# =========================================
# 2. DEFINE EXAMPLES
# =========================================

examples = [

    {
        "input": "App crashes on open",
        "output": "BUG_REPORT"
    },

    {
        "input": "Add dark mode please",
        "output": "FEATURE_REQUEST"
    },

    {
        "input": "Best app I've used",
        "output": "PRAISE"
    }
]


# =========================================
# 3. TEMPLATE FOR EACH EXAMPLE
# =========================================

example_template = PromptTemplate(

    input_variables=["input", "output"],

    template="""
Input: {input}
Output: {output}
"""
)


# =========================================
# 4. CREATE FEW SHOT TEMPLATE
# =========================================

few_shot = FewShotPromptTemplate(

    # Example data
    examples=examples,

    # How each example looks
    example_prompt=example_template,

    # Starting instruction
    prefix="""
Classify customer feedback using these labels:
BUG_REPORT
FEATURE_REQUEST
PRAISE
""",

    # User input section
    suffix="""
Input: {user_input}
Output:
""",

    # Variables used later
    input_variables=["user_input"]
)


# =========================================
# 5. GENERATE FINAL PROMPT
# =========================================

result = few_shot.format(

    user_input="Can you add PDF export?"
)


# =========================================
# 6. PRINT RESULT
# =========================================

print("===== FINAL PROMPT =====\n")

print(result)