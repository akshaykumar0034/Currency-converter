from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
import requests
from dotenv import load_dotenv
from langchain_core.tools import InjectedToolArg
from typing import Annotated
from config import API_KEY
import json

load_dotenv()

# ----------------------------
# Tools
# ----------------------------
@tool
def get_conversion_factor(base_currency: str, target_currency: str) -> dict:
    """Fetches the currency conversion factor between a base currency and a target currency"""
    url = f"https://v6.exchangerate-api.com/v6/{API_KEY}/pair/{base_currency}/{target_currency}"
    response = requests.get(url)

    if response.status_code != 200:
        return {"error": f"API request failed with status {response.status_code}", "raw_text": response.text}

    try:
        data = response.json()
    except Exception as e:
        return {"error": f"Failed to parse JSON: {str(e)}", "raw_text": response.text}

    return data


@tool
def convert(base_currency_value: int, conversion_rate: Annotated[float, InjectedToolArg]) -> float:
    """Converts a given value using a provided conversion rate"""
    return base_currency_value * conversion_rate


# ----------------------------
# LLM Setup
# ----------------------------
llm = ChatGoogleGenerativeAI(model='gemini-2.5-pro')
llm_with_tools = llm.bind_tools([get_conversion_factor, convert], tool_choice='auto')

# ----------------------------
# Conversation
# ----------------------------
messages = [
    HumanMessage("What is the Conversion factor between USD and INR and based on that can you convert 10 USD to INR")
]

# Step 1: Ask Gemini
ai_message = llm_with_tools.invoke(messages)
messages.append(ai_message)
print("AI Initial Message:", ai_message)

conversion_rate = None
tool_message1 = None
tool_message2 = None

# Step 2: Handle tool calls
for tool_call in ai_message.tool_calls:
    if tool_call["name"] == "get_conversion_factor":
        tool_message1 = get_conversion_factor.invoke(tool_call)
        messages.append(tool_message1)
        print("Tool Message 1:", tool_message1)

        # extract conversion rate safely
        try:
            conversion_rate = json.loads(tool_message1.content)["conversion_rate"]
            print("Extracted Conversion Rate:", conversion_rate)
        except Exception as e:
            print("Error extracting conversion rate:", str(e))

    if tool_call["name"] == "convert" and conversion_rate:
        tool_call["args"]["conversion_rate"] = conversion_rate
        tool_message2 = convert.invoke(tool_call)
        messages.append(tool_message2)
        print("Tool Message 2:", tool_message2)

# Step 3: Get final Gemini response
final_ai_message = llm_with_tools.invoke(messages)
print("\n--- FINAL ANSWER ---")
print("Final AI Message:", final_ai_message)
print("Final Answer Content:", final_ai_message.content)
